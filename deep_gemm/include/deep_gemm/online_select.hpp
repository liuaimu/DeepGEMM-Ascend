#pragma once

#include <deep_gemm/mqa_topk_select.hpp>

namespace deep_gemm::mqa_online {
using namespace __cce_simd;

constexpr uint32_t k = 512;
constexpr uint32_t kCapacity = 1536;
constexpr uint32_t kLanes = 128;

struct alignas(32) Row {
    uint16_t keys[kCapacity];
    uint16_t indices[kCapacity];
    uint16_t threshold[8];
    uint32_t count;
};

struct alignas(32) Scratch {
    uint16_t positions[k], keys[k], indices[k];
    uint32_t squeezed_bytes[8];
    int32_t packed[k];
};

static_assert(sizeof(Row) == 6176);

__simd_callee__ inline void make_key(vector_uint16_t& key, vector_uint16_t bits,
                                    vector_uint16_t flip, vector_uint16_t zero) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_bool negative;
    vector_uint16_t transform;
    asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(bits), int16_t(0), all);
    asc_select(transform, zero, flip, negative);
    asc_xor(key, bits, transform, all);
}

__simd_vf__ inline void reset(__ubuf__ Row* row) {
    vector_uint16_t threshold;
    asc_duplicate_scalar(threshold, uint16_t(0xffff), asc_create_mask_b16(PAT_ALL));
    asc_storealign_1st(row->threshold, threshold);
    row->count = 0;
    asc_mem_bar(VST_VLD);
}

// select_positions returns exactly k positions, including the quota of scores
// equal to the boundary. Their worst key is the safe cutoff for later tiles.
__simd_callee__ inline void compact(__ubuf__ Row* row, __ubuf__ Scratch* tmp, uint32_t count) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    mqa_topk::select_positions(row->keys, tmp->positions, count, k);
    vector_uint16_t worst;
    asc_duplicate_scalar(worst, uint16_t(0), all);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        vector_uint16_t pos, keys, indices;
        asc_loadalign(pos, tmp->positions + off);
        asc_gather(keys, row->keys, pos, all);
        asc_gather(indices, row->indices, pos, all);
        asc_storealign(tmp->keys + off, keys, all);
        asc_storealign(tmp->indices + off, indices, all);
        asc_max(worst, worst, keys, all);
    }
    asc_reduce_max(worst, worst, all);
    asc_storealign_1st(row->threshold, worst);
    asc_mem_bar(VST_VLD);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        vector_uint16_t keys, indices;
        asc_loadalign(keys, tmp->keys + off);
        asc_loadalign(indices, tmp->indices + off);
        asc_storealign(row->keys + off, keys, all);
        asc_storealign(row->indices + off, indices, all);
    }
    asc_mem_bar(VST_VLD);
}

// line is a 32-byte-aligned score tile. Only [offset, offset+count) is valid.
// The caller sends each tile once and count never exceeds 512.
__simd_vf__ inline void consume(__ubuf__ Row* row, __ubuf__ Scratch* tmp,
                               __ubuf__ bfloat16_t* line, uint32_t offset,
                               uint32_t count, uint32_t relative_base) {
    if (!count)
        return;
    uint32_t kept = row->count;
    if (kept + count > kCapacity) {
        compact(row, tmp, kept);
        kept = k;
    }

    auto* raw = reinterpret_cast<__ubuf__ uint16_t*>(line);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t threshold, flip, zero, position;
    asc_loadalign_brc(threshold, row->threshold);
    asc_duplicate_scalar(flip, uint16_t(0x7fff), all);
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_arange(reinterpret_cast<vector_int16_t&>(position), int16_t(offset));
    auto* src = raw + offset;
    vector_load_unalign input_state;
    asc_loadunalign_pre(input_state, src);
    vector_store_unalign position_state;
    auto* positions_out = tmp->positions;
    asc_squeeze_and_storeunalign_init();
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t off = 0; off < count; off += kLanes) {
        vector_uint16_t bits, key, packed;
        vector_bool keep;
        auto active = asc_update_mask_b16(remaining);
        asc_loadunalign_postupdate(bits, input_state, src, kLanes);
        make_key(key, bits, flip, zero);
        asc_lt(keep, key, threshold, active);
        asc_squeeze_and_storeunalign(positions_out, packed, position_state, position, keep);
        asc_add_scalar(position, position, uint16_t(kLanes), all);
    }
    asc_squeeze_and_storeunalign_finalize(positions_out, position_state);
    asc_storealign_squeeze_status(tmp->squeezed_bytes);
    asc_mem_bar(VST_VLD);
    asc_mem_bar(VST_LD);
    const uint32_t found = tmp->squeezed_bytes[0] / sizeof(uint16_t);
    if (found) {
        vector_store_unalign key_state, index_state;
        auto* key_out = row->keys + kept;
        auto* index_out = row->indices + kept;
        remaining = found;
        #pragma unroll 1
        for (uint32_t off = 0; off < found; off += kLanes) {
            auto active = asc_update_mask_b16(remaining);
            vector_uint16_t pos, bits, key, index;
            asc_loadalign(pos, tmp->positions + off);
            asc_gather(bits, raw, pos, active);
            make_key(key, bits, flip, zero);
            asc_add_scalar(index, pos, uint16_t(relative_base - offset), all);
            const uint32_t n = found - off < kLanes ? found - off : kLanes;
            asc_storeunalign_postupdate(key_out, key_state, key, n);
            asc_storeunalign_postupdate(index_out, index_state, index, n);
        }
        asc_storeunalign_post(key_out, key_state, 0);
        asc_storeunalign_post(index_out, index_state, 0);
        asc_mem_bar(VST_VLD);
    }
    row->count = kept + found;
}

__simd_vf__ inline void pack(__ubuf__ Row* row, __ubuf__ Scratch* tmp) {
    uint32_t valid = row->count;
    if (valid > k) {
        compact(row, tmp, valid);
        valid = k;
    }
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto wide = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero, low_fill, high_fill;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_duplicate_scalar(low_fill, uint16_t(0xffff), all);
    asc_duplicate_scalar(high_fill, uint16_t(0x7fff), all);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        const auto active = asc_update_mask_b16(valid);
        vector_uint16_t low, high, first, second;
        asc_loadalign(low, row->indices + off);
        asc_select(low, low, low_fill, active);
        asc_select(high, zero, high_fill, active);
        asc_intlv(first, second, low, high);
        asc_storealign(tmp->packed + off, reinterpret_cast<vector_int32_t&>(first), wide);
        asc_storealign(tmp->packed + off + kLanes / 2, reinterpret_cast<vector_int32_t&>(second), wide);
    }
}

__aicore__ inline void finish(__ubuf__ Row* row, __ubuf__ Scratch* tmp, __gm__ int32_t* dst) {
    pack(row, tmp);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    constexpr uint32_t bytes = k * sizeof(int32_t);
    asc_copy_ub2gm_align(dst, tmp->packed, 1, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
}
} // namespace deep_gemm::mqa_online
