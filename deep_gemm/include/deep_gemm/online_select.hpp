#pragma once

#include <deep_gemm/mqa_topk_select.hpp>

namespace deep_gemm::mqa_online {
using namespace __cce_simd;

constexpr uint32_t k = 512;
constexpr uint32_t kCapacity = 1536;
constexpr uint32_t kLanes = 128;

template <uint32_t Capacity>
struct alignas(32) Bank {
    static constexpr uint32_t capacity = Capacity;
    uint16_t keys[Capacity];
    uint16_t indices[Capacity];
    uint16_t threshold[8];
    uint32_t count;
};

using Row = Bank<kCapacity>;

// The next visit to the row consumes the previous tile's squeeze count.
// Keep the status separate from both the sibling row and shared scratch.
struct alignas(32) PrefixRow : Bank<2048> {
    uint32_t pending[8];
};

// Prefill C2 with logical tie order has no page rank or high halves.
struct LogicalRow : PrefixRow {};
static_assert(sizeof(LogicalRow) == sizeof(PrefixRow));

struct alignas(32) Scratch {
    uint16_t positions[k], keys[k], indices[k];
    uint32_t squeezed_bytes[8];
    int32_t packed[k];
};

// Keep short rows in the original two-byte index layout. Longer rows carry
// the upper 16 bits through every compaction alongside the lower half.
struct alignas(32) WideRow : Row {
    uint16_t upper_indices[kCapacity];
};

// A paged 512-token tile never crosses a 16-bit index boundary.
struct alignas(32) DecodeRow : WideRow {
    uint32_t pending[8];
};

struct alignas(32) WideScratch : Scratch {
    uint16_t upper_indices[k];
};

// A packed narrow row can hold one complete DeepSelect page. Wide rows
// and the original APIs keep their existing UB budgets.
template <bool Wide, bool Packed = false>
using RowFor = std::conditional_t<Wide, WideRow, Bank<Packed ? 2048u : kCapacity>>;

template <bool Wide>
using ScratchFor = std::conditional_t<Wide, WideScratch, Scratch>;

static_assert(sizeof(Row) == 6176);
static_assert(sizeof(WideRow) == sizeof(Row) + kCapacity * sizeof(uint16_t));

__simd_callee__ inline void make_key(vector_uint16_t& key, vector_uint16_t bits,
                                    vector_uint16_t flip, vector_uint16_t zero) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_bool negative;
    vector_uint16_t transform;
    asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(bits), int16_t(0), all);
    asc_select(transform, zero, flip, negative);
    asc_xor(key, bits, transform, all);
}

template <bool Wide, class RowT>
__simd_vf__ inline void reset(__ubuf__ RowT* row) {
    vector_uint16_t threshold;
    asc_duplicate_scalar(threshold, uint16_t(0xffff), asc_create_mask_b16(PAT_ALL));
    asc_storealign_1st(row->threshold, threshold);
    row->count = 0;
#if defined(DG_V6_YOCO_SPLIT)
    // A non-leading shard can start anywhere, even beyond 64K. Its
    // page-order seed is not inserted, so initialize every high half here.
    if constexpr (std::is_same_v<RowT, DecodeRow>) {
        vector_uint16_t zero;
        const auto all = asc_create_mask_b16(PAT_ALL);
        asc_duplicate_scalar(zero, uint16_t(0), all);
        #pragma unroll
        for (uint32_t i = 0; i < RowT::capacity; i += kLanes)
            asc_storealign(row->upper_indices + i, zero, all);
    }
#endif
    if constexpr (std::is_same_v<RowT, LogicalRow> || std::is_same_v<RowT, PrefixRow> ||
                  std::is_same_v<RowT, DecodeRow>)
        row->pending[0] = 0;
    asc_mem_bar(VST_VLD);
}

// select_positions returns exactly k positions, including the quota of scores
// equal to the boundary. Their worst key is the safe cutoff for later tiles.
template <bool Wide, bool MatchPages = false, bool ShortOrder = false,
          bool Initial = false, class RowT>
__simd_callee__ inline void compact(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp, uint32_t count,
                                      __ubuf__ mqa_topk::PageOrder* order = nullptr) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    static_assert(!Initial || (!Wide && !MatchPages && std::is_same_v<RowT, LogicalRow>));
    if constexpr (!MatchPages && std::is_same_v<RowT, LogicalRow>) {
        // The pivot is the exact worst retained key. Later logical
        // indices lose all equal-score ties, including flat rows.
        static_assert(!Wide && k == 4 * kLanes);
        mqa_topk::select_positions<false, false, false, false, true>(
            row->keys, tmp->positions, count, k, nullptr, nullptr, nullptr, row->threshold);
        // Gather every source before overwriting the head of the same bank.
        vector_uint16_t keys[4], indices[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            vector_uint16_t pos;
            asc_loadalign(pos, tmp->positions + i * kLanes);
            asc_gather(keys[i], row->keys, pos, all);
            if constexpr (Initial)
                indices[i] = pos;
            else
                asc_gather(indices[i], row->indices, pos, all);
        }
        asc_mem_bar(VLD_VST);
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            asc_storealign(row->keys + i * kLanes, keys[i], all);
            asc_storealign(row->indices + i * kLanes, indices[i], all);
        }
        asc_mem_bar(VST_VLD);
        return;
    }
    if constexpr (MatchPages) {
        __ubuf__ uint16_t* highs = nullptr;
        if constexpr (Wide)
            highs = row->upper_indices;
        mqa_topk::select_positions<true, false, false, ShortOrder>(row->keys, tmp->positions, count, k, order, row->indices, highs);
    } else {
        mqa_topk::select_positions(row->keys, tmp->positions, count, k);
    }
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
        if constexpr (Wide) {
            vector_uint16_t upper;
            asc_gather(upper, row->upper_indices, pos, all);
            asc_storealign(tmp->upper_indices + off, upper, all);
        }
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
        if constexpr (Wide) {
            vector_uint16_t upper;
            asc_loadalign(upper, tmp->upper_indices + off);
            asc_storealign(row->upper_indices + off, upper, all);
        }
    }
    asc_mem_bar(VST_VLD);
}

// Intermediate banks need not resolve a small tie group. Retain every
// boundary key in physical order and defer page ranking to final selection.
template <bool Wide = false, class RowT>
__simd_callee__ inline uint32_t compact_prefix(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp,
                                              uint32_t count, __ubuf__ mqa_topk::PageOrder* order) {
    vector_uint16_t pivot, quota;
    mqa_topk::find_pivot<false>(row->keys, count, k, pivot, quota);
    // Neither the output buffer nor the gather scratch is live at this point.
    static_assert(RowT::capacity <= 2048 && sizeof(ScratchFor<Wide>) >= 2048 * sizeof(uint16_t) + 32);
    auto* pool = reinterpret_cast<__ubuf__ uint16_t*>(tmp);
    auto* status = reinterpret_cast<__ubuf__ uint32_t*>(pool + 2048);
    const auto n = mqa_topk::filter_positions(row->keys, pool, count, pivot, status);
    if (n > k + kLanes) {
        compact<Wide, true, !Wide>(row, tmp, count, order);
        return k;
    }
    vector_uint16_t keys[5], ids[5], upper[5];
    uint32_t remaining = n;
    #pragma unroll
    for (uint32_t i = 0; i < 5; ++i) {
        vector_uint16_t pos;
        const auto active = asc_update_mask_b16(remaining);
        asc_loadalign(pos, pool + i * kLanes);
        asc_gather(keys[i], row->keys, pos, active);
        asc_gather(ids[i], row->indices, pos, active);
        if constexpr (Wide)
            asc_gather(upper[i], row->upper_indices, pos, active);
    }
    asc_mem_bar(VLD_VST);
    remaining = n;
    #pragma unroll
    for (uint32_t i = 0; i < 5; ++i) {
        const auto active = asc_update_mask_b16(remaining);
        asc_storealign(row->keys + i * kLanes, keys[i], active);
        asc_storealign(row->indices + i * kLanes, ids[i], active);
        if constexpr (Wide)
            asc_storealign(row->upper_indices + i * kLanes, upper[i], active);
    }
    asc_storealign_1st(row->threshold, pivot);
    if constexpr (!Wide)
        order->cutoff = 32;  // no page may lose an unresolved tie
    asc_mem_bar(VST_VLD);
    return n;
}

// line is a 32-byte-aligned score tile. Only [offset, offset+count) is valid.
// The caller sends each tile once and count never exceeds 512.
template <bool Wide, bool MatchPages = false, bool InputKeys = false, bool ShortOrder = false,
          bool LongDecode = false, class RowT>
__simd_callee__ inline void consume_row(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp,
                               __ubuf__ bfloat16_t* line, uint32_t offset,
                               uint32_t count, uint32_t relative_base,
                               __ubuf__ mqa_topk::PageOrder* order = nullptr) {
    if (!count)
        return;
    if constexpr ((MatchPages || ShortOrder) && InputKeys && !Wide) {
        // The initial bank has no threshold yet. Full tiles can be stored
        // directly without a squeeze, scalar count readback, or gather.
        if (count == k && relative_base % k == 0 && relative_base + k <= RowT::capacity) {
            const auto live = asc_create_mask_b16(PAT_ALL);
            #pragma unroll
            for (uint32_t off = 0; off < k; off += kLanes) {
                vector_uint16_t key, index;
                asc_loadalign(key, reinterpret_cast<__ubuf__ uint16_t*>(line) + off);
                asc_arange(reinterpret_cast<vector_int16_t&>(index), int16_t(relative_base + off));
                asc_storealign(row->keys + relative_base + off, key, live);
                asc_storealign(row->indices + relative_base + off, index, live);
            }
            row->count = relative_base + k;
            asc_mem_bar(VST_VLD);
            return;
        }
    }
    uint32_t kept = row->count;
    if constexpr (std::is_same_v<RowT, LogicalRow> || std::is_same_v<RowT, PrefixRow> ||
                  std::is_same_v<RowT, DecodeRow>) {
        asc_mem_bar(VST_LD);
        kept += row->pending[0] / sizeof(uint16_t);
    }
    if (kept + count > RowT::capacity) {
        uint32_t survivors = k;
        if constexpr (LongDecode) {
            static_assert(Wide && MatchPages && InputKeys && std::is_same_v<RowT, DecodeRow>);
            // Keep small tie groups intact. Resolve ties by page when the
            // bank would overflow or when producing the final 512 indices.
            survivors = compact_prefix<true>(row, tmp, kept, order);
        } else if constexpr (MatchPages && RowT::capacity == 2048) {
            // Before crossing page 0, physical order already breaks every tie.
            // Preserve its priority for pruning subsequent all-equal tiles.
            if (relative_base <= 2048) {
                compact<Wide>(row, tmp, kept);
                order->cutoff = order->priority[0];
            } else if constexpr (ShortOrder) {
                survivors = compact_prefix(row, tmp, kept, order);
            } else {
                compact<Wide, true, ShortOrder>(row, tmp, kept, order);
            }
        } else {
            compact<Wide, MatchPages>(row, tmp, kept, order);
        }
        kept = survivors;
    }

    auto* raw = reinterpret_cast<__ubuf__ uint16_t*>(line);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t threshold, flip, zero, position;
    asc_loadalign_brc(threshold, row->threshold);
    if constexpr (std::is_same_v<RowT, DecodeRow> && MatchPages) {
        // Keep the squeeze count in UB until the next visit to this row.
        // The same mask must compact all three fields in logical order.
        vector_bool keep[4];
        vector_store_unalign ks, ls, hs;
        auto* kd = row->keys + kept;
        auto* ld = row->indices + kept;
        auto* hd = row->upper_indices + kept;
        uint32_t left = count;
        asc_squeeze_and_storeunalign_init();
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            vector_uint16_t key, packed;
            auto active = asc_update_mask_b16(left);
            asc_loadalign(key, raw + j * kLanes);
            asc_le(keep[j], key, threshold, active);
            asc_squeeze_and_storeunalign(kd, packed, ks, key, keep[j]);
        }
        asc_squeeze_and_storeunalign_finalize(kd, ks);
        asc_squeeze_and_storeunalign_init();
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            vector_uint16_t low, packed;
            asc_arange(reinterpret_cast<vector_int16_t&>(low), int16_t(relative_base + j * kLanes));
            asc_squeeze_and_storeunalign(ld, packed, ls, low, keep[j]);
        }
        asc_squeeze_and_storeunalign_finalize(ld, ls);
#if defined(DG_V6_YOCO_SPLIT)
        // KV tiles advance monotonically within each shard and are 512-aligned.
        if (!LongDecode || relative_base >= 65536u) {
#else
        // The first three unfiltered tiles initialize the entire upper
        // bank to zero. Compaction preserves zeros until the first 64K
        // boundary. A 512-aligned tile cannot straddle that boundary.
        if (!LongDecode || relative_base < RowT::capacity || relative_base >= 65536u) {
#endif
            vector_uint16_t high;
            asc_duplicate_scalar(high, uint16_t(relative_base >> 16), all);
            asc_squeeze_and_storeunalign_init();
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                vector_uint16_t packed;
                asc_squeeze_and_storeunalign(hd, packed, hs, high, keep[j]);
            }
            asc_squeeze_and_storeunalign_finalize(hd, hs);
        }
        asc_storealign_squeeze_status(row->pending);
        row->count = kept;
        asc_mem_bar(VST_VLD);
        return;
    }
    if constexpr (ShortOrder) {
        // Both fields use the same mask. Prune before storing either one,
        // without a scalar count round trip followed by a gather.
        vector_bool live[4];
        vector_store_unalign ks, is;
        auto* kd = row->keys + kept;
        auto* id = row->indices + kept;
        // The shuffled tail starts at a 128-key boundary. Its priority is
        // one (the second warmup page), even if it splits a physical page.
        vector_uint16_t page, tail, last, cutoff;
        if constexpr (MatchPages) {
            asc_loadalign_brc(page, order->priority + (relative_base >> 11));
            asc_loadalign_brc(tail, reinterpret_cast<__ubuf__ uint16_t*>(&order->tail));
            asc_loadalign_brc(cutoff, &order->cutoff);
            asc_duplicate_scalar(last, uint16_t(1), all);
        }
        uint32_t left = count;
        asc_squeeze_and_storeunalign_init();
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            vector_uint16_t key, packed, rank;
            vector_bool in_tail, earlier, better, equal;
            const auto active = asc_update_mask_b16(left);
            asc_loadalign(key, raw + j * kLanes);
            if constexpr (MatchPages) {
                asc_le_scalar(in_tail, tail, uint16_t(relative_base + j * kLanes), active);
                asc_select(rank, last, page, in_tail);
                asc_lt(earlier, rank, cutoff, active);
                asc_lt(better, key, threshold, active);
                asc_eq(equal, key, threshold, earlier);
                asc_or(live[j], better, equal, active);
            } else {
                // Keys arrive in logical order. Equal scores cannot displace
                // an earlier winner once the first cutoff is known.
                asc_lt(live[j], key, threshold, active);
            }
            asc_squeeze_and_storeunalign(kd, packed, ks, key, live[j]);
        }
        asc_squeeze_and_storeunalign_finalize(kd, ks);
        asc_squeeze_and_storeunalign_init();
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            vector_uint16_t index, packed;
            asc_arange(reinterpret_cast<vector_int16_t&>(index), int16_t(relative_base + j * kLanes));
            asc_squeeze_and_storeunalign(id, packed, is, index, live[j]);
        }
        asc_squeeze_and_storeunalign_finalize(id, is);
        asc_storealign_squeeze_status(row->pending);
        row->count = kept;
        asc_mem_bar(VST_VLD);
        return;
    }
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
        if constexpr (InputKeys)
            key = bits;
        else
            make_key(key, bits, flip, zero);
        // A later physical tile may have higher priority at the same score.
        if constexpr (MatchPages)
            asc_le(keep, key, threshold, active);
        else
            asc_lt(keep, key, threshold, active);
        asc_squeeze_and_storeunalign(positions_out, packed, position_state, position, keep);
        asc_add_scalar(position, position, uint16_t(kLanes), all);
    }
    asc_squeeze_and_storeunalign_finalize(positions_out, position_state);
    asc_storealign_squeeze_status(tmp->squeezed_bytes);
    asc_mem_bar(VST_VLD);
    asc_mem_bar(VST_LD);
    const uint32_t found = tmp->squeezed_bytes[0] / sizeof(uint16_t);
    if constexpr (MatchPages && InputKeys && !ShortOrder) {
        // A full surviving tile is rare except on flat rows. If the entire
        // tile loses ties and even its best key is at the cutoff, skip it.
        // Keep split pages on the general path.
        if (found == k && relative_base >= RowT::capacity && relative_base % 2048 <= 2048 - k &&
            (relative_base >= order->tail || relative_base + k <= order->tail)) {
            const uint32_t page = relative_base >= order->tail ? order->pages - 1 : relative_base >> 11;
            if (order->priority[page] >= order->cutoff) {
                vector_uint16_t a, b, c, d, best;
                asc_loadalign(a, raw);
                asc_loadalign(b, raw + kLanes);
                asc_loadalign(c, raw + 2 * kLanes);
                asc_loadalign(d, raw + 3 * kLanes);
                asc_min(a, a, b, all);
                asc_min(c, c, d, all);
                asc_min(best, a, c, all);
                asc_reduce_min(best, best, all);
                asc_storealign_1st(tmp->keys, best);
                asc_mem_bar(VST_LD);
                if (tmp->keys[0] == row->threshold[0]) {
                    row->count = kept;
                    return;
                }
            }
        }
    }
    if (found) {
        vector_store_unalign key_state, index_state;
        auto* key_out = row->keys + kept;
        auto* index_out = row->indices + kept;
        vector_store_unalign upper_state;
        __ubuf__ uint16_t* upper_out = nullptr;
        vector_uint16_t base_high, next_high;
        if constexpr (Wide) {
            upper_out = row->upper_indices + kept;
            asc_duplicate_scalar(base_high, uint16_t(relative_base >> 16), all);
            asc_add_scalar(next_high, base_high, uint16_t(1), all);
        }
        remaining = found;
        #pragma unroll 1
        for (uint32_t off = 0; off < found; off += kLanes) {
            auto active = asc_update_mask_b16(remaining);
            vector_uint16_t pos, bits, key, index;
            asc_loadalign(pos, tmp->positions + off);
            asc_gather(bits, raw, pos, active);
            if constexpr (InputKeys)
                key = bits;
            else
                make_key(key, bits, flip, zero);
            asc_add_scalar(index, pos, uint16_t(relative_base - offset), all);
            const uint32_t n = found - off < kLanes ? found - off : kLanes;
            asc_storeunalign_postupdate(key_out, key_state, key, n);
            asc_storeunalign_postupdate(index_out, index_state, index, n);
            if constexpr (Wide) {
                // index = low16(relative_base + (pos - offset)). The increment
                // is at most 511, so at most one carry can occur in this tile.
                vector_bool carry;
                vector_uint16_t upper;
                asc_lt_scalar(carry, index, uint16_t(relative_base), active);
                asc_select(upper, next_high, base_high, carry);
                asc_storeunalign_postupdate(upper_out, upper_state, upper, n);
            }
        }
        asc_storeunalign_post(key_out, key_state, 0);
        asc_storeunalign_post(index_out, index_state, 0);
        if constexpr (Wide)
            asc_storeunalign_post(upper_out, upper_state, 0);
        asc_mem_bar(VST_VLD);
    }
    row->count = kept + found;
}

template <bool Wide, bool MatchPages = false, bool InputKeys = false, class RowT>
__simd_vf__ inline void consume(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp,
                               __ubuf__ bfloat16_t* line, uint32_t offset,
                               uint32_t count, uint32_t relative_base,
                               __ubuf__ mqa_topk::PageOrder* order = nullptr) {
    consume_row<Wide, MatchPages, InputKeys>(row, tmp, line, offset, count, relative_base, order);
}

// A paged tile starts at logical key base for both queries. Each has its
// own causal length and threshold. Reuse scratch only after the first row
// has consumed it. A zero count skips the inactive row of an odd tail.
template <bool Wide, uint32_t ScratchOffset, uint32_t OrderOffset = 0, bool MatchPages = true, class RowT>
__simd_vf__ inline void consume_pair(__ubuf__ RowT* rows, __ubuf__ bfloat16_t* lines,
                                    uint32_t counts, uint32_t base) {
    auto* tmp = reinterpret_cast<__ubuf__ ScratchFor<Wide>*>(ScratchOffset);
    #pragma unroll 1
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t field = (counts >> (16 * i)) & 0xffffu;
        const uint32_t count = field & 0x3ffu;
        if (!count)
            continue;
        if constexpr (OrderOffset != 0 && !MatchPages) {
            // Same prefix bank and deferred count, with no page rank lookup.
            consume_row<Wide, false, true, true>(rows + i, tmp, lines + i * 512, 0, count, base);
        } else if constexpr (OrderOffset != 0) {
            // Row pairs can straddle the 4096-key boundary. Each row has
            // its own permutation, candidate bank and cutoff.
            auto* orders = reinterpret_cast<__ubuf__ mqa_topk::PageOrder*>(OrderOffset);
            const uint32_t local = (field >> 10) & 31u;
            if (field & 0x8000u)
                consume_row<Wide, true, true, true>(rows + i, tmp, lines + i * 512, 0, count, base, orders + local);
            else
                consume_row<Wide, false, true>(rows + i, tmp, lines + i * 512, 0, count, base);
        } else {
            consume_row<Wide>(rows + i, tmp, lines + i * 512, 0, count, base);
        }
    }
}

template <bool Wide, bool MatchPages = false, bool Global = false, bool Final = false, class RowT>
__simd_vf__ inline void pack(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp,
                            __ubuf__ mqa_topk::PageOrder* order = nullptr, uint32_t start = 0,
                            __ubuf__ int32_t* output = nullptr) {
    static_assert(!Final || !Global);
    uint32_t valid = row->count;
    if constexpr (std::is_same_v<RowT, LogicalRow> || std::is_same_v<RowT, PrefixRow> ||
                  std::is_same_v<RowT, DecodeRow>) {
        asc_mem_bar(VST_LD);
        valid += row->pending[0] / sizeof(uint16_t);
    }
    // Final selection has no next tile. Gather indices directly in stable
    // position order without rewriting keys or computing a new threshold.
    const bool select = Final && valid > k;
    if (valid > k) {
        if constexpr (Final && MatchPages) {
            static_assert(!Wide);
            mqa_topk::select_positions<true, false, false, true>(row->keys, tmp->positions, valid, k, order, row->indices);
        } else if constexpr (Final && std::is_same_v<RowT, LogicalRow>) {
            mqa_topk::select_positions<false, false, false, false, true, true>(
                row->keys, tmp->positions, valid, k, nullptr, row->indices);
        } else if constexpr (Final) {
            mqa_topk::select_positions<>(
                row->keys, tmp->positions, valid, k);
        } else
            compact<Wide, MatchPages>(row, tmp, valid, order);
        valid = k;
    }
    auto* out = Final ? (output ? output : reinterpret_cast<__ubuf__ int32_t*>(row->keys)) : tmp->packed;
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto wide = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero, low_fill, high_fill;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    // For a full selection the squeeze already emitted 512 logical IDs.
    // Widen the IDs without a second gather or padding masks.
    if constexpr (Final && !MatchPages && std::is_same_v<RowT, LogicalRow>) {
        if (select) {
            #pragma unroll
            for (uint32_t off = 0; off < k; off += kLanes) {
                vector_uint16_t low, first, second;
                asc_loadalign(low, tmp->positions + off);
                asc_intlv(first, second, low, zero);
                asc_storealign(out + off, reinterpret_cast<vector_int32_t&>(first), wide);
                asc_storealign(out + off + kLanes / 2, reinterpret_cast<vector_int32_t&>(second), wide);
            }
            return;
        }
    }
    // For absolute indices, pre-bias padding so the same 32-bit addition
    // yields UINT32_MAX (-1) even when the row begins above 64K.
    const uint32_t pad = Global ? 0xffffffffu - start : 0x7fffffffu;
    asc_duplicate_scalar(low_fill, uint16_t(pad), all);
    asc_duplicate_scalar(high_fill, uint16_t(pad >> 16), all);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        const auto active = asc_update_mask_b16(valid);
        vector_uint16_t low, high, first, second;
        vector_uint16_t pos;
        if (select) {
            asc_loadalign(pos, tmp->positions + off);
            asc_gather(low, row->indices, pos, all);
        } else {
            asc_loadalign(low, row->indices + off);
        }
        asc_select(low, low, low_fill, active);
        if constexpr (Wide) {
            if (select)
                asc_gather(high, row->upper_indices, pos, all);
            else
                asc_loadalign(high, row->upper_indices + off);
            asc_select(high, high, high_fill, active);
        } else {
            asc_select(high, zero, high_fill, active);
        }
        asc_intlv(first, second, low, high);
        if constexpr (Global) {
            auto& a = reinterpret_cast<vector_uint32_t&>(first);
            auto& b = reinterpret_cast<vector_uint32_t&>(second);
            asc_add_scalar(a, a, start, wide);
            asc_add_scalar(b, b, start, wide);
        }
        asc_storealign(out + off, reinterpret_cast<vector_int32_t&>(first), wide);
        asc_storealign(out + off + kLanes / 2, reinterpret_cast<vector_int32_t&>(second), wide);
    }
}

template <bool Wide, bool MatchPages = false, bool Global = false, class RowT>
__aicore__ inline void finish(__ubuf__ RowT* row, __ubuf__ ScratchFor<Wide>* tmp, __gm__ int32_t* dst,
                               __ubuf__ mqa_topk::PageOrder* order = nullptr, uint32_t start = 0) {
    pack<Wide, MatchPages, Global>(row, tmp, order, start);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    constexpr uint32_t bytes = k * sizeof(int32_t);
    asc_copy_ub2gm_align(dst, tmp->packed, 1, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
}
} // namespace deep_gemm::mqa_online
