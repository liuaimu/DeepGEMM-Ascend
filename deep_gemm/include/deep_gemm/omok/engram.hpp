#pragma once

#include <deep_gemm/omok/gemm.hpp>
#include <deep_gemm/omok/engram_lookup.hpp>

namespace deep_gemm::omok::engram {

using Record = __gm__ const uint64_t*;
enum Field : uint32_t {
    Peers, Multipliers, Primes, Offsets, Projection, ProjectionSF, GateWeight,
    ForcedIds, Prefix, LocalRows, Gram, Heads, Epsilon, Clamp, SFOffset, KVOffset, Words
};
static_assert(Words == 16);
constexpr uint32_t D = 5120, HC = 4, Entries = 24, Width = 256;
constexpr uint32_t K = Entries * Width, N = (HC + 1) * D;

template <typename T>
__aicore__ inline __gm__ T* ptr(Record r, Field field) {
    return __builtin_bit_cast(__gm__ T*, r[field]);
}

template <pipe_t From, pipe_t To>
__aicore__ inline void fence() {
    asc_sync_notify(From, To, EVENT_ID0);
    asc_sync_wait(From, To, EVENT_ID0);
}

// The hash columns are ordered by ascending n-gram length, then by head.
// The table partitions are contiguous (including padding), not interleaved.
__aicore__ inline void gather(Record r, __gm__ int32_t* ids, __gm__ uint8_t* data,
                              __gm__ int16_t* scales, uint32_t rows) {
    auto peers = ptr<uint64_t>(r, Peers);
    auto multipliers = ptr<uint64_t>(r, Multipliers);
    auto primes = ptr<uint32_t>(r, Primes);
    auto offsets = ptr<uint32_t>(r, Offsets);
    if (r[ForcedIds] != 0)
        ids = ptr<int32_t>(r, ForcedIds);
    const uint32_t gram = r[Gram], heads = r[Heads], local = r[LocalRows];
    auto ub = reinterpret_cast<__ubuf__ uint8_t*>(0);
    auto sf = reinterpret_cast<__ubuf__ int16_t*>(Width);
    const uint32_t vec = 2 * asc_get_block_idx() + asc_get_sub_block_id();
    for (uint32_t item = vec; item < rows * Entries; item += kNumAIVs) {
        const uint32_t row = item / Entries, col = item % Entries;
        const auto hit = lookup(reinterpret_cast<__gm__ uint32_t*>(ids) + row * gram, multipliers,
                                col, heads, primes[col], offsets[col], local, r[Prefix]);
        const uint32_t owner = hit.owner;
        const uint64_t entry = hit.entry;
        auto shard = __builtin_bit_cast(__gm__ uint8_t*, peers[owner * 2]);
        auto factors = __builtin_bit_cast(__gm__ int16_t*, peers[owner * 2 + 1]);
        asc_copy_gm2ub_align(ub, shard + entry * Width, Width);
        asc_copy_gm2ub_align(sf, factors + entry * 4, 4 * sizeof(int16_t));
        fence<PIPE_MTE2, PIPE_MTE3>();
        asc_copy_ub2gm_align(data + item * Width, ub, Width);
        // One UE8M0 pair per 64 channels, transposed to [K/64, rows].
        asc_copy_ub2gm_align(scales + col * 4 * rows + row, sf, 4, sizeof(int16_t),
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, rows * sizeof(int16_t), sizeof(int16_t));
        fence<PIPE_MTE3, PIPE_MTE2>();
    }
}

__simd_callee__ inline void read_bf16(vector_float& v, __ubuf__ bfloat16_t* src) {
    asc_loadalign_unpack(reinterpret_cast<vector_bfloat16_t&>(v), src);
    asc_bfloat162float(v, reinterpret_cast<vector_bfloat16_t&>(v), asc_create_mask_b16(PAT_ALL), ASC_POSITION_EVEN);
}

// Each AIV owns a complete (token, residual stream), so the three reductions
// stay in FP32 registers. K is stream-specific and V is shared across streams.
__simd_vf__ inline void gate(__ubuf__ bfloat16_t* x, __ubuf__ bfloat16_t* key,
                            __ubuf__ bfloat16_t* value, __ubuf__ float* weight,
                            float eps, float clamp) {
    constexpr uint32_t VL = sizeof(vector_float) / sizeof(float);
    static_assert(D % VL == 0);
    auto all = asc_create_mask_b32(PAT_ALL);
    vector_float xx, kk, dot, one, zero;
    asc_duplicate_scalar(zero, 0.f, all);
    asc_duplicate_scalar(one, 1.f, all);
    asc_duplicate_scalar(xx, 0.f, all);
    asc_duplicate_scalar(kk, 0.f, all);
    asc_duplicate_scalar(dot, 0.f, all);
    for (uint32_t d = 0; d < D; d += VL) {
        vector_float a, b, w, tmp;
        read_bf16(a, x + d);
        read_bf16(b, key + d);
        asc_loadalign(w, weight + d);
        asc_mul(tmp, a, a, all);
        asc_add(xx, xx, tmp, all);
        asc_mul(tmp, b, b, all);
        asc_add(kk, kk, tmp, all);
        asc_mul(tmp, a, b, all);
        asc_mul(tmp, tmp, w, all);
        asc_add(dot, dot, tmp, all);
    }
    asc_reduce_sum(xx, xx, all);
    asc_reduce_sum(kk, kk, all);
    asc_reduce_sum(dot, dot, all);
    asc_duplicate(xx, xx, all);
    asc_duplicate(kk, kk, all);
    asc_duplicate(dot, dot, all);
    asc_mul_scalar(xx, xx, 1.f / D, all);
    asc_mul_scalar(kk, kk, 1.f / D, all);
    asc_add_scalar(xx, xx, eps, all);
    asc_add_scalar(kk, kk, eps, all);
    asc_sqrt(xx, xx, all);
    asc_sqrt(kk, kk, all);
    asc_div(xx, one, xx, all);
    asc_div(kk, one, kk, all);
    asc_mul(dot, dot, xx, all);
    asc_mul(dot, dot, kk, all);
    asc_mul_scalar(dot, dot, 0.013975424859373685f, all); // 1/sqrt(5120)
    vector_float root, neg, score;
    vector_bool negative;
    asc_lt_scalar(negative, dot, 0.f, all);
    asc_abs(root, dot, all);
    asc_max_scalar(root, root, clamp, all);
    asc_sqrt(root, root, all);
    asc_sub(neg, zero, root, all);
    asc_select(score, neg, root, negative);
    asc_exp_sub(score, zero, score, all);
    asc_add(score, one, score, all);
    asc_div(score, one, score, all);
    for (uint32_t d = 0; d < D; d += VL) {
        vector_float a, v;
        read_bf16(a, x + d);
        read_bf16(v, value + d);
        asc_mul(v, v, score, all);
        asc_add(a, a, v, all);
        vector_bfloat16_t out;
        asc_float2bfloat16_rn(out, a, all, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(x + d), reinterpret_cast<vector_float&>(out), all);
    }
}

__aicore__ inline void update(Record r, __gm__ bfloat16_t* residual, __gm__ bfloat16_t* kv,
                              __gm__ uint8_t* valid, uint32_t rows) {
    constexpr uint32_t bytes = D * sizeof(bfloat16_t);
    auto x = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
    auto key = reinterpret_cast<__ubuf__ bfloat16_t*>(bytes);
    auto value = reinterpret_cast<__ubuf__ bfloat16_t*>(2 * bytes);
    auto w = reinterpret_cast<__ubuf__ float*>(3 * bytes);
    auto live = reinterpret_cast<__ubuf__ uint8_t*>(5 * bytes);
    static_assert(5 * bytes + 4096 <= UBSizeBytes);
    const float eps = __builtin_bit_cast(float, static_cast<uint32_t>(r[Epsilon]));
    const float clamp = __builtin_bit_cast(float, static_cast<uint32_t>(r[Clamp]));
    asc_copy_gm2ub_align(live, valid, rows);
    fence<PIPE_MTE2, PIPE_S>();
    const uint32_t vec = 2 * asc_get_block_idx() + asc_get_sub_block_id();
    // vec += 64 keeps the stream index constant. Reuse its weights across rows.
    asc_copy_gm2ub_align(w, ptr<float>(r, GateWeight) + vec % HC * D, D * sizeof(float));
    for (uint32_t i = vec; i < rows * HC; i += kNumAIVs) {
        const uint32_t row = i / HC;
        if (!live[row])
            continue;
        asc_copy_gm2ub_align(x, residual + i * D, bytes);
        asc_copy_gm2ub_align(key, kv + row * N + i % HC * D, bytes);
        asc_copy_gm2ub_align(value, kv + row * N + HC * D, bytes);
        fence<PIPE_MTE2, PIPE_V>();
        gate(x, key, value, w, eps, clamp);
        fence<PIPE_V, PIPE_MTE3>();
        asc_copy_ub2gm_align(residual + i * D, x, bytes);
        fence<PIPE_MTE3, PIPE_MTE2>();
    }
}

// Invoke after mHC Post and before mHC Pre. All blocks enter each barrier,
// including those that have no rows. No extra kernel, allocation or host fetch.
template <class Barrier>
__aicore__ inline void run(Record r, __gm__ bfloat16_t* residual, __gm__ int32_t* ngram_token_ids,
                           __gm__ uint8_t* valid, __gm__ uint8_t* scratch, uint32_t rows, const Barrier& barrier) {
    auto sf = reinterpret_cast<__gm__ int16_t*>(scratch + r[SFOffset]);
    auto kv = reinterpret_cast<__gm__ bfloat16_t*>(scratch + r[KVOffset]);
    if DG_IS_AIV {
        gather(r, ngram_token_ids, scratch, sf, rows);
    }
    barrier();
    fp8_nt(reinterpret_cast<__gm__ float8_e4m3_t*>(scratch), sf, ptr<float8_e4m3_t>(r, Projection),
           ptr<int16_t>(r, ProjectionSF), kv, rows, N, K);
    barrier();
    if DG_IS_AIV {
        update(r, residual, kv, valid, rows);
    }
    barrier();
}

} // namespace deep_gemm::omok::engram
