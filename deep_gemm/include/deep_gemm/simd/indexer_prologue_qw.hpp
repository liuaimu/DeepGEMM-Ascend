#pragma once

#include <deep_gemm/ascend.hpp>

namespace deep_gemm::ipqw {

// FIX owns [0,16 KiB). Each AIV receives at most 32 rows of one head.
inline constexpr uint32_t kEpilogueRows = 32;
inline constexpr uint32_t kRopeChannels = 64;
inline constexpr uint32_t kPackedHead = 64;
inline constexpr uint32_t kHeads = 32;
inline constexpr uint32_t kGroupCount = 4;
inline constexpr uint32_t kSinOffset = 64 * 1024;
inline constexpr uint32_t kCosOffset = kSinOffset + kEpilogueRows * kRopeChannels * sizeof(float);
inline constexpr uint32_t kPackedOffset = kCosOffset + kEpilogueRows * kRopeChannels * sizeof(float);
inline constexpr uint32_t kScaleOffset = kPackedOffset + kEpilogueRows * kPackedHead;
// Each 4-byte scale record starts at a UB datablock boundary for strided DMA.
inline constexpr uint32_t kScalePitch = 32;
static_assert(kScaleOffset + kEpilogueRows * kScalePitch <= 248 * 1024);

template <uint32_t Upper, int32_t Midpoint>
__simd_callee__ inline void round_e2m1_boundary(vector_uint32_t& code, vector_int32_t key, vector_bool mask) {
    vector_bool above;
    if constexpr ((Upper & 1) == 0)
        asc_ge_scalar(above, key, Midpoint, mask);
    else
        asc_gt_scalar(above, key, Midpoint, mask);
    vector_uint32_t upper;
    asc_duplicate_scalar(upper, Upper);
    asc_select(code, upper, code, above);
}

// Encode 64 FP32 lanes as two independently scaled MX32 groups.
__simd_callee__ inline void quantize_pair(vector_float values, __ubuf__ uint8_t* packed,
                                         vector_uint32_t& scale_pair) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto low = asc_create_mask_b32(PAT_VL32);
    const auto high = asc_not(low, all);

    vector_uint32_t mag, lo_max, hi_max, amax;
    asc_abs(reinterpret_cast<vector_float&>(mag), values, all);
    asc_reduce_max(lo_max, mag, low);
    asc_reduce_max(hi_max, mag, high);
    asc_duplicate(lo_max, lo_max, all);
    asc_duplicate(hi_max, hi_max, all);
    asc_select(amax, lo_max, hi_max, low);

    // ceil(log2(amax/6)): subtract two from the biased exponent, adding
    // one if the significand exceeds 1.5. An all-zero group uses scale 1.
    vector_bool zero_group;
    vector_uint32_t biased, unit;
    asc_eq_scalar(zero_group, amax, 0u, all);
    asc_add_scalar(biased, amax, 0x003fffffu, all);
    asc_shiftright_scalar(biased, biased, 23, all);
    auto& exponent = reinterpret_cast<vector_int32_t&>(biased);
    asc_add_scalar(exponent, exponent, -2, all);
    asc_max_scalar(exponent, exponent, 1, all);
    asc_duplicate_scalar(unit, 127u);
    asc_select(biased, unit, biased, zero_group);

    vector_uint32_t second_group, high_scale;
    asc_duplicate_scalar(second_group, 32u);
    asc_gather(high_scale, biased, second_group);
    asc_shiftleft_scalar(high_scale, high_scale, 8, all);
    asc_or(scale_pair, biased, high_scale, all);  // lane 0 holds both bytes

    // Subtracting the scale exponent from the FP32 magnitude bits gives
    // the same ordered comparison key as the reference's folded LUT.
    vector_int32_t delta, key;
    asc_add_scalar(delta, exponent, -127, all);
    asc_shiftleft_scalar(delta, delta, 23, all);
    asc_sub(key, reinterpret_cast<vector_int32_t&>(mag), delta, all);
    vector_uint32_t code;
    asc_duplicate_scalar(code, 0u);
    round_e2m1_boundary<1, 0x3e800000>(code, key, all);  // 0.25
    round_e2m1_boundary<2, 0x3f400000>(code, key, all);  // 0.75
    round_e2m1_boundary<3, 0x3fa00000>(code, key, all);  // 1.25
    round_e2m1_boundary<4, 0x3fe00000>(code, key, all);  // 1.75
    round_e2m1_boundary<5, 0x40200000>(code, key, all);  // 2.5
    round_e2m1_boundary<6, 0x40600000>(code, key, all);  // 3.5
    round_e2m1_boundary<7, 0x40a00000>(code, key, all);  // 5

    vector_bool negative;
    vector_uint32_t signed_code, even, odd;
    asc_lt_scalar(negative, values, 0.0f, all);
    asc_add_scalar(signed_code, code, 8u, all);
    asc_select(code, signed_code, code, negative);
    asc_deintlv(even, odd, code, code);
    asc_shiftleft_scalar(odd, odd, 4, low);
    asc_or(even, even, odd, low);
    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(packed), even, low);
}

__simd_vf__ inline void vf_finish_q(__ubuf__ float* scores, __ubuf__ float* sin_table,
                                    __ubuf__ float* cos_table, __ubuf__ uint8_t* packed,
                                    __ubuf__ uint8_t* scale_bytes, uint32_t rows) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane;
    vector_uint32_t one, partner, even_sign;
    asc_arange(lane, int32_t{0});
    asc_duplicate_scalar(one, 1u);
    asc_xor(partner, reinterpret_cast<vector_uint32_t&>(lane), one, all);
    asc_shiftleft_scalar(even_sign, partner, 31, all);

    for (uint32_t r = 0; r < rows; ++r) {
        vector_float first, tail, sine, cosine, rotated;
        vector_uint32_t paired, scales0, scales1;
        asc_loadalign(first, scores + r * 128);
        asc_loadalign(tail, scores + r * 128 + 64);
        asc_loadalign(sine, sin_table + r * 64);
        asc_loadalign(cosine, cos_table + r * 64);
        asc_gather(paired, reinterpret_cast<vector_uint32_t&>(tail), partner);
        asc_xor(paired, paired, even_sign, all);
        asc_mul(rotated, tail, cosine, all);
        asc_mula(rotated, reinterpret_cast<vector_float&>(paired), sine, all);

        quantize_pair(first, packed + r * kPackedHead, scales0);
        quantize_pair(rotated, packed + r * kPackedHead + 32, scales1);
        asc_shiftleft_scalar(scales1, scales1, 16, all);
        asc_or(scales0, scales0, scales1, all);
        asc_storealign_1st(reinterpret_cast<__ubuf__ uint32_t*>(scale_bytes + r * kScalePitch), scales0);
    }
}

__simd_vf__ inline void vf_finish_w(__ubuf__ float* scores, float scale, uint32_t rows) {
    const auto half = asc_create_mask_b32(PAT_VL32);
    for (uint32_t r = 0; r < rows; ++r) {
        vector_float values;
        asc_loadalign(values, scores + r * kHeads);
        asc_mul_scalar(values, values, scale, half);
        asc_storealign(scores + r * kHeads, values, half);
    }
}

__aicore__ inline void finish_q(__ubuf__ float* scores, __gm__ float* sin_table, __gm__ float* cos_table,
                               __gm__ uint8_t* q, __gm__ uint8_t* sf, uint32_t rows) {
    constexpr ub_ptr<float> sin_tile(kEpilogueRows, kRopeChannels, kSinOffset);
    constexpr ub_ptr<float> cos_tile(kEpilogueRows, kRopeChannels, kCosOffset);
    constexpr ub_ptr<uint8_t> packed(kEpilogueRows, kPackedHead, kPackedOffset);
    constexpr ub_ptr<uint8_t> scales(kEpilogueRows, kScalePitch, kScaleOffset);
    copy_gm_to_ub(sin_tile.ptr(), sin_table, rows, kRopeChannels, kRopeChannels * sizeof(float));
    copy_gm_to_ub(cos_tile.ptr(), cos_table, rows, kRopeChannels, kRopeChannels * sizeof(float));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vf_finish_q(scores, sin_tile.ptr(), cos_tile.ptr(), packed.ptr(), scales.ptr(), rows);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ub_to_gm(q, packed, rows, kPackedHead, kHeads * kPackedHead);
    copy_ub_to_gm(sf, scales, rows, kGroupCount, kHeads * kGroupCount);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void finish_w(__ubuf__ float* scores, __gm__ float* w, float scale, uint32_t rows) {
    vf_finish_w(scores, scale, rows);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const ub_ptr<float> tile(rows, kHeads, reinterpret_cast<uintptr_t>(scores));
    copy_ub_to_gm(w, tile, rows, kHeads, kHeads * sizeof(float));
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

} // namespace deep_gemm::ipqw
