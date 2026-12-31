#pragma once

#include <deep_gemm/simd/mega_compressor.hpp>

namespace deep_gemm::mega_compressor {

using B16Word [[gnu::may_alias]] = uint32_t;

template <uint32_t RecordBytes>
__simt_callee__ __aicore__ inline void write_b16_pair(
    __gm__ uint8_t* record, uint32_t c, float x, float y) {
    constexpr uint32_t group = RecordBytes == 288 ? 16 : 32;
    float amax = fmaxf(fabsf(x), fabsf(y));
    #pragma unroll
    for (uint32_t d = group / 4; d; d /= 2)
        amax = fmaxf(amax, asc_shfl_xor(amax, d));
    if constexpr (RecordBytes == 288) {
        const float scale = fminf(fmaxf(amax, 6.f / 512.f) * (1.f / 6.f), 448.f);
        const uint32_t code = __asc_cvt_float_to_fp8(scale, __ASC_SATFINITE, __ASC_E4M3);
        const float inv = 1.f / positive_e4m3_value(code);
        record[c / 2] = static_cast<uint8_t>(encode_e2m1(x * inv) | (encode_e2m1(y * inv) << 4));
        if (c % group == 0)
            record[256 + c / group] = static_cast<uint8_t>(code);
    } else {
        const float scale = fmaxf(amax, 1.e-4f) * (1.f / 448.f);
        const uint32_t code = ((__float_as_uint(scale) - 1) >> 23) + 1;
        const float inv = __uint_as_float((254u - code) << 23);
        // Odd page strides can change alignment from one record to the next.
        if ((reinterpret_cast<uintptr_t>(record) & 1u) == 0) {
            using Payload [[gnu::may_alias]] = uint16_t;
            const auto packed = __asc_cvt_float2_to_fp8x2(
                float2{x * inv, y * inv}, __ASC_SATFINITE, __ASC_E4M3);
            reinterpret_cast<__gm__ Payload*>(record)[c / 2] = packed;
        } else {
            record[c] = __asc_cvt_float_to_fp8(x * inv, __ASC_SATFINITE, __ASC_E4M3);
            record[c + 1] = __asc_cvt_float_to_fp8(y * inv, __ASC_SATFINITE, __ASC_E4M3);
        }
        if (c % group == 0)
            record[512 + c / group] = static_cast<uint8_t>(code);
    }
}

} // namespace deep_gemm::mega_compressor
