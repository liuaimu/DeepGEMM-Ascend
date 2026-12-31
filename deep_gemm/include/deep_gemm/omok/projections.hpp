#pragma once
#include <deep_gemm/omok/layout.hpp>
#include <deep_gemm/omok/barrier.hpp>
#include <deep_gemm/omok/gemm.hpp>
#include <deep_gemm/experimental/v41f_qkv_lora.hpp>
#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>
#include <deep_gemm/m2_prepare.hpp>
#include <simt_api/asc_simt.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>
#include <simt_api/asc_bf16.h>

namespace deep_gemm::omok {

__simt_vf__ __aicore__ __launch_bounds__(256) inline void transpose_sf(
        Scale src, Scale dst, uint32_t m, uint32_t k, uint32_t aiv) {
    // MTE3 refills PackedSF. The transpose also changes the writer of each
    // SF slot when successive projections have different K (e.g. WQA/WQB).
    for (uint32_t i = aiv*wave + threadIdx.x; i < m*k; i += workers)
        asc_stcg(dst + (i % k) * m + i / k, asc_ldcg(src + i));
}

// Reuse the same MX32 conversion as the shared expert. GEMM expects column
// major pairs of E8M0, whereas the communication buffer is token major.
template<uint32_t K>
__aicore__ inline void quantize(Record p, BF x, uint32_t m) {
    if DG_IS_AIV {
        m2_prepare::PrepareInputs<true>::quantize_input<K, K, false>(
            {K, reinterpret_cast<uintptr_t>(x)}, p[Quant], p[PackedSF], m, vector_id(), 64);
    }
    Barrier{}();
    if DG_IS_AIV {
        asc_vf_call<transpose_sf>(cce::dim3(wave), address<int16_t>(p,PackedSF), address<int16_t>(p,SF),
                                  m, K/64, vector_id());
    }
    Barrier{}();
}

template<uint32_t K>
__aicore__ inline void linear(Record p, BF x, Record w, int key, BF y, uint32_t m, uint32_t n) {
    quantize<K>(p,x,m);
    fp8_nt(address<float8_e4m3_t>(p,Quant), address<int16_t>(p,SF),
           address<float8_e4m3_t>(w,key), address<int16_t>(w,key+1), y, m,n,K);
    Barrier{}();
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void rms_rows(
        BF input, BF gamma, BF output, float eps, uint32_t rows, uint32_t stride,
        uint32_t channels, uint32_t aiv) {
    // One warp per row. In-place is safe because all reads for the reduction
    // finish before the first write and each element has a unique owner.
    uint32_t lane = threadIdx.x % 32;
    for (uint32_t row = (aiv*wave + threadIdx.x)/32; row < rows; row += workers/32) {
        float sum = 0;
        for (uint32_t i = lane; i < channels; i += 32) {
            float v = __bfloat162float(asc_ldcg(input+row*stride+i));
            sum += v*v;
        }
        for (uint32_t d = 16; d; d >>= 1) sum += asc_shfl_xor(sum, d);
        float factor = 1.f / sqrtf(sum/channels + eps);
        for (uint32_t i = lane; i < channels; i += 32)
            output[row*channels+i] = __float2bfloat16_rn(
                __bfloat162float(asc_ldcg(input+row*stride+i))*factor*__bfloat162float(gamma[i]));
    }
}

__aicore__ inline void norm(Record p, BF input, BF gamma, BF output, uint32_t rows,
                            uint32_t stride = hidden, uint32_t channels = hidden) {
    if DG_IS_AIV {
        asc_vf_call<rms_rows>(cce::dim3(wave), input, gamma, output, real(p,Epsilon),
                              rows, stride, channels, vector_id());
    }
    Barrier{}();
}

// Use the QKV LoRA kernel's exact norm, RoPE and MXFP8 SWA cache writer.
// The source may be the KV tail of [QA | KV] or one of the three main keys.
__aicore__ inline void store_keys(Record p, Record l, BF src, uint32_t stride, uint32_t rows,
                                  I32 positions, I32 slots) {
    using namespace deep_gemm::experimental;
    using L = TransformLayout<false>;
    if DG_IS_AIV {
        auto cache = address<uint8_t>(l,Cache);
        for (uint32_t row = vector_id(); row < rows; row += 64) {
            const uint32_t slot = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(slots)+row);
            if (slot >= l[Pages]*l[PageSize]) continue;
            const uint32_t pos = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(positions)+row);
            asc_copy_gm2ub_align(L::kCosSin.ptr(), address<float>(l,Trig)+uint64_t(pos)*64, 256);
            asc_copy_gm2ub_align(L::kNormWeight.ptr(), address<bfloat16_t>(l,KVNorm), dim*2);
            asc_copy_gm2ub_align(L::kInput.ptr(), src+row*stride, dim*2);
            notify<PIPE_MTE2,PIPE_V>(kTransformFull);
            wait<PIPE_MTE2,PIPE_V>(kTransformFull);
            vf_transform<false>(1, real(p,Epsilon), 0.f);
            notify<PIPE_V,PIPE_MTE3>(kTransformDone);
            wait<PIPE_V,PIPE_MTE3>(kTransformDone);
            uint64_t off = slot/l[PageSize]*l[PageStride] + slot%l[PageSize]*kKVCacheSlotBytes;
            copy_ub_to_gm(cache+off, reinterpret_cast<__ubuf__ uint8_t*>(L::kOutput.ptr()),
                          1, kKVCacheSlotBytes, kKVCacheSlotBytes);
            notify<PIPE_MTE3,PIPE_MTE2>(kStoresDone);
            wait<PIPE_MTE3,PIPE_MTE2>(kStoresDone);
        }
    }
    Barrier{}();
}

template<uint32_t Rows>
__aicore__ inline void output_projection(Record p, Record l, BF y) {
    constexpr uint32_t m = Rows <= 256 ? (Rows + 15)/16*16 : 256;
    experimental::WvOProjArgs args{
        address<float8_e4m3_t>(p,Context), address<int16_t>(p,ContextSF),
        address<float8_e4m3_t>(l,WV), address<int16_t>(l,WVScale),
        address<float8_e4m3_t>(l,WO), address<float8_e4m3_t>(p,Mid), address<int16_t>(p,MidSF),
        Rows, (Rows+15)/16*16, address<int16_t>(l,WOScale), y};
    experimental::v41f_wv_o_proj_body<m,Rows<=m>(args);
    Barrier{}();
}

} // namespace deep_gemm::omok
