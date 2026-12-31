#pragma once

#include <deep_gemm/mega_compressor_waves.hpp>
#include <deep_gemm/simd/mega_compressor_short.hpp>
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include <deep_gemm/simd/mega_compressor_pair.hpp>
#endif

namespace deep_gemm::mega_compressor {

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__aicore__ __forceinline__ void project_c1_decode(const Args& a) {
    constexpr uint32_t Hidden = 5120, kM = 48, kN = 32, kK = 512, kMadK = 256;
    constexpr uint32_t kStages = 2;
    static_assert(Hidden % kK == 0 && kK % kMadK == 0);
    constexpr l1_ptr<bfloat16_t> l1a(kM, kK);
    constexpr l1_ptr<bfloat16_t> l1b(kN, kK, l1a.offset(kStages));
    constexpr l0a_ptr<bfloat16_t> l0a(kM, kMadK);
    constexpr l0b_ptr<bfloat16_t> l0b(kN, kMadK);
    constexpr l0c_ptr<float> l0c(kM, kN);
    static_assert(l1b.offset(kStages) <= L1SizeBytes && l0c.offset(1) <= L0CSizeBytes);
    static_assert(l0a.offset(kStages) <= L0ASizeBytes && l0b.offset(kStages) <= L0BSizeBytes);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> x_ready{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> w_ready{kStages};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    notify<PIPE_MTE1, PIPE_MTE2, kStages>(l1_free);
    notify<PIPE_M, PIPE_MTE1, kStages>(l0_free);

    const gm_ptr<bfloat16_t> x(Hidden, a.x);
    const gm_ptr<bfloat16_t> dst(512, a.out);
    const uint32_t block = asc_get_block_idx();
    const uint32_t row = (block % 2) * kM;
    const uint32_t col = (block / 2) * kN;
    const bool weight_first = (block & 2) != 0;
    const gm_ptr<bfloat16_t> w(Hidden, a.wkv);
    const auto wt = w.index(col % 512, 0);
    const auto acc = l0c.as_mad_aligned(kM, kN);
    for (uint32_t k = 0; k < Hidden; k += kK) {
        const uint32_t l1 = k / kK % kStages;
        wait(l1_free, l1);
        if (weight_first) {
            copy_gm_to_l1(l1b[l1], wt.index(0, k), kN, kK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify(w_ready, l1);
            copy_gm_to_l1(l1a[l1], x.index(row, k), kM, kK);
            notify(x_ready, l1);
        } else {
            copy_gm_to_l1(l1a[l1], x.index(row, k), kM, kK);
            notify(x_ready, l1);
            copy_gm_to_l1(l1b[l1], wt.index(0, k), kN, kK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify(w_ready, l1);
        }
        // Start the first L0 transfer as soon as that operand is ready.
        // All later slices can reuse both operands without extra waits.
        #pragma unroll
        for (uint32_t inner = 0; inner < kK; inner += kMadK) {
            const uint32_t stage = (k + inner) / kMadK % kStages;
            const auto at = l0a[stage].as_mad_aligned(kM, kMadK);
            wait(l0_free, stage);
            if (inner == 0 && weight_first) {
                wait(w_ready, l1);
                copy_l1_to_l0b(l0b[stage], l1b[l1], 0, inner);
                wait(x_ready, l1);
                copy_l1_to_l0a(at, l1a[l1], 0, inner);
            } else {
                if (inner == 0) wait(x_ready, l1);
                copy_l1_to_l0a(at, l1a[l1], 0, inner);
                if (inner == 0) wait(w_ready, l1);
                copy_l1_to_l0b(l0b[stage], l1b[l1], 0, inner);
            }
            notify(l0_ready, stage);
            wait(l0_ready, stage);
            const auto flag = k + inner + kMadK == Hidden
                ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
            mad(acc, at, l0b[stage], kM, kN, kMadK, flag, k + inner == 0);
            notify(l0_free, stage);
        }
        notify(l1_free, l1);
    }
    copy_l0c_to_gm(dst.index(row, col).ptr(), acc, kM, kN, dst.stride_outer);
    wait<PIPE_MTE1, PIPE_MTE2, kStages>(l1_free);
    wait<PIPE_M, PIPE_MTE1, kStages>(l0_free);
}

template <bool Tail>
__aicore__ __forceinline__ void project_c1_prefill(const Args& a, uint32_t wave) {
    constexpr uint32_t Hidden = 5120, kM = Tail ? 128 : 256, kN = 128, kK = 128, kMadK = Tail ? 128 : 64;
    constexpr uint32_t kStages = 2;
    constexpr uint32_t kL1Stages = 4;
    static_assert(Hidden % kK == 0 && kK % kMadK == 0);
    constexpr l1_ptr<bfloat16_t> l1a(kM, kK);
    constexpr l1_ptr<bfloat16_t> l1b(kN, kK, l1a.offset(Tail ? 8 : kL1Stages));
    constexpr l0a_ptr<bfloat16_t> l0a(kM, kMadK);
    constexpr l0b_ptr<bfloat16_t> l0b(kN, kMadK);
    constexpr l0c_ptr<float> l0c(kM, kN);
    static_assert(l1b.offset(kL1Stages) <= L1SizeBytes && l0c.offset(1) <= L0CSizeBytes);
    static_assert(l0a.offset(kStages) <= L0ASizeBytes && l0b.offset(kStages) <= L0BSizeBytes);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> x_ready{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> w_ready{kL1Stages};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    if (wave == 0) notify<PIPE_MTE1, PIPE_MTE2, kL1Stages>(l1_free);
    if (wave == 0) notify<PIPE_M, PIPE_MTE1, kStages>(l0_free);

    const gm_ptr<bfloat16_t> x(Hidden, a.x);
    const gm_ptr<bfloat16_t> dst(512, a.scratch);
    const uint32_t block = asc_get_block_idx();
    const uint32_t row = (Tail ? 2048 + (wave-1)*1024 : 0) + (block / 4) * kM;
    const uint32_t col = (block % 4) * kN;
    const bool weight_first = (block & 1) != 0;
    const gm_ptr<bfloat16_t> w(Hidden, a.wkv);
    const auto wt = w.index(col % 512, 0);
    // The two 128-row tail blocks live in separate L0C slices.
    constexpr uint32_t shared = 28;
    const auto acc = l0c[Tail ? wave+1 : 0].as_mad_aligned(kM, kN);
    if constexpr (Tail) {
        if (wave == 1) {
            constexpr l1_ptr<bfloat16_t> both(128,128);
            constexpr l1_ptr<bfloat16_t> wt1(128,128,both.offset(8));
            constexpr l0a_ptr<bfloat16_t> ax(128,64);
            constexpr l0b_ptr<bfloat16_t> bw(128,64);
            for (uint32_t panel=0; panel<shared; ++panel) {
                const uint32_t slot=panel%4;
                wait(l1_free,slot);
                copy_gm_to_l1(both[2*slot],x.index(row,panel*128),128,128);
                copy_gm_to_l1(both[2*slot+1],x.index(row+1024,panel*128),128,128);
                copy_gm_to_l1(wt1[slot],wt.index(0,panel*128),128,128,
                              asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                notify(x_ready,slot);
                wait(x_ready,slot);
                #pragma unroll
                for (uint32_t p=0;p<2;++p) {
                    wait(l0_free,p);
                    copy_l1_to_l0b(bw[2*p],wt1[slot],0,p*64);
                    #pragma unroll
                    for (uint32_t r=0;r<2;++r) {
                        copy_l1_to_l0a(ax[2*p+r],both[2*slot+r],0,p*64);
                        notify(l0_ready,2*p+r);
                        wait(l0_ready,2*p+r);
                        mad(l0c[2+r],ax[2*p+r],bw[2*p],128,128,64,
                            asc_unit_flag_mode::ENABLE_KEEP, panel==0 && p==0);
                    }
                    notify(l0_free,p);
                }
                notify(l1_free,slot);
            }
        }
    }
    for (uint32_t k = Tail ? shared*128 : 0; k < Hidden; k += kK) {
        const uint32_t l1 = k / kK % kL1Stages;
        // After the shared panels, the second input tile in each slot
        // is free. Keep four more weight panels there for the last wave.
        static_assert(l1b.offset(8) <= L1SizeBytes);
        const bool preserve = Tail && k < (shared+8)*kK;
        const bool in_a = preserve && k >= (shared+4)*kK;
        const auto weight_panel = in_a ? l1a[2*l1+1] : l1b[l1 + (preserve ? 4 : 0)];
        wait(l1_free, l1);
        if (weight_first) {
            if (!preserve || wave == 1) copy_gm_to_l1(weight_panel, wt.index(0, k), kN, kK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify(w_ready, l1);
            copy_gm_to_l1(l1a[Tail ? 2*l1 : l1], x.index(row, k), kM, kK);
            notify(x_ready, l1);
        } else {
            copy_gm_to_l1(l1a[Tail ? 2*l1 : l1], x.index(row, k), kM, kK);
            notify(x_ready, l1);
            if (!preserve || wave == 1) copy_gm_to_l1(weight_panel, wt.index(0, k), kN, kK, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify(w_ready, l1);
        }
        // Start the first L0 transfer as soon as that operand is ready.
        // All later slices can reuse both operands without extra waits.
        #pragma unroll
        for (uint32_t inner = 0; inner < kK; inner += kMadK) {
            const uint32_t stage = (k + inner) / kMadK % kStages;
            const auto at = l0a[stage].as_mad_aligned(kM, kMadK);
            wait(l0_free, stage);
            if (inner == 0 && weight_first) {
                wait(w_ready, l1);
                copy_l1_to_l0b(l0b[Tail ? stage : 2*stage], weight_panel, 0, inner);
                wait(x_ready, l1);
                copy_l1_to_l0a(at, l1a[Tail ? 2*l1 : l1], 0, inner);
            } else {
                if (inner == 0) wait(x_ready, l1);
                copy_l1_to_l0a(at, l1a[Tail ? 2*l1 : l1], 0, inner);
                if (inner == 0) wait(w_ready, l1);
                copy_l1_to_l0b(l0b[Tail ? stage : 2*stage], weight_panel, 0, inner);
            }
            notify(l0_ready, stage);
            wait(l0_ready, stage);
            const auto flag = k + inner + kMadK == Hidden
                ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
            mad(acc, at, l0b[Tail ? stage : 2*stage], kM, kN, kMadK, flag, k + inner == 0);
            notify(l0_free, stage);
        }
        notify(l1_free, l1);
    }
    copy_l0c_to_gm(dst.index(row, col).ptr(), acc, kM, kN, dst.stride_outer, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
    if (wave == 2) wait<PIPE_MTE1, PIPE_MTE2, kL1Stages>(l1_free);
    if (wave == 2) wait<PIPE_M, PIPE_MTE1, kStages>(l0_free);
}

// C1 Prefill reserves 12288 bytes of UB per AIV. The first 256 bytes hold Args.
// Wave-local records: gamma [512,1536), addresses [1536,1792), RoPE [2048,10240).
__simt_vf__ __aicore__ __launch_bounds__(512) inline void c1_prefetch(
    __ubuf__ const Args* a, uint32_t vec, uint32_t first) {
    const uint32_t tid = threadIdx.x;
    if (tid < 256)
        reinterpret_cast<__ubuf__ B16Word*>(512)[tid] =
            reinterpret_cast<__gm__ const B16Word*>(a->gamma)[tid];
    const uint32_t group = tid / 16;
    const uint32_t row = first + vec*16 + (group/16)*1024 + group%16;
    const int32_t slot = reinterpret_cast<__gm__ const int32_t*>(a->slots)[row];
    const int64_t pos = a->pos64 ? reinterpret_cast<__gm__ const int64_t*>(a->positions)[row]
                                 : reinterpret_cast<__gm__ const int32_t*>(a->positions)[row];
    const bool valid = slot >= 0 && uint64_t(slot) < uint64_t(a->pages)*a->page_size &&
                       pos >= 0 && uint64_t(pos) < a->trig_rows;
    if (tid % 16 == 0)
        reinterpret_cast<__ubuf__ uintptr_t*>(1536)[group] = valid
            ? a->cache + uint64_t(slot/a->page_size)*a->page_stride + uint64_t(slot%a->page_size)*288 : 0;
    if (valid) {
        #pragma unroll
        for (uint32_t j=0; j<4; ++j) {
            const uint32_t c = tid%16 + j*16;
            reinterpret_cast<__ubuf__ float*>(2048)[group*64+c] =
                reinterpret_cast<__gm__ const float*>(a->trig)[pos*64+c];
        }
    }
}

// AIV prepares both rows while the Cube is computing the projection.
__simt_vf__ __aicore__ __launch_bounds__(256) inline void c1_prepare(
    __ubuf__ const Args* a, uint32_t vec) {
    if (vec >= 48) return;
    const uint32_t tid = threadIdx.x;
    reinterpret_cast<__ubuf__ B16Word*>(3072)[tid] = reinterpret_cast<__gm__ const B16Word*>(a->gamma)[tid];
    if (tid >= 128) return;
    const uint32_t group = tid / 64, row = 2*vec + group;
    const int32_t slot = reinterpret_cast<__gm__ const int32_t*>(a->slots)[row];
    const int64_t pos = a->pos64 ? reinterpret_cast<__gm__ const int64_t*>(a->positions)[row]
                                 : reinterpret_cast<__gm__ const int32_t*>(a->positions)[row];
    const bool valid = slot >= 0 && uint64_t(slot) < uint64_t(a->pages)*a->page_size &&
                       pos >= 0 && uint64_t(pos) < a->trig_rows;
    if (tid % 64 == 0)
        reinterpret_cast<__ubuf__ uintptr_t*>(4096)[group] = valid
            ? a->cache + uint64_t(slot/a->page_size)*a->page_stride + uint64_t(slot%a->page_size)*288 : 0;
    if (valid)
        reinterpret_cast<__ubuf__ float*>(4352)[tid] =
            reinterpret_cast<__gm__ const float*>(a->trig)[pos*64 + tid%64];
}

template <uint32_t RecordBytes>
__simt_vf__ __aicore__ __launch_bounds__(256) inline void c1_two(
    __ubuf__ const Args* a, uint32_t vec) {
    uint32_t group = threadIdx.x / 128;
    uint32_t j = threadIdx.x % 128;
    uint32_t lane = j % 32;
    uint32_t row = 2*vec + group;
    if (vec >= 48) return;
    const auto x = reinterpret_cast<__gm__ const B16Word*>(a->out) + row * 256;
    const auto gamma = reinterpret_cast<__ubuf__ const B16Word*>(3072);
    auto sums = reinterpret_cast<__ubuf__ volatile float*>(512) + group*256;
    const uint32_t c = j*2;
    float2 lo = __bfloat1622float2(__builtin_bit_cast(bfloat16x2_t, x[j]));
    float2 hi = __bfloat1622float2(__builtin_bit_cast(bfloat16x2_t, x[j+128]));
    sums[c] = fmaf(hi.x,hi.x,lo.x*lo.x);
    sums[c+1] = fmaf(hi.y,hi.y,lo.y*lo.y);
    const auto record = reinterpret_cast<__ubuf__ const uintptr_t*>(4096)[group];
    const auto gm0 = gamma[j];
    const auto gm1 = gamma[j+128];
    asc_syncthreads();
    float p[2];
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        uint32_t k = lane*4 + i*2;
        p[i] = ((sums[k]+sums[k+1])+sums[k+128])+sums[k+129];
    }
    float sum = p[0]+p[1];
    #pragma unroll
    for (uint32_t d = 1; d < 32; d *= 2)
        sum += asc_shfl_xor(sum, d);
    const float mean = fmaf(sum, 1.f/512.f, a->eps);
    float r = 1.f / sqrtf(mean);
    const float z = mean * r;
    const float err = fmaf(-z, r, 1.f) - fmaf(mean, r, -z) * r;
    r = fmaf(0.5f * r, err, r);
    const bool store = record != 0;
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t col = c + i*256;
        float2 v = i == 0 ? lo : hi;
        const auto wt = __bfloat1622float2(__builtin_bit_cast(bfloat16x2_t, i == 0 ? gm0 : gm1));
        const auto norm = __floats2bfloat162_rn((v.x*r)*wt.x,(v.y*r)*wt.y);
        reinterpret_cast<__gm__ B16Word*>(a->out)[row*256+col/2] = __builtin_bit_cast(uint32_t,norm);
        if (store) {
            auto q = __bfloat1622float2(norm);
            if (col >= 448) {
                auto trig = reinterpret_cast<__ubuf__ const float*>(4352) + group*64;
                const float co = trig[lane], si = trig[lane+32];
                q = __bfloat1622float2(__floats2bfloat162_rn(fmaf(q.x,co,-q.y*si),fmaf(q.x,si,q.y*co)));
            }
            write_b16_pair<RecordBytes>(reinterpret_cast<__gm__ uint8_t*>(record),col,q.x,q.y);
        }
    }
}
// Each lane processes two adjacent columns per 64-column stripe.
// A warp owns one independent row. Match the four FP32 accumulation
// chains and the adjacent pair reduction of the TileLang SIMD reference.
template <uint32_t RecordBytes, bool Tail>
__simt_vf__ __aicore__ __launch_bounds__(512) inline void c1_warp(
    __ubuf__ const Args* a, uint32_t vec, uint32_t first) {
    const uint32_t lane = threadIdx.x % 32;
    const auto gamma = reinterpret_cast<__ubuf__ const uint64_t*>(512);
    // Tail waves consume a single row per warp, using the preloaded
    // metadata for the corresponding half of the 2048-row window.
    for (uint32_t part=0; part<(Tail ? 1u : 2u); ++part) {
        const uint32_t row = first + vec*16 + threadIdx.x/32 + part*1024;
        const auto x = reinterpret_cast<__gm__ const B16Word*>(a->scratch) + row * 256;
        const uint32_t group = (Tail ? uint32_t(first == 3072) : part)*16 + threadIdx.x/32;
        const auto addr = reinterpret_cast<__ubuf__ const uintptr_t*>(1536)[group];
        using Pair64 = uint64_t __attribute__((ext_vector_type(2), may_alias));
        FourFloats v[4];
        #pragma unroll
        for (uint32_t i=0; i<2; ++i) {
            const auto pair = reinterpret_cast<__gm__ const Pair64*>(x)[i*32+lane];
            v[2*i]=unpack_bf16_quad(pair[0]);
            v[2*i+1]=unpack_bf16_quad(pair[1]);
        }
        // A lane owns eight adjacent features and their counterparts 256 columns later.
        // Exchange four partial sums with the corresponding lane 128 columns away.
        float a0[4],a1[4];
        #pragma unroll
        for(uint32_t k=0;k<4;++k){
            a0[k]=fmaf(v[2][k],v[2][k],v[0][k]*v[0][k]);
            a1[k]=fmaf(v[3][k],v[3][k],v[1][k]*v[1][k]);
        }
        float p[4],q0[4];
        #pragma unroll
        for(uint32_t k=0;k<4;++k){
            const float z=asc_shfl_xor(lane<16?a1[k]:a0[k],16);
            p[k]=lane<16?a0[k]:z;
            q0[k]=lane<16?z:a1[k];
        }
        float total=(((p[0]+p[1])+q0[0])+q0[1])+(((p[2]+p[3])+q0[2])+q0[3]);
        total+=asc_shfl_xor(total,16);
        #pragma unroll
        for(uint32_t d=1;d<16;d*=2) total+=asc_shfl_xor(total,d);
        const float mean = fmaf(total, 1.f/512.f, a->eps);
        float r = 1.f / sqrtf(mean);
        const float z = mean * r;
        const float err = fmaf(-z, r, 1.f) - fmaf(mean, r, -z) * r;
        r = fmaf(0.5f * r, err, r);
        const bool store = addr != 0;
        #pragma unroll
        for (uint32_t i=0; i<2; ++i) {
            const uint32_t c=i*256+lane*8;
            FourFloats vals[2];
            Pair64 result;
            #pragma unroll
            for(uint32_t j=0;j<2;++j){
                FourFloats gm = unpack_bf16_quad(gamma[c/4+j]);
                FourFloats values;
                #pragma unroll
                for (uint32_t k=0;k<4;++k) values[k]=(v[2*i+j][k]*r)*gm[k];
                const auto normalized=pack_bf16_quad(values);
                result[j]=normalized;
                vals[j]=unpack_bf16_quad(normalized);
            }
            reinterpret_cast<__gm__ Pair64*>(a->out)[row*64+c/8]=result;
            if(store){
                if(c>=448){
                    const auto trig=reinterpret_cast<__ubuf__ const float*>(2048)+group*64;
                    #pragma unroll
                    for(uint32_t j=0;j<2;++j){
                        #pragma unroll
                        for(uint32_t k=0;k<2;++k){
                            const uint32_t u=(c-448)/2+j*2+k;
                            const float co=trig[u],si=trig[u+32];
                            const float l=vals[j][2*k],h=vals[j][2*k+1];
                            vals[j][2*k]=fmaf(l,co,-h*si);
                            vals[j][2*k+1]=fmaf(l,si,h*co);
                        }
                        vals[j]=unpack_bf16_quad(pack_bf16_quad(vals[j]));
                    }
                }
                float mx[2];
                #pragma unroll
                for(uint32_t j=0;j<2;++j){
                    auto q=vals[j];
                    mx[j]=fmaxf(fmaxf(fabsf(q[0]),fabsf(q[1])),fmaxf(fabsf(q[2]),fabsf(q[3])));
                }
                float amax=fmaxf(mx[0],mx[1]);
                amax=fmaxf(amax,asc_shfl_xor(amax,1));
                const float scale=fminf(fmaxf(amax,6.f/512.f)*(1.f/6.f),448.f);
                const uint32_t code=__asc_cvt_float_to_fp8(scale,__ASC_SATFINITE,__ASC_E4M3);
                const float inv=1.f/positive_e4m3_value(code);
                uint32_t payload=0;
                #pragma unroll
                for(uint32_t j=0;j<2;++j){
                    auto q=vals[j];
                    const uint32_t lo=fp4_pair(q[0]*inv,q[1]*inv);
                    const uint32_t hi=fp4_pair(q[2]*inv,q[3]*inv);
                    payload|=(lo|(hi<<8))<<(16*j);
                }
                auto record=reinterpret_cast<__gm__ uint8_t*>(addr);
                if((reinterpret_cast<uintptr_t>(record)&3u)==0)
                    reinterpret_cast<__gm__ uint32_t*>(record)[c/8]=payload;
                else {
                    #pragma unroll
                    for(uint32_t j=0;j<4;++j) record[c/2+j]=static_cast<uint8_t>(payload>>(8*j));
                }
                if((lane&1u)==0) record[256+c/16]=static_cast<uint8_t>(code);
            }
        }
    }
}


#endif

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool IndexBF16 = false>
__aicore__ __forceinline__ void run_c1(const Args& a) {
    static_assert(Ratio == 1);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if constexpr (Hidden == 5120 && Ratio == 1 && Cores == 32 && RotaryDim == 64 && !Neox && RecordBytes == 288) {
        if (!a.wgate && !a.state && !a.used && a.out_rows == a.tokens &&
            ((a.tokens == 96 && a.batch == 96 && !a.cu && !a.cu_out) ||
             (a.tokens == 4096 && a.cu && a.cu_out))) {
            if DG_IS_AIV { copy_prefill_args_to_ub(a); }
            const uint32_t waves = a.tokens == 96 ? 1 : 3;
            for (uint32_t wave=0; wave<waves; ++wave) {
                if DG_IS_AIC {
                    if (a.tokens == 96)
                        project_c1_decode(a);
                    else
                        if (!wave) project_c1_prefill<false>(a, wave);
                        else project_c1_prefill<true>(a, wave);
                    asc_sync_inter_arrive(PIPE_FIX, wave);
                    asc_sync_inter_wait(PIPE_FIX, wave);
                    set_intra_block(PIPE_FIX, 0, wave);
                    set_intra_block(PIPE_FIX, 1, wave);
                } else {
                    const uint32_t sub = asc_get_sub_block_id();
                    if (a.tokens == 96) {
                        asc_vf_call<c1_prepare>(cce::dim3(256), reinterpret_cast<__ubuf__ const Args*>(0),
                                                asc_get_block_idx()*2+sub);
                        asc_sync_pipe(PIPE_ALL);
                    }
                    if (a.tokens == 4096 && wave < 2) {
                        asc_vf_call<c1_prefetch>(cce::dim3(512), reinterpret_cast<__ubuf__ const Args*>(0),
                                                 asc_get_block_idx()*2+sub, wave*2048);
                        asc_sync_pipe(PIPE_ALL);
                    }
                    wait_intra_block(PIPE_V, sub, wave);
                    const auto arg = reinterpret_cast<__ubuf__ const Args*>(0);
                    const uint32_t vec = asc_get_block_idx()*2+sub;
                    if (a.tokens == 96)
                        asc_vf_call<c1_two<RecordBytes>>(cce::dim3(256), arg, vec);
                    else if (!wave)
                        asc_vf_call<c1_warp<RecordBytes, false>>(cce::dim3(512), arg, vec, 0u);
                    else
                        asc_vf_call<c1_warp<RecordBytes, true>>(cce::dim3(512), arg, vec, 1024+wave*1024);
                    asc_sync_pipe(PIPE_ALL);
                }
            }
            return;
        }
    }
#endif
    run_generic_kv<Hidden, Cores, Ratio, RecordBytes, RotaryDim, Neox>(a);
}

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool IndexBF16 = false>
__global__ __mix__(1, 2) void mega_compressor_impl(LaunchArgs) {
    asc_init();
    const auto& launch_args = get_replicated_args<LaunchArgs>();
    run_c1<Hidden, Cores, Ratio, RecordBytes, RotaryDim, Neox, IndexBF16>(launch_args.kv);
}

} // namespace deep_gemm::mega_compressor
