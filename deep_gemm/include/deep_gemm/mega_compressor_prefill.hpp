#pragma once

#include <deep_gemm/mega_compressor_common.hpp>
#include <deep_gemm/simd/mega_compressor_prefill.hpp>

namespace deep_gemm::mega_compressor {

// Each Cube produces a 256-token by 128-channel tile for both KV and gate.
// A 2048-token wave uses all 32 Cubes. Both projections reuse the same L0A.
// FIX splits each FP32 result along M between the Cube's two Vector cores.
constexpr uint32_t kPrefillWaveRows = 2048;
constexpr uint32_t kProjectionRows = 256;
constexpr uint32_t kProjectionCols = 128;
// The FP32 pooling tile remains live until all SIMT warps have packed their rows.
constexpr uintptr_t kOwnerOffset = kPrefillProjectionBytes + 64 * 128 * sizeof(float);
static_assert(kOwnerOffset + kPrefillOwnerBytes <= UBSizeBytes);
constexpr uintptr_t kPrefillTileOffset = (sizeof(Args) + 63u) / 64u * 64u;

// Start the first three L1 panels while validating request boundaries.
__aicore__ inline void prime_kv(const Args& a) {
    constexpr uint32_t hidden = 5120, panel_k = 128, stages = 4;
    constexpr l1_ptr<bfloat16_t> l1a(kProjectionRows, panel_k);
    constexpr l1_ptr<bfloat16_t> l1b(kProjectionCols, panel_k, l1a.offset(stages));
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ready{0};
    uint32_t m, n;
    swizzled_block(asc_get_block_idx(), 8, 4, 4, false, true, m, n);
    const gm_ptr<bfloat16_t> x(hidden, a.x), kv(hidden, a.wkv), gate(hidden, a.wgate);
    #pragma unroll
    for (uint32_t slot = 0; slot < stages - 1; ++slot) {
        const uint32_t k = slot * panel_k;
        copy_gm_to_l1(l1a[slot], x.index(m * kProjectionRows, k), kProjectionRows, panel_k);
        copy_gm_to_l1(l1b[2*slot], kv.index(n * kProjectionCols, k), kProjectionCols, panel_k);
        copy_gm_to_l1(l1b[2*slot+1], gate.index(n * kProjectionCols, k), kProjectionCols, panel_k);
        notify(ready, slot);
    }
}

template <bool IndexBF16, bool KVOnly>
__aicore__ inline void project_prefill_tiles(const Args& a, uint32_t first, uintptr_t wi, uintptr_t oi) {
    constexpr uint32_t hidden = 5120, panel_k = 128, mad_k = 64, stages = 4;
    constexpr uint32_t panels = hidden / panel_k;
    constexpr l1_ptr<bfloat16_t> l1a(kProjectionRows, panel_k);
    constexpr l1_ptr<bfloat16_t> l1b(kProjectionCols, panel_k, l1a.offset(stages));
    constexpr l0a_ptr<bfloat16_t> l0a(kProjectionRows, mad_k);
    constexpr l0b_ptr<bfloat16_t> l0b(kProjectionCols, mad_k);
    constexpr l0c_ptr<float> l0c(kProjectionRows, kProjectionCols);
    constexpr ub_ptr<float> output(kProjectionRows / 2, kProjectionCols, kPrefillTileOffset);
    static_assert(l1b.offset(2 * stages) <= L1SizeBytes && l0a.offset(2) <= L0ASizeBytes);
    static_assert(l0b.offset(4) <= L0BSizeBytes && l0c.offset(2) <= L0CSizeBytes);
    static_assert(output.offset(2) <= kPrefillProjectionBytes);
    static_assert(kPrefillProjectionBytes + kPrefillOwnerBytes <= UBSizeBytes);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> l1_free{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> l1_ready{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> l0_free{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> l0_ready{0};
    // The two 2048-row waves share a single producer/consumer pipeline.
    static_assert(panels % stages == 0 && 2 * kPrefillWaveRows == 4096);
    if (!first) {
        if constexpr (KVOnly) notify(l1_free, stages-1);
        else notify<PIPE_MTE1, PIPE_MTE2, stages>(l1_free);
        notify<PIPE_M, PIPE_MTE1, 2>(l0_free);
    }

    uint32_t tile_m, tile_n;
    swizzled_block(asc_get_block_idx(), 8, 4, 4, false, true, tile_m, tile_n);
    const uint32_t col = tile_n * kProjectionCols;
    const gm_ptr<bfloat16_t> x(hidden, a.x), wkv(hidden, a.wkv), wgate(hidden, a.wgate);
    const auto prefetch = [&](uint32_t panel) __aicore__ {
        const uint32_t slot = panel % stages, k = (panel % panels) * panel_k;
        wait(l1_free, slot);
        copy_gm_to_l1(l1a[slot], x.index(tile_m * kProjectionRows + (panel / panels) * kPrefillWaveRows, k), kProjectionRows, panel_k);
        copy_gm_to_l1(l1b[2 * slot], wkv.index(col, k), kProjectionCols, panel_k);
        copy_gm_to_l1(l1b[2 * slot + 1], wgate.index(col, k), kProjectionCols, panel_k);
        notify(l1_ready, slot);
    };
    // Each index panel occupies one retired KV slot. 128x256 X has the
    // same footprint as 256x128 X. Only 32 columns of W are needed.
    constexpr uint32_t im = 128, in = 32, ik = 256, step = 128;
    constexpr l1_ptr<bfloat16_t> ix(im, ik);
    constexpr l1_ptr<bfloat16_t> iw(in, ik, l1a.offset(stages));
    constexpr l0a_ptr<bfloat16_t> ia(im, step);
    constexpr l0b_ptr<bfloat16_t> ib(in, step);
    constexpr l0c_ptr<float> ic(im, in);
    constexpr PipeEvent<PIPE_FIX, PIPE_M> acc_free{0};
    static_assert(ix.offset(1) == l1a.offset(1) && iw.offset(4) == l1b.offset(2));
    static_assert(ia.offset(2) <= L0ASizeBytes && ib.offset(2) <= L0BSizeBytes);
    const bool index_tail = !KVOnly && first != 0 && wi != 0;
    const uint32_t ir = asc_get_block_idx() * im;
    const gm_ptr<bfloat16_t> index_weight(hidden, wi);
    const auto load_index = [&](uint32_t i) __aicore__ {
        const uint32_t slot = i % stages;
        wait(l1_free, slot);
        copy_gm_to_l1(ix[slot], x.index(ir, i * ik), im, ik);
        copy_gm_to_l1(iw[4 * slot], index_weight.index(0, i * ik), in, ik,
                      asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        notify(l1_ready, slot);
    };
    if (!first && !KVOnly) {
        #pragma unroll
        for (uint32_t panel = 0; panel < stages - 1; ++panel)
            prefetch(panel);
    }

    for (uint32_t panel = 0; panel < panels; ++panel) {
        // Retired slots feed the next wave, then the W32 projection.
        const uint32_t next = panel + stages - 1;
        if (!first || next < panels)
            prefetch((first ? panels : 0) + next);
        else if (index_tail)
            load_index(next - panels);
        const uint32_t slot = panel % stages;
        wait(l1_ready, slot);
        #pragma unroll
        for (uint32_t part = 0; part < 2; ++part) {
            #pragma unroll
            for (uint32_t p = 0; p < panel_k / mad_k; ++p) {
                // L0A is reused by both products. Retire it only after Gate.
                if (!KVOnly || part == 0) wait(l0_free, p);
                const uint32_t b_slot = KVOnly ? 2 * part + p : p;
                if (part == 0) copy_l1_to_l0a(l0a[p], l1a[slot], 0, p * mad_k);
                copy_l1_to_l0b(l0b[b_slot], l1b[2 * slot + part], 0, p * mad_k);
                notify(l0_ready, b_slot);
                wait(l0_ready, b_slot);
                const bool final = panel + 1 == panels && p + 1 == panel_k / mad_k;
                mad(l0c[part], l0a[p], l0b[b_slot], kProjectionRows, kProjectionCols, mad_k,
                    final ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    panel == 0 && p == 0);
                if (!KVOnly || part == 1) notify(l0_free, p);
            }
            if (panel + 1 == panels) {
                // Both Vectors must finish reading wave zero before reusing their UB.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
                if (first && part == 0) {
                    wait_intra_block(PIPE_FIX, 0, 2);
                    wait_intra_block(PIPE_FIX, 1, 2);
                }
#else
                if (first && part == 0) asc_sync_block_wait(PIPE_FIX, 2);
#endif
                copy_l0c_to_ub(output[part], l0c[part], kProjectionRows, kProjectionCols,
                               asc_dual_dst_mode::DUAL_DST_SPLIT_M);
                if (index_tail && part == 0) notify(acc_free, 0);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
                if (part == 1) {
                    set_intra_block(PIPE_FIX, 0, 0);
                    set_intra_block(PIPE_FIX, 1, 0);
                }
#else
                if (part == 1) asc_sync_block_arrive(PIPE_FIX, 0);
#endif
            }
        }
        notify(l1_free, slot);
    }
    if (index_tail) {
        // KV and gate have stopped using L0A/B. Only KV's L0C region is
        // needed for W32, so gate publication and AIV pooling can continue.
        constexpr uint32_t count = hidden / ik;
        static_assert(hidden % ik == 0 && count % stages == 0);
        for (uint32_t i = 0; i < count; ++i) {
            if (i + stages - 1 < count) load_index(i + stages - 1);
            const uint32_t slot = i % stages;
            wait(l1_ready, slot);
            #pragma unroll
            for (uint32_t u = 0; u < ik / step; ++u) {
                wait(l0_free, u);
                copy_l1_to_l0a(ia[u], ix[slot], 0, u * step);
                copy_l1_to_l0b(ib[u], iw[4 * slot], 0, u * step);
                notify(l0_ready, u);
                wait(l0_ready, u);
                if (i == 0 && u == 0) wait(acc_free, 0);
                const bool end_k = i + 1 == count && u + 1 == ik / step;
                mad(ic, ia[u], ib[u], im, in, step,
                    end_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    i == 0 && u == 0);
                notify(l0_free, u);
            }
            notify(l1_free, slot);
        }
        // FIX converts the FP32 accumulator once on the final GM store.
        using IndexT = std::conditional_t<IndexBF16, bfloat16_t, float>;
        const gm_ptr<IndexT> index_dst(in, oi);
        copy_l0c_to_gm(index_dst.index(ir, 0).ptr(), ic, im, in, in);
    }
    if (first) {
        wait<PIPE_MTE1, PIPE_MTE2, stages>(l1_free);
        wait<PIPE_M, PIPE_MTE1, 2>(l0_free);
    }
}

// Consume the three L1 panels already prefetched by wave zero. Each remaining
// 128-row tile hands 64 rows to each Vector and uses half of the original UB.
__aicore__ inline void project_tail_c2(const Args& a, uint32_t half_id) {
    constexpr uint32_t panels=40, stages=4, panel_k=128, mad_k=128;
    constexpr l1_ptr<bfloat16_t> l1a(256,panel_k);
    constexpr l1_ptr<bfloat16_t> l1b(128,panel_k,l1a.offset(stages));
    constexpr l0a_ptr<bfloat16_t> l0a(128,mad_k);
    constexpr l0b_ptr<bfloat16_t> l0b(128,mad_k);
    constexpr l0c_ptr<float> l0c(128,128);
    constexpr ub_ptr<float> dst(64,128,kPrefillTileOffset);
    constexpr PipeEvent<PIPE_MTE1,PIPE_MTE2> free1{0};
    constexpr PipeEvent<PIPE_MTE2,PIPE_MTE1> ready1{0};
    constexpr PipeEvent<PIPE_M,PIPE_MTE1> free0{0};
    constexpr PipeEvent<PIPE_MTE1,PIPE_M> ready0{0};
    uint32_t m,n;
    swizzled_block(asc_get_block_idx(),8,4,4,false,true,m,n);
    const gm_ptr<bfloat16_t> x(5120,a.x), kv(5120,a.wkv), gate(5120,a.wgate);
    for(uint32_t panel=0;panel<panels;++panel) {
        const uint32_t next=panel+3, slot=panel%4;
        if(!half_id || next<panels) {
            const uint32_t w=next%4, k=(next%panels)*128;
            const uint32_t row=2048+m*256+(half_id+next/panels)*128;
            wait(free1,w);
            copy_gm_to_l1(l1a[w],x.index(row,k),128,panel_k);
            copy_gm_to_l1(l1b[2*w],kv.index(n*128,k),128,panel_k);
            copy_gm_to_l1(l1b[2*w+1],gate.index(n*128,k),128,panel_k);
            notify(ready1,w);
        }
        wait(ready1,slot);
        #pragma unroll
        for(uint32_t h=0;h<2;++h) {
            wait(free0,h);
            if(!h) copy_l1_to_l0a(l0a[panel%2],l1a[slot],0,0);
            copy_l1_to_l0b(l0b[h],l1b[2*slot+h],0,0);
            notify(ready0,h);
            wait(ready0,h);
            mad(l0c[2*h],l0a[panel%2],l0b[h],128,128,mad_k,
                panel==39 ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                panel==0);
            notify(free0,h);
            if(panel==39) {
                if(!half_id && !h) {
                    wait_intra_block(PIPE_FIX,0,2);
                    wait_intra_block(PIPE_FIX,1,2);
                }
                copy_l0c_to_ub(dst[2*h+half_id],l0c[2*h],128,128,asc_dual_dst_mode::DUAL_DST_SPLIT_M);
                if(h) {
                    set_intra_block(PIPE_FIX,0,half_id);
                    set_intra_block(PIPE_FIX,1,half_id);
                }
            }
        }
        notify(free1,slot);
    }
    if(half_id) {
        wait<PIPE_MTE1,PIPE_MTE2,4>(free1);
        wait<PIPE_M,PIPE_MTE1,2>(free0);
    }
}

// Match TileLang's prefill SIMD instruction sequence, including expdif and reciprocal.
__simd_vf__ inline void vf_pool_exact() {
    auto kv = reinterpret_cast<__ubuf__ float*>(kPrefillTileOffset);
    auto gate = kv + 128 * 128;
    auto pooled = reinterpret_cast<__ubuf__ float*>(kPrefillProjectionBytes);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float one;
    asc_duplicate_scalar(one, 1.0f, mask);
    #pragma unroll 4
    for (uint16_t t = 0; t < 128; ++t) {
        const uint32_t p = (t / 2) * 256 + (t % 2) * 64;
        vector_float a, b, g, h, peak, total, result;
        asc_loadalign(a, kv + p);
        asc_loadalign(b, kv + p + 128);
        asc_loadalign(g, gate + p);
        asc_loadalign(h, gate + p + 128);
        asc_max(peak, g, h, mask);
        asc_exp_sub(g, g, peak, mask);
        asc_exp_sub(h, h, peak, mask);
        asc_add(total, g, h, mask);
        // The sum is in [1,2]. Refine the vector divider result by its FMA residual.
        vector_float inverse, negative, residual;
        asc_div(inverse, one, total, mask);
        asc_mul_scalar(negative, total, -1.0f, mask);
        asc_duplicate_scalar(residual, 1.0f, mask);
        asc_mula(residual, negative, inverse, mask);
        asc_mula(inverse, inverse, residual, mask);
        asc_duplicate_scalar(result, 0.0f, mask);
        asc_mula(result, a, g, mask);
        asc_mula(result, b, h, mask);
        asc_mul(result, result, inverse, mask);
        asc_storealign(pooled + t * 64, result, mask);
    }
}
__simd_vf__ inline void vf_pool_tail(uint32_t half_id) {
    auto kv = reinterpret_cast<__ubuf__ float*>(kPrefillTileOffset) + half_id*64*128;
    auto gate = kv + 128 * 128;
    auto pooled = reinterpret_cast<__ubuf__ float*>(kPrefillProjectionBytes);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_float one;
    asc_duplicate_scalar(one, 1.0f, mask);
    #pragma unroll 4
    for (uint16_t t = 0; t < 64; ++t) {
        const uint32_t p = (t / 2) * 256 + (t % 2) * 64;
        vector_float a, b, g, h, peak, total, result;
        asc_loadalign(a, kv + p);
        asc_loadalign(b, kv + p + 128);
        asc_loadalign(g, gate + p);
        asc_loadalign(h, gate + p + 128);
        asc_max(peak, g, h, mask);
        asc_exp_sub(g, g, peak, mask);
        asc_exp_sub(h, h, peak, mask);
        asc_add(total, g, h, mask);
        // The sum is in [1,2]. Refine the vector divider result by its FMA residual.
        vector_float inverse, negative, residual;
        asc_div(inverse, one, total, mask);
        asc_mul_scalar(negative, total, -1.0f, mask);
        asc_duplicate_scalar(residual, 1.0f, mask);
        asc_mula(residual, negative, inverse, mask);
        asc_mula(inverse, inverse, residual, mask);
        asc_duplicate_scalar(result, 0.0f, mask);
        asc_mula(result, a, g, mask);
        asc_mula(result, b, h, mask);
        asc_mul(result, result, inverse, mask);
        asc_storealign(pooled + t * 64, result, mask);
    }
}

template <bool PackedOwner, bool PooledOnly = false>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void pool_prefill_tile_vf(
    __ubuf__ const Args* a, uint32_t row, uint32_t column, uint32_t start) {
    constexpr uint32_t rows = kProjectionRows / 2, cols = kProjectionCols, quads = cols / 4;
    const auto kv = reinterpret_cast<__ubuf__ const float*>(kPrefillTileOffset);
    const auto gate = kv + rows * cols;
    const auto keys = reinterpret_cast<__ubuf__ const FourFloats*>(kv);
    const auto scores = reinterpret_cast<__ubuf__ const FourFloats*>(gate);
    const uint32_t thread = threadIdx.x;
    #pragma unroll
    for (uint32_t i = thread; i < (rows / 2) * quads; i += kEpilogueThreads) {
        const uint32_t pair = i / quads, group = i % quads, offset = 2 * pair * quads + group;
        if constexpr (PooledOnly) {
            const auto buffer = reinterpret_cast<__ubuf__ const FourFloats*>(kPrefillProjectionBytes);
            const uint32_t dst = (row / 2 + pair) * (kHeadDim / 4) + column / 4 + group;
            reinterpret_cast<__gm__ uint64_t*>(a->out)[dst] = pack_bf16_quad(buffer[i]);
            continue;
        }
        const auto exact = reinterpret_cast<__ubuf__ const FourFloats*>(kPrefillProjectionBytes);
        FourFloats x0 = exact[i];
        const uint32_t q = (row / 2 + pair) * (kHeadDim / 4) + column / 4 + group;
        if constexpr (PackedOwner) {
            const uint64_t bits = pack_bf16_quad(x0);
            if (pair % 4 == column / cols) {
                const auto local = reinterpret_cast<__ubuf__ uint64_t*>(kOwnerOffset);
                local[(pair / 4) * quads + group] = bits;
            } else {
                reinterpret_cast<__gm__ uint64_t*>(a->scratch)[q] = bits;
            }
        } else if (a->batch > 1) {
            // Store the already required BF16 rounding directly, four columns per write.
            reinterpret_cast<__gm__ uint64_t*>(a->scratch)[q] = pack_bf16_quad(x0);
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j)
                x0[j] = __bfloat162float(__float2bfloat16_rn(x0[j]));
            reinterpret_cast<__gm__ FourFloats*>(a->scratch)[q] = x0;
        }
    }

    // Preserve the original FP32 projections for every retained token.
    // Pooling uses global compact rows. Only the ring uses request-local rows.
    uint32_t b = 0, first = 0, end = a->tokens;
    if (a->batch > 1) {
        const auto seq = reinterpret_cast<__gm__ const int32_t*>(a->cu);
        while (b + 1 < a->batch && row >= uint32_t(seq[b + 1])) ++b;
        first = uint32_t(seq[b]);
        end = uint32_t(seq[b + 1]);
        start = uint32_t(request_start(a, b));
    }
    const uint32_t oldest = end - min(end - first, a->ring_size);
    const uint32_t block = uint32_t(reinterpret_cast<__gm__ const int32_t*>(a->blocks)[b]);
    if (block >= a->state_blocks || oldest >= row + rows) return;
    const uint32_t begin = oldest > row ? oldest - row : 0;
    const uint32_t kv_offset = a->state_gate_first ? kHeadDim : 0;
    const auto ring = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(block) * a->state_stride;
    for (uint32_t i = begin * cols + thread; i < rows * cols; i += kEpilogueThreads) {
        const uint32_t r = i / cols, c = i % cols;
        const auto slot = (uint64_t(start) + (row - first) + r) % a->ring_size;
        const auto dst = ring + slot * (2 * kHeadDim) + column + c;
        dst[kv_offset] = kv[i];
        dst[kHeadDim - kv_offset] = gate[i];
    }
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void finish_pooled_vf(
    __ubuf__ const Args* a, uint32_t first, uint32_t vector) {
    constexpr uint32_t vectors = 64;
    const auto projected = reinterpret_cast<__gm__ const float*>(a->scratch);
    const uint32_t warp = threadIdx.x / kWarpSize;
    for (uint32_t j = warp * vectors + vector; j < kPrefillWaveRows / 2; j += vectors * kWarpsPerVector) {
        const uint32_t row = first / 2 + j;
        if (a->batch > 1) {
            const auto pooled = reinterpret_cast<__gm__ const bfloat16_t*>(a->scratch) + row * kHeadDim;
            process_row<1, RecordBytes, RotaryDim, Neox, bfloat16_t>(a, row, pooled, nullptr, nullptr);
            continue;
        }
        const auto values = projected + row * kHeadDim;
        if (((a->gamma | a->out) & 7u) == 0 && ((a->cache | a->page_stride) & 3u) == 0)
            process_prefill_row<1, RecordBytes, RotaryDim, Neox>(a, row, values, values, values);
        else
            process_row<1, RecordBytes, RotaryDim, Neox>(a, row, values, values, values);
    }
}

// Each of the four column owners completes 16 entire output rows. One stripe
// stays private until this VF retires; the other three arrive through GM.
template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool Multi>
__simt_vf__ __aicore__ __launch_bounds__(kEpilogueThreads) inline void finish_owned_prefill_vf(
    __ubuf__ const Args* a, uint32_t first_pair, uint32_t stripe) {
    constexpr uint32_t stripes = kHeadDim / kProjectionCols;
    constexpr uint32_t owned_rows = (kProjectionRows / 2) / 2 / stripes;
    constexpr uint32_t quads = kProjectionCols / 4;
    static_assert(stripes == 4 && quads == kWarpSize);
    static_assert(owned_rows * quads * sizeof(uint64_t) == kPrefillOwnerBytes);
    const auto local = reinterpret_cast<__ubuf__ const uint64_t*>(kOwnerOffset);
    const auto remote = reinterpret_cast<__gm__ const uint64_t*>(a->scratch);
    for (uint32_t i = threadIdx.x / kWarpSize; i < owned_rows; i += kWarpsPerVector) {
        const uint32_t row = first_pair + i * stripes + stripe;
        if constexpr (Multi && (RecordBytes != 288 || RotaryDim != 64 || Neox)) {
            // Keep the scalar epilogue for other cache and RoPE layouts.
            const auto pooled = reinterpret_cast<__gm__ const bfloat16_t*>(remote) + row * kHeadDim;
            const auto owned = reinterpret_cast<__ubuf__ const bfloat16_t*>(local + i * quads);
            process_row<1, RecordBytes, RotaryDim, Neox, bfloat16_t, true>(
                a, row, pooled, nullptr, nullptr, owned, stripe);
            continue;
        }
        const auto values = reinterpret_cast<__gm__ const float*>(remote + row * (kHeadDim / 4));
        process_prefill_row<1, RecordBytes, RotaryDim, Neox, true, Multi>(
            a, row, values, nullptr, nullptr, local + i * quads, stripe);
    }
}

// Per-vector metadata for one wave; no storage aliases the live pooling tile.
constexpr uintptr_t kMeta = kOwnerOffset + kPrefillOwnerBytes;
constexpr uintptr_t kAddress = kMeta + 1024;
constexpr uintptr_t kRing = kMeta + 1280;
constexpr uintptr_t kTrig = kMeta + 2048;
static_assert(kTrig + 16 * 64 * sizeof(float) == kMeta + 6144 && kMeta + 6144 <= UBSizeBytes);

// Positive E4M3 scales have only 126 nonzero finite encodings.
constexpr uintptr_t kInvScale = kTrig + 16 * 64 * sizeof(float);
static_assert(kInvScale + 128 * sizeof(float) <= UBSizeBytes);
__simt_vf__ __aicore__ __launch_bounds__(512) inline void prepare_c2(
    __ubuf__ const Args* a, uint32_t row, uint32_t stripe, uint32_t start) {
    const uint32_t tid = threadIdx.x;
    if (tid < 128) {
        if (row < kPrefillWaveRows)
            reinterpret_cast<__ubuf__ float*>(kInvScale)[tid] =
                1.f / positive_e4m3_value(tid > 0 && tid < 127 ? tid : 1);
        reinterpret_cast<__ubuf__ uint64_t*>(kMeta)[tid] =
            reinterpret_cast<__gm__ const uint64_t*>(a->gamma)[tid];
        const auto seq = reinterpret_cast<__gm__ const int32_t*>(a->cu);
        uint32_t b = 0, begin = 0, end = a->tokens;
        if (a->batch > 1) {
            while (b + 1 < a->batch && row >= uint32_t(seq[b + 1])) ++b;
            begin = seq[b];
            end = seq[b + 1];
            start = request_start(a,b);
        }
        const uint32_t block = reinterpret_cast<__gm__ const int32_t*>(a->blocks)[b];
        const uint32_t oldest = end - min(end - begin, a->ring_size);
        if (tid == 0) {
            reinterpret_cast<__ubuf__ uintptr_t*>(kRing)[0] = a->state + block * a->state_stride * sizeof(float);
            reinterpret_cast<__ubuf__ uint32_t*>(kRing + 8)[0] =
                block >= a->state_blocks || oldest >= row + 128 ? 128 : (oldest > row ? oldest - row : 0);
        }
        reinterpret_cast<__ubuf__ uint32_t*>(kRing + 64)[tid] =
            (uint64_t(start) + row - begin + tid) % a->ring_size;
    }
    const uint32_t group = tid / 32, lane = tid % 32, out = row / 2 + 4 * group + stripe;
    const int32_t slot = reinterpret_cast<__gm__ const int32_t*>(a->slots)[out];
    const int64_t pos = a->pos64 ? reinterpret_cast<__gm__ const int64_t*>(a->positions)[out]
                                : reinterpret_cast<__gm__ const int32_t*>(a->positions)[out];
    const bool valid = slot >= 0 && uint64_t(slot) < uint64_t(a->pages)*a->page_size &&
                       pos >= 0 && uint64_t(pos) < a->trig_rows;
    if (!lane) reinterpret_cast<__ubuf__ uintptr_t*>(kAddress)[group] = valid ?
        a->cache + uint64_t(slot / a->page_size)*a->page_stride + uint64_t(slot % a->page_size)*288 : 0;
    if (valid) {
        const auto src = reinterpret_cast<__gm__ const float*>(a->trig) + pos*64;
        auto dst = reinterpret_cast<__ubuf__ float*>(kTrig) + group*64;
        dst[lane] = src[lane];
        dst[lane+32] = src[lane+32];
    }
}

// A row retains its local stripe. Store the three peer stripes consecutively.
__simt_vf__ __aicore__ __launch_bounds__(512) inline void publish_c2(
    __ubuf__ const Args* a, uint32_t row, uint32_t stripe) {
    const uint32_t tid = threadIdx.x, lane = tid % 32, group = tid / 32;
    const auto exact = reinterpret_cast<__ubuf__ const FourFloats*>(kPrefillProjectionBytes);
    auto remote = reinterpret_cast<__gm__ uint64_t*>(a->scratch);
    #pragma unroll
    for (uint32_t dest = 0; dest < 4; ++dest) {
        const uint32_t pair = group*4 + dest;
        const auto bits = pack_bf16_quad(exact[pair*32+lane]);
        if (dest == stripe)
            reinterpret_cast<__ubuf__ uint64_t*>(kOwnerOffset)[tid] = bits;
        else
            remote[(row/2 + pair)*96 + (stripe - uint32_t(stripe > dest))*32 + lane] = bits;
    }
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void store_ring_c2(
    __ubuf__ const Args* a, uint32_t stripe) {
    const uint32_t begin = reinterpret_cast<__ubuf__ const uint32_t*>(kRing+8)[0];
    const auto ring = reinterpret_cast<__gm__ float*>(reinterpret_cast<__ubuf__ const uintptr_t*>(kRing)[0]);
    const auto kv = reinterpret_cast<__ubuf__ const FourFloats*>(kPrefillTileOffset);
    const uint32_t off = a->state_gate_first ? kHeadDim : 0;
    for (uint32_t i = begin*32 + threadIdx.x; i < 128*32; i += 256) {
        const uint32_t slot = reinterpret_cast<__ubuf__ const uint32_t*>(kRing+64)[i/32];
        auto dst = ring + uint64_t(slot)*1024 + stripe*128 + (i%32)*4;
        reinterpret_cast<__gm__ FourFloats*>(dst+off)[0] = kv[i];
        reinterpret_cast<__gm__ FourFloats*>(dst+512-off)[0] = kv[4096+i];
    }
}
// The 256-thread tail uses only half of the 32 KiB pooled tile.
constexpr uintptr_t kTailArgs = kPrefillProjectionBytes + 16 * 1024;
static_assert(kTailArgs + sizeof(Args) <= kOwnerOffset);

template <bool SaveArgs>
__simt_vf__ __aicore__ __launch_bounds__(256) inline void store_tail_c2(
    __ubuf__ const Args* a, uint32_t stripe, uint32_t half_id) {
    if constexpr (SaveArgs) {
        if (!threadIdx.x) {
            auto* tail = reinterpret_cast<__ubuf__ Args*>(kTailArgs);
            tail->scratch = a->scratch;
            tail->out = a->out;
            tail->eps = a->eps;
        }
    }
    const uint32_t begin = reinterpret_cast<__ubuf__ const uint32_t*>(kRing+8)[0];
    const auto ring = reinterpret_cast<__gm__ float*>(reinterpret_cast<__ubuf__ const uintptr_t*>(kRing)[0]);
    const auto kv = reinterpret_cast<__ubuf__ const FourFloats*>(kPrefillTileOffset) + half_id*64*32;
    const uint32_t off = a->state_gate_first ? kHeadDim : 0;
    for (uint32_t i = begin*32 + threadIdx.x; i < 64*32; i += 256) {
        const uint32_t slot = reinterpret_cast<__ubuf__ const uint32_t*>(kRing+64)[i/32];
        auto dst = ring + uint64_t(slot)*1024 + stripe*128 + (i%32)*4;
        reinterpret_cast<__gm__ FourFloats*>(dst+off)[0] = kv[i];
        reinterpret_cast<__gm__ FourFloats*>(dst+512-off)[0] = kv[4096+i];
    }
}

// Even-length requests can share a 128-row Vector tile without sharing
// a pooling pair. Resolve the ring destination separately for each row.
__simt_vf__ __aicore__ __launch_bounds__(512) inline void store_split_ring_c2(
    __ubuf__ const Args* a, uint32_t row, uint32_t stripe) {
    const auto seq = reinterpret_cast<__gm__ const int32_t*>(a->cu);
    const auto blocks = reinterpret_cast<__gm__ const int32_t*>(a->blocks);
    const auto kv = reinterpret_cast<__ubuf__ const FourFloats*>(kPrefillTileOffset);
    const uint32_t off = a->state_gate_first ? kHeadDim : 0;
    uint32_t b = 0;
    for (uint32_t r = threadIdx.x / 32; r < 128; r += 16) {
        const uint32_t t = row + r, lane = threadIdx.x % 32;
        while (b + 1 < a->batch && t >= uint32_t(seq[b+1])) ++b;
        const uint32_t first = seq[b], end = seq[b+1];
        if (end - t > a->ring_size) continue;
        const uint64_t slot = (uint64_t(request_start(a,b)) + t - first) % a->ring_size;
        auto dst = reinterpret_cast<__gm__ float*>(a->state) + uint64_t(blocks[b])*a->state_stride
                 + slot*1024 + stripe*128 + lane*4;
        reinterpret_cast<__gm__ FourFloats*>(dst+off)[0] = kv[r*32 + lane];
        reinterpret_cast<__gm__ FourFloats*>(dst+512-off)[0] = kv[4096 + r*32 + lane];
    }
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void finish_c2(
    __ubuf__ const Args* a, uint32_t first_pair, uint32_t stripe) {
    const uint32_t tid = threadIdx.x, lane = tid%32, group = tid/32;
    const uint32_t row = first_pair + 4*group + stripe;
    const auto remote = reinterpret_cast<__gm__ const uint64_t*>(a->scratch) + row*96 + lane;
    const uint64_t local = reinterpret_cast<__ubuf__ const uint64_t*>(kOwnerOffset)[tid];
    const uint64_t r0=remote[0], r1=remote[32], r2=remote[64];
    FourFloats values[4];
    values[0]=unpack_bf16_quad(stripe==0 ? local : r0);
    values[1]=unpack_bf16_quad(stripe==1 ? local : (stripe==0 ? r0 : r1));
    values[2]=unpack_bf16_quad(stripe==2 ? local : (stripe==3 ? r2 : r1));
    values[3]=unpack_bf16_quad(stripe==3 ? local : r2);
    const auto addr = reinterpret_cast<__ubuf__ const uintptr_t*>(kAddress)[group];

    // One lane owns four adjacent columns of each 128-wide stripe.
    // Match TileLang's four FP32 chains and the pairwise reduction tree.
    float p[4], q[4];
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        p[k] = fmaf(values[2][k], values[2][k], values[0][k] * values[0][k]);
        q[k] = fmaf(values[3][k], values[3][k], values[1][k] * values[1][k]);
    }
    float sum = (((p[0] + p[1]) + q[0]) + q[1]) + (((p[2] + p[3]) + q[2]) + q[3]);
    #pragma unroll
    for (uint32_t d = 1; d < kWarpSize; d *= 2)
        sum += asc_shfl_xor(sum, d);
    const float mean = fmaf(sum, 1.f / kHeadDim, a->eps);
    float rstd = 1.f / sqrtf(mean);
    const float z = mean * rstd;
    const float err = fmaf(-z, rstd, 1.f) - fmaf(mean, rstd, -z) * rstd;
    rstd = fmaf(0.5f * rstd, err, rstd);
    const auto gamma = reinterpret_cast<__ubuf__ const uint64_t*>(kMeta);
    const auto out = reinterpret_cast<__gm__ uint64_t*>(a->out) + uint64_t(row) * (kHeadDim / 4);
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t q = i * 32 + lane;
        const FourFloats w = unpack_bf16_quad(gamma[q]);
        const uint64_t bits = pack_bf16_quad((values[i] * rstd) * w);
        out[q] = bits;
        values[i] = unpack_bf16_quad(bits);
    }
    if (!addr) return;
    auto record = reinterpret_cast<__gm__ uint8_t*>(addr);
    auto trig = reinterpret_cast<__ubuf__ const float*>(kTrig) + group*64;
    uint32_t sc=0;
    #pragma unroll
    for (uint32_t i=0; i<4; ++i) {
        const uint32_t c=i*128 + lane*4;
        FourFloats v=values[i];
        if (c >= 448) {
            #pragma unroll
            for (uint32_t j=0; j<2; ++j) {
                const uint32_t u=(c-448)/2+j;
                float co=trig[u], si=trig[u+32], l=v[2*j], r=v[2*j+1];
                v[2*j]=fmaf(l,co,-r*si);
                v[2*j+1]=fmaf(l,si,r*co);
            }
            v=unpack_bf16_quad(pack_bf16_quad(v));
        }
        float am = fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])), fmaxf(fabsf(v[2]),fabsf(v[3])));
        am = fmaxf(am,asc_shfl_xor(am,2));
        am = fmaxf(am,asc_shfl_xor(am,1));
        const float scale=fminf(fmaxf(am,6.f/512.f)*(1.f/6.f),448.f);
        const uint32_t code=__asc_cvt_float_to_fp8(scale,__ASC_SATFINITE,__ASC_E4M3);
        const float inv=reinterpret_cast<__ubuf__ const float*>(kInvScale)[code];
        const uint32_t lo=fp4_pair(v[0]*inv,v[1]*inv);
        const uint32_t hi=fp4_pair(v[2]*inv,v[3]*inv);
        reinterpret_cast<__gm__ uint16_t*>(record)[c/4]=static_cast<uint16_t>(lo|(hi<<8));
        sc |= code << (i*8);
    }
    const auto selected=asc_shfl(sc,4*(lane%8));
    record[256+lane]=uint8_t(selected >> (8*(lane/8)));
}

template <uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool IndexBF16, bool SplitRows = false>
__aicore__ inline void run_pooled_prefill(const Args& a, uint32_t start, uintptr_t wi, uintptr_t oi, bool* released = nullptr) {
    if DG_IS_AIV { copy_prefill_args_to_ub(a); }
    for (uint32_t first = 0, wave = 0; first < a.tokens; first += kPrefillWaveRows, ++wave) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        if constexpr (!SplitRows && RecordBytes==288 && RotaryDim==64 && !Neox) {
            if(first && !wi && a.gamma && ((a.gamma|a.out|a.scratch)&7u)==0 &&
                ((a.cache|a.page_stride)&3u)==0 && (a.state&15u)==0 && (a.state_stride%4)==0) {
                for(uint32_t h=0;h<2;++h) {
                    if DG_IS_AIC {
                        project_tail_c2(a,h);
                    } else {
                        uint32_t m,n;
                        swizzled_block(asc_get_block_idx(),8,4,4,false,true,m,n);
                        const uint32_t sub=asc_get_sub_block_id();
                        const uint32_t row=2048+m*256+h*128+sub*64;
                        const auto args=reinterpret_cast<__ubuf__ const Args*>(0);
                        asc_vf_call<prepare_c2>(cce::dim3(256),args,row,n,start);
                        asc_sync_pipe(PIPE_ALL);
                        wait_intra_block(PIPE_V,sub,h);
                        vf_pool_tail(h);
                        asc_sync_pipe(PIPE_ALL);
                        asc_vf_call<publish_c2>(cce::dim3(256),args,row,n);
                        asc_sync_inter_arrive(PIPE_V,5+h);
                        if (released && h == 1) {
                            asc_vf_call<store_tail_c2<true>>(cce::dim3(256),args,n,h);
                            // Finish reads only the upper UB. FIX may now publish Q pairs.
                            set_intra_block(PIPE_V, sub, 9);
                            *released = true;
                        } else {
                            asc_vf_call<store_tail_c2<false>>(cce::dim3(256),args,n,h);
                        }
                        asc_sync_inter_wait(PIPE_V,5+h);
                        const auto* finish_args = released && h == 1
                            ? reinterpret_cast<__ubuf__ const Args*>(kTailArgs) : args;
                        asc_vf_call<finish_c2>(cce::dim3(256),finish_args,row/2,n);
                        asc_sync_pipe(PIPE_ALL);
                    }
                }
                continue;
            }
        }
#endif
        if DG_IS_AIC {
            if (!wi) project_prefill_tiles<false, true>(a, first, 0, 0);
            else project_prefill_tiles<IndexBF16, false>(a, first, wi, oi);
        } else {
            const uint32_t sub = asc_get_sub_block_id();
            uint32_t tile_m, tile_n;
            swizzled_block(asc_get_block_idx(), 8, 4, 4, false, true, tile_m, tile_n);
            const auto args = reinterpret_cast<__ubuf__ const Args*>(0);
            const uint32_t row = first + tile_m * kProjectionRows + sub * (kProjectionRows / 2);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            const bool packed = ((a.gamma | a.out | a.scratch) & 7u) == 0 &&
                                ((a.cache | a.page_stride) & 3u) == 0;
#else
            constexpr bool packed = false;
#endif
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            if constexpr (RecordBytes == 288 && RotaryDim == 64 && !Neox) {
                if (packed && a.gamma && (a.state & 15u) == 0 && (a.state_stride % 4) == 0) {
                    asc_vf_call<prepare_c2>(cce::dim3(512), args, row, tile_n, start);
                    asc_sync_pipe(PIPE_ALL);
                    wait_intra_block(PIPE_V, sub, 0);
                    vf_pool_exact();
                    asc_sync_pipe(PIPE_ALL);
                    asc_vf_call<publish_c2>(cce::dim3(512), args, row, tile_n);
                    // Publish data before updating the disjoint ring. Only the
                    // final RMSNorm needs all peers to have arrived.
                    asc_sync_inter_arrive(PIPE_V, 4 + wave);
                    if constexpr (SplitRows)
                        asc_vf_call<store_split_ring_c2>(cce::dim3(512), args, row, tile_n);
                    else
                        asc_vf_call<store_ring_c2>(cce::dim3(256), args, tile_n);
                    if (!wave) set_intra_block(PIPE_V, sub, 2);
                    asc_sync_inter_wait(PIPE_V, 4 + wave);
                    asc_vf_call<finish_c2>(cce::dim3(512), args, row/2, tile_n);
                    continue;
                }
            }
            wait_intra_block(PIPE_V, sub, 0);
#else
            asc_sync_block_wait(PIPE_V, 0);
#endif
            vf_pool_exact();
            asc_sync_pipe(PIPE_ALL);
            if (!a.gamma) {
                asc_vf_call<pool_prefill_tile_vf<false, true>>(
                    cce::dim3(kEpilogueThreads), args, row, tile_n * kProjectionCols, start);
            } else if (packed)
                asc_vf_call<pool_prefill_tile_vf<true>>(
                    cce::dim3(kEpilogueThreads), args, row, tile_n * kProjectionCols, start);
            else
                asc_vf_call<pool_prefill_tile_vf<false>>(
                    cce::dim3(kEpilogueThreads), args, row, tile_n * kProjectionCols, start);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            if (wave == 0) set_intra_block(PIPE_V, sub, 2);
#else
            if (wave == 0) asc_sync_block_arrive(PIPE_V, 2);
#endif
            if (!a.gamma) continue;
            // RMSNorm reads all four 128-channel fragments for each output row.
            // Keep the publication counters independent of the two-wave tile handshake.
            // Keep the cross-AIV publications disjoint from paired ready 0 / release 2.
            const uint32_t published = 4 + wave;
            asc_sync_inter_arrive(PIPE_V, published);
            asc_sync_inter_wait(PIPE_V, published);
            if (packed && a.batch == 1)
                asc_vf_call<finish_owned_prefill_vf<RecordBytes, RotaryDim, Neox, false>>(
                    cce::dim3(kEpilogueThreads), args, row / 2, tile_n);
            else if (packed)
                asc_vf_call<finish_owned_prefill_vf<RecordBytes, RotaryDim, Neox, true>>(
                    cce::dim3(kEpilogueThreads), args, row / 2, tile_n);
            else
                asc_vf_call<finish_pooled_vf<RecordBytes, RotaryDim, Neox>>(
                    cce::dim3(kEpilogueThreads), args, first, asc_get_block_idx() * 2 + sub);
        }
    }
    if DG_IS_AIV { asc_sync_pipe(PIPE_ALL); }
}

} // namespace deep_gemm::mega_compressor
