#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_full_index_dense_c2.hpp>

namespace deep_gemm::index_prolog {

// Consecutive requests may share a physical prefix. Reuse a UB copy only
// after checking the page ID. Each request still gets its own linear suffix.
template <uint32_t Stages>
__aicore__ inline void gather_shared(const DenseC2Args& dense) {
    const auto& a = dense.base;
    const auto* qcu = reinterpret_cast<__gm__ const uint32_t*>(a.kv.cu);
    const auto* ccu = reinterpret_cast<__gm__ const uint32_t*>(a.kv.cu_out);
    const auto* starts = reinterpret_cast<__gm__ const uint32_t*>(a.requests);
    const auto* table = reinterpret_cast<__gm__ const uint32_t*>(a.table);
    auto* data = reinterpret_cast<__gm__ uint8_t*>(dense.dense_k);
    auto* scale = reinterpret_cast<__gm__ uint8_t*>(dense.dense_sf);
    auto* cache = reinterpret_cast<__gm__ uint8_t*>(a.cache);
    constexpr uint32_t bytes = 64 * 68;
    constexpr uint32_t scratch = 192 * 1024;
    static_assert(Stages <= 3 && scratch + Stages * bytes <= 208 * 1024);
    const uint32_t rank = 2 * block_idx + asc_get_sub_block_id();
    uint32_t stage = 0, issued = 0;
    for (uint32_t j = rank; j * 64 < a.max_len; j += 64) {
        uint32_t prev = 0xffffffffu;
        for (uint32_t b = 0; b < a.kv.batch; ++b) {
            const uint32_t first = qcu[b], c = ccu[b];
            if (first >= 4096 || c >= 2048 || ccu[b+1] <= c)
                continue;
            const uint32_t rope_start = a.kv.pos64
                ? uint32_t(reinterpret_cast<__gm__ int64_t*>(a.kv.positions)[c])
                : uint32_t(reinterpret_cast<__gm__ int32_t*>(a.kv.positions)[c]);
            const uint32_t prefix = rope_start >> kDensePositionShift;
            if (prefix <= j * 64 || prefix > a.max_len)
                continue;
            const uint64_t out = uint64_t(starts[first]) + j * 64;
            const uint32_t id = table[uint64_t(first) * a.table_stride + j];
            const uint32_t valid = min(64u, prefix - j * 64);
            if (id >= a.pages || out + valid > dense.capacity)
                continue;
            if (id != prev) {
                if (prev != 0xffffffffu) {
                    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(4 + stage));
                    stage = (stage + 1) % Stages;
                }
                const auto ev = event_t(4 + stage);
                if (issued >= Stages)
                    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
                auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(scratch + stage * bytes);
                asc_copy_gm2ub_align(dst, cache + uint64_t(id) * a.page_stride, bytes);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
                ++issued;
                prev = id;
            }
            auto* buffer = reinterpret_cast<__ubuf__ uint8_t*>(scratch + stage * bytes);
            asc_copy_ub2gm_align(data + 64 * out, buffer, 1, valid * 64,
                                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
            asc_copy_ub2gm_align(scale + 4 * out, buffer + 4096, 1, valid * 4,
                                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
        }
        if (prev != 0xffffffffu) {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(4 + stage));
            stage = (stage + 1) % Stages;
        }
    }
    for (uint32_t i = 0; i < min(issued, Stages); ++i)
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(4 + i));
}

} // namespace deep_gemm::index_prolog
