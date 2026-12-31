#pragma once

#include <deep_gemm/mega_compressor_prefill.hpp>
#include <deep_gemm/mega_compressor_waves.hpp>

namespace deep_gemm::mega_compressor {

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool IndexBF16>
// True when the fast path also handled the optional W32 projection.
__aicore__ __forceinline__ bool run_prefill_kv(const LaunchArgs& args, bool* released = nullptr) {
    const auto& a = args.kv;
    if constexpr (Hidden == 5120 && Ratio == 2 && Cores == 32) {
        const bool prime = !args.w_index && a.state && a.wgate && a.cu_out &&
            a.tokens == 4096 && a.out_rows == 2048 && a.batch >= 1 && a.batch <= 16;
        if DG_IS_AIC { if (prime) prime_kv(a); }
        // All Cubes and Vectors must select the same barrier sequence. A 128-token
        // tile may only belong to one request, with no history pair or padding.
        if (a.batch >= 2 && a.batch <= 16 && a.cu && a.cu_out && a.state && a.wgate &&
            a.tokens == 4096 && a.out_rows == 2048) {
            const auto seq = reinterpret_cast<__gm__ const int32_t*>(a.cu);
            const auto out = reinterpret_cast<__gm__ const int32_t*>(a.cu_out);
            const auto starts = reinterpret_cast<__gm__ const int32_t*>(a.starts);
            const auto blocks = reinterpret_cast<__gm__ const int32_t*>(a.blocks);
            const auto used = reinterpret_cast<__gm__ const int32_t*>(a.used);
            uint32_t boundaries = 0;
            bool ok = (seq[0] == 0) & (out[0] == 0);
            uint32_t prev = 0;
            const bool packed_k = a.start_pos_is_cu_k;
            int32_t last_k = starts[0];
            #pragma unroll 8
            for (uint32_t b = 0; b < a.batch; ++b) {
                const uint32_t end = uint32_t(seq[b + 1]);
                const int32_t next_k = starts[b + uint32_t(packed_k)];
                const int32_t start = packed_k ? (next_k - last_k) - int32_t(end - prev) : next_k;
                last_k = next_k;
                boundaries |= end;
                const bool valid = (end > prev) & (end <= a.tokens) & (end % 2 == 0)
                    & (uint32_t(out[b + 1]) == end / 2) & (start >= 0) & (start % 2 == 0)
                    & (uint32_t(blocks[b]) < a.state_blocks);
                ok &= valid && (!used || uint32_t(used[b]) == end - prev);
                prev = end;
            }
            const bool aligned = boundaries % (kProjectionRows / 2) == 0;
            if (ok && prev == a.tokens && aligned) {
                run_pooled_prefill<RecordBytes, RotaryDim, Neox, IndexBF16>(a, 0, args.w_index, args.index_out, released);
                return true;
            }
        #if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
            if constexpr (RecordBytes == 288 && RotaryDim == 64 && !Neox) {
                if (ok && prev == a.tokens && !aligned && !args.w_index && a.gamma &&
                    ((a.gamma | a.out | a.scratch) & 7u) == 0 && ((a.cache | a.page_stride) & 3u) == 0 &&
                    (a.state & 15u) == 0 && (a.state_stride % 4) == 0) {
                    run_pooled_prefill<RecordBytes, RotaryDim, Neox, IndexBF16, true>(a, 0, 0, 0);
                    return true;
                }
            }
#endif
        }
        if (a.batch == 1 && a.cu_out && a.state && a.wgate && a.tokens == 4096 && a.out_rows == 2048) {
            const auto seq = reinterpret_cast<__gm__ const int32_t*>(a.cu);
            const auto out = reinterpret_cast<__gm__ const int32_t*>(a.cu_out);
            const auto starts = reinterpret_cast<__gm__ const int32_t*>(a.starts);
            const int32_t start = a.start_pos_is_cu_k
                ? (starts[1] - starts[0]) - (seq[1] - seq[0]) : starts[0];
            const uint32_t block = uint32_t(reinterpret_cast<__gm__ const int32_t*>(a.blocks)[0]);
            if (start >= 0 && start % 2 == 0 && block < a.state_blocks && out[0] == 0 && out[1] == 2048 &&
                (!seq || (seq[0] == 0 && seq[1] == 4096)) &&
                (!a.used || reinterpret_cast<__gm__ const int32_t*>(a.used)[0] == 4096)) {
                run_pooled_prefill<RecordBytes, RotaryDim, Neox, IndexBF16>(a, uint32_t(start), args.w_index, args.index_out, released);
                return true;
            }
        }
        // Drain speculative reads before another layout takes ownership of L1.
        if DG_IS_AIC {
            if (prime) {
                constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ready{0};
                wait<PIPE_MTE2, PIPE_MTE1, 3>(ready);
                asc_sync_pipe(PIPE_ALL);
            }
        }
    }
    run_generic_kv<Hidden, Cores, Ratio, RecordBytes, RotaryDim, Neox>(a);
    return false;
}

template <uint32_t Hidden, uint32_t Cores, uint32_t Ratio, uint32_t RecordBytes, uint32_t RotaryDim, bool Neox, bool IndexBF16 = false>
__global__ __mix__(1, 2) void mega_compressor_impl_prefill_c2(LaunchArgs) {
    static_assert(Ratio == 2);
    asc_init();
    const auto& launch_args = get_replicated_args<LaunchArgs>();
    const auto& a = launch_args.kv;
    if (run_prefill_kv<Hidden, Cores, Ratio, RecordBytes, RotaryDim, Neox, IndexBF16>(launch_args)) return;
    // All KV paths publish before returning. Reuse Cube storage while AIV finishes.
    if constexpr (Hidden == 5120 && Ratio == 2) {
        if DG_IS_AIC {
            if (launch_args.w_index) {
                asc_sync_pipe(PIPE_ALL);
                project<Hidden, Cores, 128, 32, 128, 512, true, IndexBF16>(a, 0, a.tokens, launch_args.w_index, launch_args.index_out);
            }
        }
    }
}

} // namespace deep_gemm::mega_compressor
