#pragma once

#include <deep_gemm/index_prolog_k.hpp>
#include <deep_gemm/indexer_prologue_qw.hpp>
#include <deep_gemm/omok/io.hpp>
#include <deep_gemm/omok/paged_mqa.hpp>

namespace deep_gemm::omok::indexer {

using Record = __gm__ const uint64_t*;
enum Field : uint32_t {
    Wq, WqSF, WqPitch, Ww, Trig, TrigRows, Wk, Gamma, EpsHi, EpsLo,
    Cache, Pages, PageSize, PageStride, Ratio, WorkspaceOffset, Words
};
static_assert(Words == 16);

template <typename T>
__aicore__ inline __gm__ T* ptr(Record r, Field f) {
    return __builtin_bit_cast(__gm__ T*, r[f]);
}

// Only the source of a topk group enters this body. Index-K sources read
// pre-RoPE KV from the group's KV source. Other QW layers reuse its ICA pages.
// The caller keeps the physical [T,512] result live for all topk consumers.
template <class Barrier>
__aicore__ inline void run(Record r, __gm__ bfloat16_t* x, __gm__ float8_e4m3_t* qa,
                           __gm__ int16_t* qa_sf, __gm__ bfloat16_t* kv, const Io& io,
                           __gm__ int32_t* indices, __gm__ uint8_t* scratch,
                           uint32_t rows, const Barrier& barrier) {
    auto trig = ptr<float>(r, Trig);
    if (r[Wk] != 0) {
        auto pos = r[Ratio] == 1 ? io.positions_c1 : io.positions_c2;
        auto slots = r[Ratio] == 1 ? io.slot_mapping_store_ca1 : io.slot_mapping_store_ca2;
        index_k::run<512, false, false, 64, false, 0>(
            kv, ptr<bfloat16_t>(r, Wk), ptr<bfloat16_t>(r, Gamma), pos, trig, slots,
            ptr<uint8_t>(r, Cache), reinterpret_cast<__gm__ bfloat16_t*>(scratch),
            rows, r[PageSize], r[Pages], r[PageStride], 512, 512, 64,
            __builtin_bit_cast(float, static_cast<uint32_t>(r[EpsHi])),
            __builtin_bit_cast(float, static_cast<uint32_t>(r[EpsLo])), block_idx, get_block_num());
        barrier();
    }

    auto sf = scratch + rows * 2048;
    auto weights = reinterpret_cast<__gm__ bfloat16_t*>(sf + rows * 128);
    ipqw::run<64, false, ipqw::StoreBFloatWeights, 16, true>(
        x, qa, ptr<float8_e4m3_t>(r, Wq), ptr<bfloat16_t>(r, Ww), qa_sf, ptr<int16_t>(r, WqSF),
        nullptr, nullptr, scratch, sf, weights, rows, 1.0f,
        {trig, io.positions, static_cast<uint32_t>(r[TrigRows]), rows, static_cast<uint32_t>(r[WqPitch])});
    barrier();
    paged_mqa::Query q{scratch, reinterpret_cast<__gm__ int16_t*>(sf)};
    paged_mqa::run(r + Words, q, weights, io, indices, scratch + r[WorkspaceOffset], rows, barrier);
    barrier();
}

} // namespace deep_gemm::omok::indexer
