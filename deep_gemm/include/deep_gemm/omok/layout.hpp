#pragma once
#include <deep_gemm/omok/round.hpp>
#include <deep_gemm/ascend.hpp>

namespace deep_gemm::omok {

enum PlanSlot {
    Embed, Head, TargetNorm, DraftNorm, Project, ProjectSF,
    ProjectNorm, MainKV, MainKVSF, Markov1, Markov2, Confidence,
    PoolIds, PoolLogp, PoolConf, Valid, Force, DraftValid,
    DraftForce, Noise, Vocab, PoolSlots, Ring, Window,
    Epsilon, InverseTemp0, InverseTemp1, InverseTemp2, InverseTemp3, InverseTemp4,
    Residual, X, Y, HCWork, FFNWork, EngramWork,
    CompressorWork, IndexWork, Quant, SF, PackedSF, Down,
    QA, Q, Context, ContextSF, ContextTemp, LSE,
    Mid, MidSF, WindowSlots, DraftSlots, DraftIds, DraftPos,
    DraftIndices, Features, Shared, MainKeys, Logits, Corrections,
    MarkovEmb, Best, Logp, Stopped, Partial, Values,
    PlanWords
};
enum LayerSlot {
    HC1, HC2, FFN, Engram, Compressor, Indexer,
    WQA, WQAScale, QNorm, WQB, WQBScale, KVNorm,
    Trig, Sink, WV, WVScale, WO, WOScale,
    Cache, Pages, PageSize, PageStride, CA, CAPages,
    CAPageSize, CAPageStride, CABytes, Indices, PreRope, SourceKV,
    FeatureIndex, SaveShared, UseShared, SeparateKV, WKVS, WKVSScale,
    QBNorm,
    LayerWords
};

using Record = __gm__ const uint64_t*;
using BF = __gm__ bfloat16_t*;
using FP = __gm__ float*;
using FP8 = __gm__ float8_e4m3_t*;
using I32 = __gm__ int32_t*;
using U8 = __gm__ uint8_t*;
using Scale = __gm__ int16_t*;
constexpr uint32_t hidden = 5120, heads = 64, dim = 512, rank_q = 1280, markov_rank = 256;
constexpr uint32_t wave = 256, workers = 64 * wave;

template<class T>
__aicore__ inline __gm__ T* address(Record r, int field) {
    return __builtin_bit_cast(__gm__ T*, r[field]);
}
__aicore__ inline float real(Record r, int field) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(r[field]));
}
__aicore__ inline uint32_t vector_id() {
    return asc_get_block_idx() * 2 + asc_get_sub_block_id();
}

} // namespace deep_gemm::omok
