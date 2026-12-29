#pragma once

#include <deep_gemm/omok/io.hpp>
#include <deep_gemm/mega_compressor_common.hpp>
#include <deep_gemm/simd/mega_compressor_short.hpp>
#include <deep_gemm/mega_compressor_project_b16.hpp>
#include <deep_gemm/simd/mega_compressor_decode_b16.hpp>

namespace deep_gemm::omok::compressor {

using Record = __gm__ const uint64_t*;
enum Field : uint32_t {
    Wkv, Wgate, Gamma, Trig, Cache, State, Pages, PageSize, PageStride, Blocks,
    Ring, StateStride, TrigRows, Eps, Ratio, Width, Words
};
static_assert(Words == 16);

// The general epilogue consumes per-request int32 starts and lengths. The
// optimized B16 C2 epilogue consumes per-token positions and byte masks directly.
__simt_vf__ __aicore__ __launch_bounds__(64) inline void request_metadata(
        __gm__ int32_t* starts, __gm__ int32_t* used, __gm__ int32_t* positions,
        __gm__ uint8_t* valid, uint32_t batch) {
    const uint32_t b = threadIdx.x;
    if (b < batch) {
        starts[b] = valid[6 * b] ? positions[6 * b] : 0;
        used[b] = valid[6 * b] ? 6 : 0;
    }
}

template <uint32_t Bytes, uint32_t R, class Barrier>
__aicore__ inline void decode(mega_compressor::Args& a, const Io& io, const Barrier& barrier) {
    using namespace deep_gemm::mega_compressor;
    if constexpr (R == 2) {
        if (a.tokens == 96) {
            a.blocks_per_token = 2;
            a.starts = reinterpret_cast<uintptr_t>(io.positions);
            a.used = reinterpret_cast<uintptr_t>(io.valid_token_mask);
            if DG_IS_AIC {
                project_b16(a);
                publish_projection();
            } else {
                run_decode_b16_groups<Bytes, 64, false>(a, asc_get_sub_block_id());
            }
            barrier();
            return;
        }
    }
    auto starts = reinterpret_cast<__gm__ int32_t*>(a.scratch + uint64_t(a.tokens) * 4096);
    auto used = starts + a.batch;
    if DG_IS_AIV {
        if (asc_get_block_idx() == 0 && asc_get_sub_block_id() == 0)
            asc_vf_call<request_metadata>(cce::dim3(64), starts, used, io.positions, io.valid_token_mask, a.batch);
    }
    a.starts = reinterpret_cast<uintptr_t>(starts);
    a.used = reinterpret_cast<uintptr_t>(used);
    a.blocks_per_token = 1;
    barrier();
    if DG_IS_AIC {
        project_generic<5120, 32>(a);
        publish_projection();
    } else {
        consume_projection<32, R, Bytes, 64, false>(a);
    }
    barrier();
}

// x is the normalized shared YOCO input for shared_hidden_kv_proj, otherwise
// the normalized current input. The first rows*1024 bytes remain live until
// the last index-K consumer has finished reading the pre-RoPE result.
template <class Barrier>
__aicore__ inline __gm__ bfloat16_t* run(Record r, __gm__ bfloat16_t* x, const Io& io,
                                         __gm__ uint8_t* scratch, uint32_t rows, const Barrier& barrier) {
    mega_compressor::Args a{};
    a.x = reinterpret_cast<uintptr_t>(x);
    a.wkv = r[Wkv];
    a.wgate = r[Wgate];
    a.out = reinterpret_cast<uintptr_t>(scratch);
    a.scratch = a.out + uint64_t(rows) * 1024;
    a.gamma = r[Gamma];
    a.trig = r[Trig];
    a.cache = r[Cache];
    a.state = r[State];
    a.blocks = reinterpret_cast<uintptr_t>(io.state_block_idx);
    a.tokens = rows;
    a.batch = rows / 6;
    a.out_rows = rows;
    a.state_blocks = r[Blocks];
    a.ring_size = r[Ring];
    a.state_stride = r[StateStride];
    a.state_gate_first = 1;
    a.pages = r[Pages];
    a.page_size = r[PageSize];
    a.page_stride = r[PageStride];
    a.trig_rows = r[TrigRows];
    a.eps = __builtin_bit_cast(float, static_cast<uint32_t>(r[Eps]));
    if (r[Ratio] == 2) {
        a.positions = reinterpret_cast<uintptr_t>(io.positions_c2);
        a.slots = reinterpret_cast<uintptr_t>(io.slot_mapping_store_ca2);
        if (r[Width] == 288) decode<288, 2>(a, io, barrier);
        else decode<528, 2>(a, io, barrier);
    } else {
        a.positions = reinterpret_cast<uintptr_t>(io.positions_c1);
        a.slots = reinterpret_cast<uintptr_t>(io.slot_mapping_store_ca1);
        if (r[Width] == 288) decode<288, 1>(a, io, barrier);
        else decode<528, 1>(a, io, barrier);
    }
    return reinterpret_cast<__gm__ bfloat16_t*>(scratch);
}

} // namespace deep_gemm::omok::compressor
