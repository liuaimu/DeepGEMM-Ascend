#pragma once

#include <deep_gemm/omok/barrier.hpp>
#include <deep_gemm/omok/paged_mqa.hpp>

namespace deep_gemm::omok::paged_mqa {

// One launch reuses the event IDs and the FIRST snapshot with three different queries.
template <int>
__global__ __mix__(1, 2) void paged_check(__gm__ const uint64_t* records, __gm__ uint8_t* q, __gm__ int16_t* sf,
        __gm__ bfloat16_t* weights, __gm__ int32_t* meta, __gm__ int32_t* tables, __gm__ uint8_t* valid,
        __gm__ int32_t* out, __gm__ uint8_t* scratch, uint32_t rows, uint32_t cols) {
    asc_init();
    const Barrier sync{};
    Io io{};
    io.valid_token_mask = valid;
    io.table_cols = cols;
    io.block_tables = tables;
    io.klen1 = meta;
    io.klen2 = meta + rows;
    io.query_indices = meta + 2 * rows;
    for (uint32_t i = 0; i < 4; ++i) {
        run(records + i * Words, Query{q + i * rows * 2048, sf + i * rows * 64},
            weights + i * rows * 32, io, out + i * rows * 512, scratch, rows, sync);
        sync();
    }
}

} // namespace deep_gemm::omok::paged_mqa
