#pragma once

#include <deep_gemm/mqa_logits.hpp>
#include <deep_gemm/paged_sparse_mqa_logits_metadata.hpp>
#include <deep_gemm/paged_sparse_mqa_logits.hpp>
#include <deep_gemm/omok/io.hpp>
#include <deep_gemm/omok/paged_slots.hpp>

namespace deep_gemm::omok::paged_mqa {

using Record = __gm__ const uint64_t*;
struct Query {
    __gm__ uint8_t* data;  // [T,32,64] packed E2M1
    __gm__ int16_t* sf;    // [T,32,2] row-major pairs of E8M0
};
enum Field : uint32_t {
    Mode, Cache, Pages, Page, Stride, Blocks, Mapping, Splits, Physical, Compact, RowInfo, Words = 16
};
enum Route : uint32_t { Dense, Source, First, Reuse };
static_assert(kNumAICores == 32 && kNumAIVs == 64);

template <typename T>
__aicore__ inline __gm__ T* ptr(Record r, Field i) {
    return reinterpret_cast<__gm__ T*>(r[i]);
}

__simt_vf__ __launch_bounds__(256) inline void restore(
        __gm__ int32_t* out, __gm__ int32_t* lengths, __gm__ int32_t* table,
        __gm__ uint8_t* valid, __gm__ int32_t* blocks, __gm__ uint32_t* info,
        uint32_t rows, uint32_t cols, uint32_t pages, uint32_t page, uint32_t aiv) {
    for (uint32_t i = aiv * 256 + threadIdx.x; i < rows * 512; i += kNumAIVs * 256) {
        const uint32_t row = i / 512;
        // query_indices groups consecutive queries. It is not an index into the expanded table.
        out[i] = asc_ldcg(valid+row) ? physical_slot(asc_ldcg(out+i), asc_ldcg(lengths+row),
            info ? asc_ldcg(info+row) & 65535u : 0u,
            blocks ? blocks + row * 2048 : nullptr, table + static_cast<uint64_t>(row) * cols,
            cols, pages, page) : -1;
    }
}

template <uint32_t PageSize>
__aicore__ inline void dense(Record r, Query q, __gm__ bfloat16_t* w, const Io& io,
                             __gm__ int32_t* idx, __gm__ uint32_t* lengths, uint32_t rows) {
    // Streaming Top512, whole-row scheduling. No host-resident split-KV plan.
    run_paged_mqa_logits<true, 32, 128, PageSize, 512, 32, 2, 2, 4, false, true, 2, true>(
        rows, io.table_cols, r[Stride], {64, reinterpret_cast<uintptr_t>(q.data)}, q.sf,
        {64, r[Cache]}, {32, reinterpret_cast<uintptr_t>(w)}, {512, reinterpret_cast<uintptr_t>(idx)},
        lengths, reinterpret_cast<__gm__ uint32_t*>(io.block_tables),
        reinterpret_cast<__gm__ uint32_t*>(io.query_indices), nullptr, 512, io.table_cols * PageSize);
}

template <bool Initial, uint64_t Pitch>
__aicore__ inline void sparse(Record r, Query q, __gm__ bfloat16_t* w, __gm__ int32_t* idx,
                              __gm__ uint8_t* scratch, uint32_t rows) {
    run_paged_sparse_mqa_logits<Initial, true, 32, 8, Pitch, Initial ? 128 : 64, true, false, 16384, true>(
        32, 512, q.data, q.sf, ptr<uint8_t>(r, Cache), ptr<uint8_t>(r, Compact), w,
        reinterpret_cast<__gm__ bfloat16_t*>(idx), ptr<uint32_t>(r, Physical), ptr<uint16_t>(r, Mapping),
        ptr<uint32_t>(r, Splits), rows, 512, 16384, reinterpret_cast<__gm__ bfloat16_t*>(scratch),
        ptr<uint32_t>(r, RowInfo));
}

// Caller publishes Q, W and ICA pages before entry and joins all AIVs after restore.
template <typename Barrier>
__aicore__ inline void run(Record r, Query q, __gm__ bfloat16_t* weights, const Io& io,
                           __gm__ int32_t* indices, __gm__ uint8_t* scratch, uint32_t rows,
                           const Barrier& barrier) {
    const auto mode = static_cast<uint32_t>(r[Mode]);
    const auto page = static_cast<uint32_t>(r[Page]);
    auto* lengths = reinterpret_cast<__gm__ uint32_t*>(page == 128 ? io.klen1 : io.klen2);
    auto* requests = reinterpret_cast<__gm__ uint32_t*>(io.query_indices);
    const auto aiv = uint32_t(2 * asc_get_block_idx() + asc_get_sub_block_id());
    if (mode == Dense) {
        if (page == 64)
            dense<64>(r, q, weights, io, indices, lengths, rows);
        else
            dense<128>(r, q, weights, io, indices, lengths, rows);
    } else if (mode == Source) {
        run_mqa_candidate_topk<32, 128, 8, true>(
            rows, io.table_cols * 128, 2048, 32, io.table_cols, r[Stride], q.data, ptr<uint8_t>(r, Cache),
            q.sf, nullptr, weights, lengths, reinterpret_cast<__gm__ uint32_t*>(io.block_tables),
            requests, indices, ptr<int32_t>(r, Blocks));
    } else if (mode == First) {
        if DG_IS_AIV {
            using Stats = deep_gemm::layout::paged_sparse_mqa_logits::QBlockStats;
            // SIMT checks LDS/STS against the declared UB size. A raw pointer
            // at zero alone does not reserve the storage for plan_range.
            // The following sparse score path reuses this region after the fence.
            using Header = paged_sparse_mqa_logits_metadata::LocalHeader;
            constexpr uint32_t work_words = 24 * 2048 + 256;
            constexpr uint32_t bytes = deep_gemm::layout::sparse_mqa::kSparseUBBytes;
            static_assert(work_words * sizeof(uint32_t) + sizeof(Header) <= bytes);
            alignas(32) __ubuf__ uint32_t work[bytes / sizeof(uint32_t)];
            auto* header = reinterpret_cast<__ubuf__ Header*>(work + work_words);
            paged_sparse_mqa_logits_metadata::run_paged_sparse_mqa_prepare<2048, 8, 128, 512, 64>(
                aiv, work, header, ptr<int32_t>(r, Blocks), lengths, requests, io.block_tables, ptr<uint32_t>(r, Physical),
                ptr<uint16_t>(r, Mapping), reinterpret_cast<__gm__ Stats*>(scratch),
                reinterpret_cast<__gm__ uint64_t*>(scratch + aligned(uint32_t(rows * sizeof(Stats)), 512u)),
                rows, io.table_cols, ptr<uint32_t>(r, Splits), ptr<uint32_t>(r, RowInfo));
        }
        barrier();
        if (r[Stride] == 114048)
            sparse<true, 114048>(r, q, weights, indices, scratch, rows);
        else
            sparse<true, 8704>(r, q, weights, indices, scratch, rows);
    } else {
        sparse<false, 4352>(r, q, weights, indices, scratch, rows);
    }
    barrier();
    if DG_IS_AIV {
        asc_vf_call<restore>(cce::dim3(256), indices, reinterpret_cast<__gm__ int32_t*>(lengths),
            io.block_tables, io.valid_token_mask, mode >= First ? ptr<int32_t>(r, Blocks) : nullptr,
            ptr<uint32_t>(r, RowInfo), rows, io.table_cols, uint32_t(r[Pages]), page, aiv);
    }
}

} // namespace deep_gemm::omok::paged_mqa
