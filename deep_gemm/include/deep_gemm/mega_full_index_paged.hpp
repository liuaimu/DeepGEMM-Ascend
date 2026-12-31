#pragma once

#include <deep_gemm/layout/mega_full_index_decode_c2.hpp>
#include <deep_gemm/mega_compressor_common.hpp>
#include <deep_gemm/mfi_v2/index_prolog_mqa.hpp>
#include <deep_gemm/mfi_v2/mqa_logits.hpp>
namespace deep_gemm::index_prolog {

template <typename T>
__aicore__ inline __gm__ T* decode_ptr(uintptr_t address) {
    return reinterpret_cast<__gm__ T*>(address);
}

// Rotate the 16-wave walk to start inside the local 128-row Q/W tile.
// Wave w visits lane (origin + 2*w) mod 32. For cores 0..15 the
// implied origins are the 16 even lanes, and for cores 16..31 they
// are the 16 odd lanes. Thus each of the 512 bands is visited once.
__aicore__ inline uint32_t first_history_band(uint32_t core) {
    return core * 16 + (core >> 4);
}

// The first eight 64-token pages may be non-contiguous or shared. Test
// every destination, not just the slots belonging to this request.
// Each vector lane owns one half of the 2048 input slots.
__simd_vf__ inline void check_history_pages(__ubuf__ uint32_t* hit_ptr,
                                            __ubuf__ uint32_t* slots,
                                            __ubuf__ uint32_t* pages) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t hit, one, base[8];
    asc_duplicate_scalar(hit, 0u);
    asc_duplicate_scalar(one, 1u);
    #pragma unroll
    for (uint32_t p = 0; p < 8; ++p)
        asc_duplicate_scalar(base[p], pages[p] * 64u);
    for (uint32_t i = 0; i < 1024; i += 64) {
        vector_uint32_t dest;
        asc_loadalign(dest, slots + i);
        #pragma unroll
        for (uint32_t p = 0; p < 8; ++p) {
            vector_uint32_t offset;
            vector_bool match;
            asc_sub(offset, dest, base[p], all);
            asc_lt_scalar(match, offset, 64u, all);
            asc_select(hit, one, hit, match);
        }
    }
    asc_reduce_max(hit, hit, all);
    asc_storealign_1st(hit_ptr, hit);
}

// Q/W for this path uses at most 196 KiB of UB. Run the alias check
// before its first score wait, overlapping the first Q projection.
__aicore__ inline bool begin_history_check(const DecodeC2Args& a) {
    const uint32_t row = first_history_band(block_idx) * 8;
    if (a.kv.out_rows != 2048 || a.pages > (1u << 25) || a.page_stride < 64u * 68u ||
        decode_ptr<uint32_t>(a.lengths)[row] < 512)
        return false;
    auto* slots = reinterpret_cast<__ubuf__ uint32_t*>(208 * 1024);
    auto* pages = slots + 1024;
    auto* hit = pages + 8;
    asc_copy_gm2ub_align(slots, decode_ptr<uint32_t>(a.kv.slots) + get_subblockid() * 1024, 4096);
    asc_copy_gm2ub_align(pages, decode_ptr<uint32_t>(a.table) + uint64_t(row) * a.table_stride, 32);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
    check_history_pages(hit, slots, pages);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID6);
    return true;
}

template <uint32_t Tag>
__aicore__ inline void decode_rows_ready() {
    if DG_IS_AIV {
        static constexpr AscendC::SyncAllConfig ready = {PIPE_ALL, PIPE_MTE2};
        AscendC::SyncAll<true, ready>();
        set_intra_block(PIPE_MTE2, get_subblockid(), Tag);
    } else {
        AscendC::PipeBarrier<PIPE_ALL>();
        wait_intra_block(PIPE_MTE2, 0, Tag);
        wait_intra_block(PIPE_MTE2, 1, Tag);
    }
}

// A contiguous 128-query range makes the last core process the longest
// causal rows. Distribute 32-query bands round-robin while still
// splitting at request boundaries inside each band.
template <uint32_t Page, uint32_t Queries, bool C2 = false, bool Online = false, bool FineBands = false>
struct CompactPrefillScheduler : PagedMQALogitsScheduler<Queries, 512, Page, 32, true> {
    using Base = PagedMQALogitsScheduler<Queries, 512, Page, 32, true>;

    bool contiguous;
    uint32_t first_band = 0;

    // A long causal prefix has many full KV tiles and a small, uneven
    // tail. Interleave one L0A group per core so the tails balance across
    // waves. The group itself still reuses each paged L1/L0B load for
    // four M64 GEMMs and never crosses a request boundary.
    __aicore__ bool fine_bands() const {
        static_assert(!FineBands || (Online && Page == 64 && Queries == 8));
        return FineBands && this->max_context_len >= 32768;
    }

    __aicore__ CompactPrefillScheduler(uint32_t core, const DecodeC2Args& a)
        : Base(core, 4096, decode_ptr<uint32_t>(a.lengths), decode_ptr<uint32_t>(a.requests),
               nullptr, decode_ptr<uint32_t>(a.table), a.table_stride, a.page_stride, a.max_len) {
        // Short B=16 C2 requests share a KV prefix across adjacent
        // groups. Keep the 128 rows assigned by Base on the same core.
        contiguous = C2 && Page == 64 && Queries == 16 && a.kv.batch == 16 && a.max_len <= 1024;
        if (contiguous)
            return;
        const uint32_t rows = fine_bands() ? 8u : 32u;
        first_band = first_history_band(core);
        this->q_token_idx = fine_bands() ? first_band * 8 : core * rows;
        this->end_q_token_idx = this->q_token_idx + rows;
    }

    __aicore__ bool next_q_block(uint32_t& block, uint32_t& base, uint32_t& splits) {
        while (fine_bands() || this->q_token_idx < 4096) {
            while (Base::next_q_block(block, base, splits)) {
                if (!Online && this->request.context_len <= 512)
                    continue;
                return true;
            }
            if (contiguous)
                return false;
            // Wrap at wave 16. A band is exhausted only after all
            // request fragments inside it have been processed.
            if (fine_bands()) {
                const uint32_t band = (this->end_q_token_idx - 1) / 8;
                const uint32_t next = (((band + 32) & 480u) | ((band + 2) & 31u));
                if (next == first_band)
                    return false;
                this->q_token_idx = next * 8;
                this->end_q_token_idx = this->q_token_idx + 8;
                continue;
            }
            // Stagger four waves of 32 bands. With 128-token pages an
            // eight-band step visits all four quarters of a causal prefix.
            const uint32_t band = (this->end_q_token_idx - 1) / 32;
            this->q_token_idx = ((band & ~31u) + 32 + ((band + (Page == 64 && !Online ? 10 : 8)) & 31u)) * 32;
            this->end_q_token_idx = this->q_token_idx + 32;
        }
        return false;
    }
};

// Split a 1024-query range into symmetric 64-row bands. Both bands
// stay within the same request for aligned four-request batches.
template <uint32_t Page, uint32_t Queries>
struct BalancedPrefillScheduler : PagedMQALogitsScheduler<Queries, 512, Page, 32, true> {
    using Base = PagedMQALogitsScheduler<Queries, 512, Page, 32, true>;
    uint32_t second;

    __aicore__ BalancedPrefillScheduler(uint32_t core, const DecodeC2Args& a)
        : Base(core, 4096, decode_ptr<uint32_t>(a.lengths), decode_ptr<uint32_t>(a.requests),
               nullptr, decode_ptr<uint32_t>(a.table), a.table_stride, a.page_stride, a.max_len),
          second(0) {
        if (a.max_len <= 1024) {
            // Interleave opposite ends of the causal range across adjacent cores.
            // Even cores start low, including the core whose low band is zero.
            const uint32_t low = (core / 8) * 1024 + (core & 7u) * 64;
            const uint32_t first = Page == 128 && (core & 1u) ? (low ^ 960u) : low;
            this->q_token_idx = first;
            this->end_q_token_idx = first + 64;
            second = first ^ 960u;
        } else if constexpr (Page == 128) {
            // The eight-tile Compact C2 path is capped at 3072 keys.
            // Mirror the two 64-row bands of a single causal request so
            // each core handles both short and long rows. Keep full
            // 16-query groups and their absolute output offsets intact.
            if (a.kv.batch == 1 && a.max_len >= 2048) {
                // Alternate short and long KV sweeps on adjacent cores for
                // every mirrored pair. Core zero starts low, so its second
                // band cannot collide with the zero end-of-work sentinel.
                const uint32_t low = core * 64;
                const uint32_t first = (core & 1u) ? 4032 - low : low;
                this->q_token_idx = first;
                this->end_q_token_idx = first + 64;
                second = 4096 - 64 - first;
            }
        }
    }

    __aicore__ bool next_q_block(uint32_t& block, uint32_t& base, uint32_t& splits) {
        if (Base::next_q_block(block, base, splits))
            return true;
        if (!second)
            return false;
        this->q_token_idx = second;
        this->end_q_token_idx = second + 64;
        second = 0;
        return Base::next_q_block(block, base, splits);
    }
};

// SIMT compression lowers the mixed kernel UB ceiling to 224 KiB. Online
// selection and fixed-512 compact selection both fit a 64-row MAD.
template <uint32_t Page, uint32_t Mode, bool DecodeC2, uint32_t T = 96, bool Compact64 = false,
          bool FullRate = false, bool PrefillC2 = false, bool PreferLowerIndex = false, bool Overlap = false>
__aicore__ inline void decode_select(const DecodeC2Args& a) {
    auto* lengths = decode_ptr<uint32_t>(a.lengths);
    auto* table = decode_ptr<uint32_t>(a.table);
    auto* requests = decode_ptr<uint32_t>(a.requests);
    // C1 has one new key per row. C2 with 128-token pages benefits from
    // contiguous KV traversal, including its shorter prefixes.
    constexpr bool bypass = Compact64 && Mode == 1 && (Page == 64 || FullRate);
    if DG_IS_AIV {
        // A short row already has all its winners. Keep its DMA source
        // clear of the two FIX slots while Cube starts the longer rows.
        if constexpr (bypass) {
            static_assert(T == 4096);
            // FIX owns the low 128 KiB. Use a disjoint 16 KiB for up to
            // eight consecutive short rows and retire each run with one DMA.
            auto* packed = reinterpret_cast<__ubuf__ int32_t*>(128 * 1024);
            for (uint32_t base = (2 * block_idx + asc_get_sub_block_id()) * 8; base < T; base += 512) {
                uint32_t i = 0;
                while (i < 8) {
                    if (lengths[base + i] > 512) {
                        ++i;
                        continue;
                    }
                    const uint32_t first = i;
                    do {
                        mqa_topk::pack_row<false>(nullptr, nullptr, packed + (i - first) * 512,
                                                  lengths[base + i], 512);
                        ++i;
                    } while (i < 8 && lengths[base + i] <= 512);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
                    const uint32_t bytes = (i - first) * 2048;
                    asc_copy_ub2gm_align(decode_ptr<int32_t>(a.tokens) + (base + first) * 512,
                                         packed, 1, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
                    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
                    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
                }
            }
        } else {
            // K scratch has retired. The third FIX slot is still ours.
            auto* packed = reinterpret_cast<__ubuf__ int32_t*>(Overlap && a.max_len >= 32768 && a.max_len <= 65536 ? 128 * 1024 : 0);
            for (uint32_t row = 2 * block_idx + asc_get_sub_block_id(); row < T; row += 64) {
                const uint32_t length = min(a.max_len, lengths[row]);
                if (Mode == 4 || !length)
                    mqa_topk::finish_row(nullptr, nullptr, packed, decode_ptr<int32_t>(a.tokens) + row * 512,
                                         length, 512);
            }
        }
    }
    if constexpr (Mode != 4) {
        static_assert(Mode == 1 || Mode == 2);
        constexpr bool online = Mode == 2;
        constexpr bool fixed512 = Compact64 && Mode == 1;
        constexpr uint32_t mad_m = online || fixed512 ? 64 : 32;
        const auto select = [&](auto count, auto wide) __aicore__ {
            constexpr uint32_t tiles = decltype(count)::value;
            constexpr uint32_t capacity = tiles * mad_m / 32;
            constexpr bool narrow_decode = DecodeC2 && online && Page == 64 && !decltype(wide)::value;
            constexpr bool triple_scores = narrow_decode ||
                (T == 4096 && Compact64 && !FullRate && online && PrefillC2 && Page == 64 && !decltype(wide)::value);
            const auto make_scheduler = [&](uint32_t core) __aicore__ {
                if constexpr (online && PrefillC2 && Page == 64 && !decltype(wide)::value) {
                    // Online selection must also emit rows shorter than TopK.
                    return CompactPrefillScheduler<Page, capacity, false, true, PreferLowerIndex>(core, a);
                } else if constexpr (bypass) {
                    static_assert(T == 4096);
                    return CompactPrefillScheduler<Page, capacity, !FullRate>(core, a);
                } else if constexpr (fixed512 && tiles == 8) {
                    return BalancedPrefillScheduler<Page, capacity>(core, a);
                } else {
                    if constexpr (narrow_decode) {
                        // The full 32-core NextN launch gives each core three queries.
                        // Interleave four groups of eight logical cores. The two
                        // halves of a six-row request now use cores four places apart.
                        static_assert(!DecodeC2 || T == 96);
                        core = (core >> 2u) | ((core & 3u) << 3u);
                    }
                    auto schedule = PagedMQALogitsScheduler<capacity, 512, Page, 32, true>(
                        core, T, lengths, requests, nullptr, table, a.table_stride, a.page_stride, a.max_len);
                    if constexpr (narrow_decode) {
                        // With 11 or more packed six-row requests, query 64
                        // is live. Keep the original three-row partition and
                        // leave the variable-width multiply on the fallback.
                        if (__builtin_expect(lengths[64] != 0, 1))
                            return schedule;
                        const uint32_t rows = decode_rows_per_core(lengths);
                        // Keep the physical 96-row stride and absolute query IDs.
                        // Only the work interval changes. The zero-row pass above
                        // still writes all padded TopK outputs.
                        schedule.q_token_idx = rows * core;
                        schedule.end_q_token_idx = schedule.q_token_idx + rows;
                    }
                    return schedule;
                }
            };
            mqa_logits_core_impl<true, 32, 128, 512, mad_m, 2, 2, 4, Page, false, decltype(make_scheduler),
                                 true, true, true, online, tiles, decltype(wide)::value, false, 0, true, false,
                                 0, false, online, fixed512, bypass,
                                 fixed512 && !FullRate && Page == 64 && tiles == 8, PrefillC2 && !PreferLowerIndex, 0,
                                 triple_scores, PrefillC2, narrow_decode, false, Overlap && !decltype(wide)::value>(
                {64, a.q}, {64, a.cache}, decode_ptr<int16_t>(a.q_sf),
                decode_ptr<int16_t>(a.cache + Page * 64), {32, a.w}, {512, a.tokens}, make_scheduler, 512);
        };
        if constexpr (fixed512) {
            // Match the eight-tile UB layout. Only Page64 C2 bands reserve
            // the extended rows. Longer contexts still use filtered TopK.
            constexpr bool wideC2 = Page == 64 && !FullRate && PrefillC2;
            if (a.max_len <= (wideC2 ? kC2BandKeys : 3072u)) {
                select(std::integral_constant<uint32_t, 8>{}, std::false_type{});
                return;
            }
        }
        if constexpr (online && (PrefillC2 || (DecodeC2 && Page == 64))) {
            // Relative token IDs through 65535 fit in one halfword.
            if (a.max_len <= 65536) {
                select(std::integral_constant<uint32_t, 4>{}, std::false_type{});
                return;
            }
        }
        select(std::integral_constant<uint32_t, 4>{}, std::bool_constant<online>{});
    }
}

template <uint32_t T, bool NZ, bool Pos64, uint32_t Dr, bool NeoX, uint32_t Rows, uint32_t Page, uint32_t Mode,
          bool Compact64 = false, bool FullRate = false, bool PrefillC2 = false, uint32_t CandidateBlock = 0,
          bool PreferLowerIndex = false>
__aicore__ inline void finish_fixed_index(const DecodeC2Args& a, bool released = false) {
    AscendC::InitSocState();
    // Q/W does not read compressor outputs. Gate its first FIX on the
    // AIV completion signal while allowing L1 fills and MAD to start.
    // C2 can start Q/W before the compressor publishes the pre-RoPE
    // rows. Only the first FIX needs the AIV scratch to have drained.
    // The online C2 path has the same projection dependencies as compact C2.
    constexpr bool kOnlineQ = Mode == 2 && PrefillC2 && Page == 64;
    constexpr bool kEarlyQ = T == 4096 && Compact64 && !FullRate && (Mode == 1 || kOnlineQ) && Dr == 64;
    if constexpr (kEarlyQ) {
        if DG_IS_AIC {
            wait_intra_block(PIPE_FIX, 0, 9);
            wait_intra_block(PIPE_FIX, 1, 9);
        } else {
            // All AIVs publish before Q consumption. The Cube drains both
            // Q releases before it can read compressor rows for Index K.
            static constexpr AscendC::SyncAllConfig ready = {PIPE_ALL, PIPE_MTE2};
            AscendC::SyncAll<true, ready>();
            if (!released)
                set_intra_block(PIPE_MTE2, get_subblockid(), 9);
        }
    } else if constexpr (T == 96 && Mode != 4) {
        if DG_IS_AIC {
            if (block_idx < a.k_begin) {
                wait_intra_block(PIPE_FIX, 0, 9);
                wait_intra_block(PIPE_FIX, 1, 9);
            } else {
                decode_rows_ready<9>();
            }
        } else {
            decode_rows_ready<9>();
        }
    } else {
        decode_rows_ready<9>();
    }
    using Pos = std::conditional_t<Pos64, int64_t, int32_t>;
    const auto& kv = a.kv;
    constexpr bool may_overlap = kEarlyQ && kOnlineQ && PreferLowerIndex;
    const bool long_prefix = may_overlap && a.max_len >= 32768 && a.max_len <= 65536;
    // Both AIVs must approve. An empty first row, irregular metadata,
    // or a collision in either half forces the first DMA behind K.
    bool checking_history = false;
    bool read_only = false;
    using Store = qw_sparse::StoreSparseWeightsAt<176 * 1024>;
    if constexpr (Compact64 && (Mode == 1 || kOnlineQ) && Dr == 64) {
        const auto project_k = [&]() __aicore__ {
            index_k::run<512, NZ, Pos64, Dr, NeoX, 64, true, true, !FullRate>(
                decode_ptr<bfloat16_t>(kv.out), decode_ptr<bfloat16_t>(a.wk), decode_ptr<bfloat16_t>(a.gamma),
                decode_ptr<Pos>(kv.positions), decode_ptr<float>(a.trig), decode_ptr<int32_t>(kv.slots),
                decode_ptr<uint8_t>(a.cache), nullptr, kv.out_rows, Page, a.pages, a.page_stride, 512, a.w_stride,
                a.trig_stride, a.eps_hi, a.eps_lo, block_idx, get_block_num());
        };
        const auto project_qw = [&]() __aicore__ {
            ipqw::run<64, false, Store, kEarlyQ && Page == 64 ? 4 : 8, false, kEarlyQ>(
                decode_ptr<bfloat16_t>(a.x), decode_ptr<float8_e4m3_t>(a.qr), decode_ptr<float8_e4m3_t>(a.wqb),
                decode_ptr<bfloat16_t>(a.ww), decode_ptr<int16_t>(a.qr_sf), decode_ptr<int16_t>(a.wqb_sf),
                decode_ptr<float>(a.sin), decode_ptr<float>(a.cos), decode_ptr<uint8_t>(a.q),
                decode_ptr<uint8_t>(a.q_sf), decode_ptr<bfloat16_t>(a.w), T, a.scale);
        };
        if constexpr (kEarlyQ) {
            if constexpr (may_overlap) {
                if DG_IS_AIV {
#if defined(DG_G6_DENSE)
                    // A complete input chunk emits at most 2048 new rows. If the
                    // first query sees more than 2560, its first 512 are historical.
                    // An inline history loader must wait for all writers instead.
                    read_only = long_prefix && decode_ptr<uint32_t>(a.lengths)[first_history_band(block_idx) * 8] > 2560;
#else
                    if (long_prefix)
                        checking_history = begin_history_check(a);
#endif
                }
            }
            project_qw();
            // Q/W drains L1 and L0A/B events and queues the W release
            // waits on FIX. K may fetch its inputs while W is stored.
            // AIV still drains the W buffers before K reuses its scratch.
            if constexpr (kOnlineQ) {
                if DG_IS_AIV {
                    asc_sync_pipe(PIPE_ALL);
                    // The single K tile per core starts at 128 KiB.
                    // FIX may fill scores 0 and 1 while K uses upper UB.
                    // Score 2 stays unavailable until K and padding retire.
                    if (long_prefix) {
                        set_intra_block(PIPE_MTE2, get_subblockid(), 0);
                        set_intra_block(PIPE_MTE2, get_subblockid(), 2);
                    }
                    if (checking_history) {
                        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID6);
                        read_only = *reinterpret_cast<__ubuf__ uint32_t*>(208 * 1024 + 4096 + 32) == 0;
                    }
                    if (read_only)
                        set_intra_block(PIPE_MTE2, get_subblockid(), 11);
                }
            } else {
                asc_sync_pipe(PIPE_ALL);
            }
            project_k();
        } else {
            project_k();
            asc_sync_pipe(PIPE_ALL);
            project_qw();
        }
    } else if constexpr (T > 128 || Mode == 4) {
        // The four-way streaming prolog uses 240 KiB. Stage Q in eight-head
        // bands and use the 32-row K path to stay inside the SIMT UB budget.
        if constexpr (T > 128 && Mode != 4) {
            ipqw::run<64, false, Store, 8>(
                decode_ptr<bfloat16_t>(a.x), decode_ptr<float8_e4m3_t>(a.qr), decode_ptr<float8_e4m3_t>(a.wqb),
                decode_ptr<bfloat16_t>(a.ww), decode_ptr<int16_t>(a.qr_sf), decode_ptr<int16_t>(a.wqb_sf),
                decode_ptr<float>(a.sin), decode_ptr<float>(a.cos), decode_ptr<uint8_t>(a.q),
                decode_ptr<uint8_t>(a.q_sf), decode_ptr<bfloat16_t>(a.w), T, a.scale);
            asc_sync_pipe(PIPE_ALL);
        }
        index_k::run<512, NZ, Pos64, Dr, NeoX, (T == 4096 ? 32 : Rows), true, Compact64 && Mode == 1>(
            decode_ptr<bfloat16_t>(kv.out), decode_ptr<bfloat16_t>(a.wk), decode_ptr<bfloat16_t>(a.gamma),
            decode_ptr<Pos>(kv.positions), decode_ptr<float>(a.trig), decode_ptr<int32_t>(kv.slots),
            decode_ptr<uint8_t>(a.cache), nullptr, kv.out_rows, Page, a.pages, a.page_stride, 512, a.w_stride,
            a.trig_stride, a.eps_hi, a.eps_lo, block_idx, get_block_num());
    } else {
        // T=96 assigns W-only cores. The 4 KiB W conversion tile fits above
        // the Q pair output without the generic prologue's 241 KiB offset.
        run_prolog<512, NZ, Pos64, Dr, NeoX, Rows, Store>(
            decode_ptr<bfloat16_t>(a.x), decode_ptr<float8_e4m3_t>(a.qr), decode_ptr<float8_e4m3_t>(a.wqb),
            decode_ptr<bfloat16_t>(a.ww), decode_ptr<int16_t>(a.qr_sf), decode_ptr<int16_t>(a.wqb_sf),
            decode_ptr<float>(a.sin), decode_ptr<float>(a.cos), decode_ptr<uint8_t>(a.q),
            decode_ptr<uint8_t>(a.q_sf), decode_ptr<bfloat16_t>(a.w), decode_ptr<bfloat16_t>(kv.out),
            decode_ptr<bfloat16_t>(a.wk), decode_ptr<bfloat16_t>(a.gamma), decode_ptr<Pos>(kv.positions),
            decode_ptr<float>(a.trig), decode_ptr<int32_t>(kv.slots), decode_ptr<uint8_t>(a.cache),
            nullptr, T, T, a.k_begin, a.scale, Page, a.pages, a.page_stride, 512, a.w_stride, a.trig_stride,
            a.eps_hi, a.eps_lo);
    }
    // Only a contiguous band reads Q produced by the same core. Its Cube
    // can load that Q while AIVs finish K. No KV page is read before flag 10.
    if constexpr (T == 4096 && Compact64 && !FullRate && Mode == 1 && Page == 64) {
        if DG_IS_AIC {
            if (a.kv.batch == 16 && a.max_len <= 1024)
                AscendC::PipeBarrier<PIPE_ALL>();
            else
                decode_rows_ready<10>();
        } else {
            decode_rows_ready<10>();
        }
    } else if constexpr (kEarlyQ && kOnlineQ) {
        // Flag 11 gates the first Q group and first KV tile. On a hit
        // both Q halves are local and the pages cannot be overwritten.
        // Flag 10 still gates every subsequent read on all cores.
        if DG_IS_AIC {
            const uint32_t gate = long_prefix ? 11u : 10u;
            wait_intra_block(PIPE_MTE2, 0, gate);
            wait_intra_block(PIPE_MTE2, 1, gate);
        } else {
            decode_rows_ready<10>();
            if (long_prefix && !read_only)
                set_intra_block(PIPE_MTE2, get_subblockid(), 11);
        }
    } else {
        decode_rows_ready<10>();
    }
    if constexpr (CandidateBlock && Mode != 0) {
        static_assert(T == 4096 && (Mode == 1 || Mode == 4));
        // The host proved that every block fits. Mode 4 also skips Q/W
        // and token scoring. Both paths still update main and Index K.
        decode_select<Page, Mode, /*DecodeC2=*/false, T, Compact64, FullRate, PrefillC2, PreferLowerIndex>(a);
        if DG_IS_AIV {
            // Reuse drained score storage. Eight logical rows occupy at
            // most 128 KiB, including the -1 padding of every output row.
            constexpr uint32_t batch = 8;
            auto* packed = reinterpret_cast<__ubuf__ int32_t*>(0);
            auto* lengths = decode_ptr<uint32_t>(a.lengths);
            auto* blocks = decode_ptr<int32_t>(a.candidates);
            const uint32_t bytes = batch * a.block_topk * sizeof(int32_t);
            for (uint32_t base = (2 * block_idx + asc_get_sub_block_id()) * batch;
                 base < T; base += 64 * batch) {
                for (uint32_t i = 0; i < batch; ++i) {
                    const uint32_t count = ceil_div(min(lengths[base + i], a.max_len), CandidateBlock);
                    mqa_topk::pack_row<false, true>(nullptr, nullptr, packed + i * a.block_topk,
                                                    count, a.block_topk);
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
                asc_copy_ub2gm_align(blocks + base * a.block_topk, packed, 1, bytes,
                                     asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
                asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
                asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
            }
        }
    } else if constexpr (CandidateBlock) {
        static_assert((T <= 384 || T == 4096) && Mode == 0);
        // Keep logical token IDs and per-request block IDs in separate GM outputs.
        if constexpr (T == 4096 && Page == 64 && CandidateBlock == 16) {
            // Keep the complete score row on chip for the first overflow
            // beyond 512 blocks. Dispatch only for the validated output width.
            if (a.block_topk == 512 && a.max_len <= kC1CompactKeys) {
                run_mqa_candidate_topk<32, Page, CandidateBlock, true, false, 0, false, 0, true>(
                    T, a.max_len, a.block_topk, 32, a.table_stride, a.page_stride,
                    decode_ptr<uint8_t>(a.q), decode_ptr<uint8_t>(a.cache), decode_ptr<int16_t>(a.q_sf), nullptr,
                    decode_ptr<bfloat16_t>(a.w), decode_ptr<uint32_t>(a.lengths), decode_ptr<uint32_t>(a.table),
                    decode_ptr<uint32_t>(a.requests), decode_ptr<int32_t>(a.tokens), decode_ptr<int32_t>(a.candidates));
                return;
            }
        }
        constexpr bool dynamic_rows = T == 96 && Page == 128 && CandidateBlock == 8;
        run_mqa_candidate_topk<32, Page, CandidateBlock, true, false, 0, false, 16640, false, dynamic_rows>(
            T, a.max_len, a.block_topk, 32, a.table_stride, a.page_stride,
            decode_ptr<uint8_t>(a.q), decode_ptr<uint8_t>(a.cache), decode_ptr<int16_t>(a.q_sf), nullptr,
            decode_ptr<bfloat16_t>(a.w), decode_ptr<uint32_t>(a.lengths), decode_ptr<uint32_t>(a.table),
            decode_ptr<uint32_t>(a.requests), decode_ptr<int32_t>(a.tokens), decode_ptr<int32_t>(a.candidates));
    } else {
        decode_select<Page, Mode, /*DecodeC2=*/false, T, Compact64, FullRate, PrefillC2, PreferLowerIndex, may_overlap>(a);
    }
}

} // namespace deep_gemm::index_prolog
