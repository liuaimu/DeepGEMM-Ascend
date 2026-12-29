#pragma once
#include <deep_gemm/omok/io.hpp>

#ifdef __CCE__
#define DG_ROUND_FN __aicore__ __simt_callee__ inline
#else
#define DG_ROUND_FN inline
#endif

namespace deep_gemm::omok {

constexpr int width = 6, steps = width - 1;
constexpr int targets = 40, drafts = 3;

// Includes the correction/bonus token. A matched EOS becomes the final token
// so no prediction past the stop ever reaches the scheduler.
DG_ROUND_FN bool verify(const Io& io, int b, int batch, __gm__ const int32_t* best,
                        __gm__ const float* logp) {
    const int start = io.first_token_positions[b];
    const int length = io.seqlens_q[b];
    io.sampled_token_ids[b] = -1;
    io.token_logprobs[b] = 0;
    io.num_accepted_tokens[b] = 0;
    if (start < 0 || start > width * batch - width || length < 1 || length > width ||
        !io.valid_token_mask[start]) return false;
    for (int j = 0; j < length; ++j) {
        int r = start + j, token = best[r];
        bool stop = token == io.stop_token_ids[2*b] || token == io.stop_token_ids[2*b+1];
        if (stop || j + 1 == length || !io.valid_token_mask[r+1] || token != io.input_ids[r+1]) {
            io.sampled_token_ids[b] = token;
            io.token_logprobs[b] = logp[r];
            io.num_accepted_tokens[b] = j;
            return stop;
        }
        io.accepted_token_ids[r] = token;
        io.accepted_token_logprobs[r] = logp[r];
    }
    return false;
}

struct DraftRows {
    __gm__ int32_t *ids, *positions, *slots, *indices;
    __gm__ uint8_t *valid, *force;
};

// DFlash uses a shared noncausal noise block, not five causal decode rows.
// Never use the first 5*B target masks: the two phases have different pitches.
DG_ROUND_FN void draft_row(const Io& io, DraftRows out, int row, int batch,
                           int window, int ring, int noise) {
    const int b = row / steps, j = row % steps, first = io.first_token_positions[b];
    const bool live = first >= 0 && first <= width * batch - width && io.sampled_token_ids[b] >= 0 &&
                      io.valid_token_mask[first] && io.slot_mapping_store_swa[first] >= 0;
    const int last = live ? io.positions[first] + io.num_accepted_tokens[b] : 0;
    const int base = live ? io.slot_mapping_store_swa[first] - io.positions[first] % ring : 0;
    out.valid[row] = live;
    out.force[row] = live && io.gate_force_random[first];
    out.ids[row] = !live ? 0 : (j ? noise : io.sampled_token_ids[b]);
    out.positions[row] = live ? last + 1 + j : 0;
    out.slots[row] = live ? base + (last + 1 + j) % ring : -1;
    const int pitch = (window + steps + 63) / 64 * 64;
    for (int t = 0; t < pitch; ++t) {
        int p = last + 1 - window + t;
        out.indices[row*pitch+t] = live && p >= 0 && t < window + steps ? base + p % ring : -1;
    }
}

DG_ROUND_FN int pool_row(int slot, int capacity, int j) {
    return slot > 0 && slot < capacity ? slot * steps + j : -1;
}

DG_ROUND_FN bool wins(float value, int token, float high, int best) {
    return value > high || (value == high && token < best);
}

// Also instantiated by the host trace tests. No dispatch to host inside this
// function. Every rank visits all FFNs even when its entire input is padding.
template<int Batch, class Device>
__aicore__ inline void run_round(Device& d) {
    static_assert(Batch >= 1 && Batch <= 64);
    constexpr int T = Batch * width, D = Batch * steps;
    d.template embed<false>(T);
    for (int l = 0; l < targets; ++l) d.template layer<false>(l, T);
    d.project_main_cache(T);
    d.template head<false>(T);
    d.verify_and_prepare(Batch);
    d.template embed<true>(D);
    for (int l = targets; l < targets + drafts; ++l) d.template layer<true>(l, D);
    d.template head<true>(D);
    for (int j = 0; j < steps; ++j) d.markov(j, Batch);
}

} // namespace deep_gemm::omok
#undef DG_ROUND_FN
