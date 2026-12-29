#pragma once

#include <deep_gemm/ascend.hpp>

namespace deep_gemm::omok {

// All 32 MIX blocks participate, including ranks with no live requests.
// Drain local producers, fan in both AIVs, rendezvous AICs, then release AIVs.
// Flag 15 is reused only after the called stage has consumed its own events.
struct Barrier {
    __aicore__ inline void operator()() const {
        asc_sync_pipe(PIPE_ALL);
        if DG_IS_AIC {
            wait_intra_block(PIPE_FIX, 0, 15);
            wait_intra_block(PIPE_FIX, 1, 15);
            asc_sync_inter_arrive(PIPE_FIX, 0);
            asc_sync_inter_wait(PIPE_FIX, 0);
            set_intra_block(PIPE_FIX, 0, 15);
            set_intra_block(PIPE_FIX, 1, 15);
        } else {
            const auto sub = asc_get_sub_block_id();
            asc_sync_data_barrier(DSB_DDR);
            set_intra_block(PIPE_MTE3, sub, 15);
            wait_intra_block(PIPE_MTE2, sub, 15);
        }
        asc_sync_pipe(PIPE_ALL);
    }
};

} // namespace deep_gemm::omok
