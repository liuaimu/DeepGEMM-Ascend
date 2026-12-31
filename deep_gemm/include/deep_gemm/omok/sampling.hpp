#pragma once
#include <deep_gemm/omok/projections.hpp>
#include <deep_gemm/omok/choice.hpp>

namespace deep_gemm::omok {

template<bool Final>
__simt_vf__ __aicore__ __launch_bounds__(256) inline void reduce_logits(
        FP scores, FP correction, __gm__ Choice* partial, I32 best, FP logp,
        int rows, int vocab, int step, uint32_t aiv) {
    const int lane = threadIdx.x % 32;
    for (int job = (aiv*wave+threadIdx.x)/32; job < rows*(Final ? 1 : parts); job += workers/32) {
        const int b = Final ? job : job/parts;
        Choice a{0.f,0.f,0};
        if constexpr (Final) {
            for (int i=lane; i<parts; i+=32) {
                auto v = partial+b*parts+i;
                a = merge(a,{asc_ldcg(&v->high),asc_ldcg(&v->sum),asc_ldcg(&v->id)});
            }
        } else {
            const int row = step < 0 ? b : b*steps + step;
            for (int i=job%parts*32+lane; i<vocab; i+=parts*32) {
                // Target and Draft reuse Logits. Each Markov step replaces Corrections.
                float z = asc_ldcg(scores+row*vocab+i);
                if (step >= 0) z += asc_ldcg(correction+b*vocab+i);
                a = merge(a,{z,1.f,i});
            }
        }
        for (int delta=16; delta; delta/=2) {
            Choice other{asc_shfl_xor(a.high,delta), asc_shfl_xor(a.sum,delta),
                         asc_shfl_xor(a.id,delta)};
            a = merge(a,other);
        }
        if (lane == 0) {
            if constexpr (Final) {
                best[b] = a.id;
                logp[b] = -logf(a.sum);
            } else {
                partial[job].high = a.high;
                partial[job].sum = a.sum;
                partial[job].id = a.id;
            }
        }
    }
}

template<bool Final>
__aicore__ inline void reduce(Record p, int rows, int step) {
    if DG_IS_AIV {
        asc_vf_call<reduce_logits<Final>>(cce::dim3(wave), address<float>(p,Logits),
            address<float>(p,Corrections),address<Choice>(p,Partial),address<int32_t>(p,Best),
            address<float>(p,Logp),rows,int(p[Vocab]),step,vector_id());
    }
    Barrier{}();
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void verify_rows(
        Io io, int batch, I32 best, FP logp, U8 stop, DraftRows draft, int window, int ring, int noise) {
    int b = threadIdx.x;
    if (b >= batch) return;
    stop[b] = verify(io,b,batch,best,logp);
    for (int j=0; j<steps; ++j) draft_row(io,draft,b*steps+j,batch,window,ring,noise);
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void markov_input(
        BF embedding, BF dst, I32 seeds, I32 predicted, int batch, int j, uint32_t aiv) {
    const int i = aiv*wave+threadIdx.x;
    if (i >= batch*markov_rank) return;
    int b=i/markov_rank, token=j ? predicted[b*steps+j-1] : seeds[b];
    dst[i] = embedding[uint64_t(token < 0 ? 0 : token)*markov_rank+i%markov_rank];
}

// Persist the draft distribution before masking scheduler confidence for EOS.
// The greedy verifier will only read chosen ids, but pool users expect the
// full log probabilities. Slot zero is reserved, even on all-padding ranks.
__simt_vf__ __aicore__ __launch_bounds__(256) inline void save_draft(
        Io io, BF pre_norm, BF emb, BF weight, I32 best, FP logp, FP scores, FP correction,
        I32 tokens, FP confidence, FP pool, U8 stopped, int slots, int vocab,
        float inv_temp, int batch, int j, uint32_t aiv) {
    const uint32_t lane = threadIdx.x % 32;
    for (int b=(aiv*wave+threadIdx.x)/32; b<batch; b+=workers/32) {
        int row=b*steps+j, dst=pool_row(io.mtp_info_write_slots[b],slots,j);
        const bool live=io.sampled_token_ids[b]>=0;
        float z=0.f;
        for (uint32_t c=lane; c<hidden; c+=32)
            z += __bfloat162float(asc_ldcg(pre_norm+row*hidden+c))*__bfloat162float(weight[c]);
        for (uint32_t c=lane; c<markov_rank; c+=32)
            z += __bfloat162float(asc_ldcg(emb+b*markov_rank+c))*__bfloat162float(weight[hidden+c]);
        for (int d=16; d; d/=2) z+=asc_shfl_xor(z,d);
        if (lane==0) {
            float prob=1.f/(1.f+expf(-fminf(60.f,fmaxf(-60.f,z*inv_temp))));
            const int winner=asc_ldcg(best+b);
            io.predict_token_ids[row]=live ? winner : -1;
            io.confidence_rates[row]=live && !stopped[b] ? prob : 0.f;
            if (live && dst>=0) {
                tokens[dst]=winner;
                confidence[dst]=prob;
            }
        }
    }
    for (int i=aiv*wave+threadIdx.x; i<batch*vocab; i+=workers) {
        int b=i/vocab, dst=pool_row(io.mtp_info_write_slots[b],slots,j);
        if (dst<0 || io.sampled_token_ids[b]<0) continue;
        // Only the reducing warps publish best/logp. Every AIV consumes them
        // again for the next step at the same addresses.
        const int row=(b*steps+j)*vocab, winner=asc_ldcg(best+b);
        const float top=asc_ldcg(scores+row+winner)+asc_ldcg(correction+b*vocab+winner);
        pool[uint64_t(dst)*vocab+i%vocab]=(asc_ldcg(scores+row+i%vocab)+asc_ldcg(correction+i)-top)+asc_ldcg(logp+b);
    }
}

} // namespace deep_gemm::omok
