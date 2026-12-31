#pragma once

#include <deep_gemm/omok/attention.hpp>
#include <deep_gemm/omok/engram.hpp>
#include <deep_gemm/omok/hc.hpp>
#include <deep_gemm/omok/moe/step.hpp>
#include <deep_gemm/omok/sampling.hpp>

namespace deep_gemm::omok {

__simt_vf__ __aicore__ __launch_bounds__(256) inline void prepare_target(
        Io io, U8 valid, U8 force, I32 indices, int window, int ring, int rows, uint32_t aiv) {
    for (int i=aiv*wave+threadIdx.x; i<rows*window; i+=workers) {
        int r=i/window, col=i%window;
        const bool live=io.valid_token_mask[r];
        if (col==0) {
            valid[r]=live;
            force[r]=live && io.gate_force_random[r];
            io.accepted_token_ids[r]=-1;
            io.accepted_token_logprobs[r]=0;
        }
        int start=io.kv_swa_index_offset_len[2*r], n=io.kv_swa_index_offset_len[2*r+1];
        indices[i]=live && start>=0 && col<n ? start/ring*ring+(start+col)%ring : -1;
    }
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void lookup(
        BF weight, I32 ids, U8 valid, BF out, uint32_t vocab, uint32_t rows, uint32_t aiv) {
    for (uint32_t i=aiv*wave+threadIdx.x; i<rows*hidden; i+=workers) {
        uint32_t row=i/hidden, id=ids[row];
        out[i]=valid[row] && id<vocab ? weight[uint64_t(id)*hidden+i%hidden] : __float2bfloat16_rn(0.f);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(256) inline void snapshot(
        BF residual, BF x, BF features, BF shared, int feature, bool save, uint32_t rows, uint32_t aiv) {
    for (uint32_t i=aiv*wave+threadIdx.x; i<rows*hidden; i+=workers) {
        if (save) shared[i]=asc_ldcg(x+i);
        if (feature>=0) {
            uint32_t row=i/hidden, col=i%hidden;
            float v=0.f;
            for (int k=0;k<4;++k) v+=__bfloat162float(asc_ldcg(residual+(row*4+k)*hidden+col));
            features[(row*3+feature)*hidden+col]=__float2bfloat16_rn(0.25f*v);
        }
    }
}

template<int Batch>
struct Device {
    Record p;
    Record layers;
    Io io;

    template<bool Draft>
    __aicore__ inline void embed(int rows) {
        BF x=address<bfloat16_t>(p,X);
        if DG_IS_AIV {
            if constexpr (!Draft) {
                asc_vf_call<prepare_target>(cce::dim3(wave),io,address<uint8_t>(p,Valid),
                    address<uint8_t>(p,Force),address<int32_t>(p,WindowSlots),int(p[Window]),int(p[Ring]),
                    rows,vector_id());
            }
            asc_vf_call<lookup>(cce::dim3(wave),address<bfloat16_t>(p,Embed),
                Draft ? address<int32_t>(p,DraftIds) : io.input_ids,
                Draft ? address<uint8_t>(p,DraftValid) : io.valid_token_mask,
                x,uint32_t(p[Vocab]),uint32_t(rows),vector_id());
        }
        Barrier{}();
        hc::expand(address<bfloat16_t>(p,Residual),x,rows,Barrier{});
    }

    template<bool Draft>
    __aicore__ inline void layer(int i, int rows) {
        const auto l=layers+i*LayerWords;
        BF trunk=address<bfloat16_t>(p,Residual), x=address<bfloat16_t>(p,X), y=address<bfloat16_t>(p,Y);
        U8 work=address<uint8_t>(p,HCWork);
        bool first=i==(Draft ? targets : 0);
        bool last=i==(Draft ? targets+drafts-1 : targets-1);
        if (l[Engram]) {
            engram::run(address<uint64_t>(l,Engram),trunk,io.ngram_token_ids,address<uint8_t>(p,Valid),
                        address<uint8_t>(p,EngramWork),rows,Barrier{});
        }
        // Otherwise the previous layer's FFN already ran this HC pre.
        if (first || l[Engram]) hc::pre(address<uint64_t>(l,HC1),trunk,x,work,rows,first,Barrier{});
        if (!Draft && (l[FeatureIndex] || l[SaveShared])) {
            if DG_IS_AIV {
                asc_vf_call<snapshot>(cce::dim3(wave),trunk,x,address<bfloat16_t>(p,Features),
                    address<bfloat16_t>(p,Shared),int(l[FeatureIndex])-1,bool(l[SaveShared]),
                    uint32_t(rows),vector_id());
            }
            Barrier{}();
        }
        attention<Draft,Batch*(Draft ? steps : width)>(p,l,io,x,y);
        hc::transition(address<uint64_t>(l,HC2),trunk,y,work,rows,Barrier{});
        moe::run_ffn<Draft>(address<uint64_t>(l,FFN),y,x,address<float>(p,FFNWork),rows,Barrier{});
        if (last || l[LayerWords+Engram]) {
            hc::post(address<uint64_t>(l,HC2),trunk,x,work,rows,Barrier{});
            if (last) hc::finish(address<uint64_t>(l,HC2),trunk,x,work,rows,Barrier{});
        } else {
            hc::transition(address<uint64_t>(l+LayerWords,HC1),trunk,x,work,rows,Barrier{});
        }
    }

    __aicore__ inline void project_main_cache(int rows) {
        BF temp=address<bfloat16_t>(p,Y), keys=address<bfloat16_t>(p,MainKeys);
        // X still contains the unnormalised target output. Keep all three KV
        // slices until the draft overwrites the unaccepted suffix.
        linear<3*hidden>(p,address<bfloat16_t>(p,Features),p,Project,temp,rows,hidden);
        norm(p,temp,address<bfloat16_t>(p,ProjectNorm),temp,rows);
        linear<hidden>(p,temp,p,MainKV,keys,rows,3*dim);
        for (int j=0;j<drafts;++j)
            store_keys(p,layers+(targets+j)*LayerWords,keys+j*dim,3*dim,rows,
                       io.positions,io.slot_mapping_store_swa);
    }

    template<bool Draft>
    __aicore__ inline void head(int rows) {
        BF temp=address<bfloat16_t>(p,Y);
        norm(p,address<bfloat16_t>(p,X),address<bfloat16_t>(p,Draft ? DraftNorm : TargetNorm),temp,rows);
        bf16_nt(temp,address<bfloat16_t>(p,Head),address<float>(p,Logits),rows,p[Vocab],hidden);
        Barrier{}();
        if constexpr (!Draft) {
            reduce<false>(p,rows,-1);
            reduce<true>(p,rows,-1);
        }
    }

    __aicore__ inline void verify_and_prepare(int batch) {
        if DG_IS_AIV {
            if (vector_id()==0) {
                DraftRows out{address<int32_t>(p,DraftIds),address<int32_t>(p,DraftPos),
                    address<int32_t>(p,DraftSlots),address<int32_t>(p,DraftIndices),
                    address<uint8_t>(p,DraftValid),address<uint8_t>(p,DraftForce)};
                asc_vf_call<verify_rows>(cce::dim3(wave),io,batch,address<int32_t>(p,Best),address<float>(p,Logp),
                    address<uint8_t>(p,Stopped),out,int(p[Window]),int(p[Ring]),int(p[Noise]));
            }
        }
        Barrier{}();
    }

    __aicore__ inline void markov(int j,int batch) {
        BF emb=address<bfloat16_t>(p,MarkovEmb);
        if DG_IS_AIV {
            asc_vf_call<markov_input>(cce::dim3(wave),address<bfloat16_t>(p,Markov1),emb,
                io.sampled_token_ids,io.predict_token_ids,batch,j,vector_id());
        }
        Barrier{}();
        bf16_nt(emb,address<bfloat16_t>(p,Markov2),address<float>(p,Corrections),batch,p[Vocab],markov_rank);
        Barrier{}();
        reduce<false>(p,batch,j);
        reduce<true>(p,batch,j);
        if DG_IS_AIV {
            asc_vf_call<save_draft>(cce::dim3(wave),io,address<bfloat16_t>(p,X),emb,
                address<bfloat16_t>(p,Confidence),address<int32_t>(p,Best),address<float>(p,Logp),
                address<float>(p,Logits),address<float>(p,Corrections),address<int32_t>(p,PoolIds),
                address<float>(p,PoolConf),address<float>(p,PoolLogp),address<uint8_t>(p,Stopped),
                int(p[PoolSlots]),int(p[Vocab]),real(p,InverseTemp0+j),batch,j,vector_id());
        }
        Barrier{}();
    }
};

template<int Batch>
__global__ __mix__(1,2) void dsv41_flash_omok(__gm__ const uint64_t* plan, Io io) {
    asc_init();
    Device<Batch> d{plan,plan+PlanWords,io};
    run_round<Batch>(d);
}

} // namespace deep_gemm::omok
