// c++ -std=c++20 -I deep_gemm/include tests/omok/test_round.cpp && ./a.out
#include <cassert>
#include <cstdio>
#include <deep_gemm/omok/round.hpp>
#include <deep_gemm/omok/choice.hpp>
using namespace deep_gemm::omok;

template<int B> struct Trace {
    int pc = 0;
    template<bool Draft> void embed(int n) {
        assert(n == (Draft ? 5 : 6)*B && pc == (Draft ? 44 : 0)); ++pc;
    }
    template<bool Draft> void layer(int i, int n) {
        assert(n == (Draft ? 5 : 6)*B && pc == i + (Draft ? 5 : 1)); ++pc;
    }
    void project_main_cache(int n) { assert(pc++ == 41 && n == 6*B); }
    template<bool Draft> void head(int n) {
        assert(n == (Draft ? 5 : 6)*B && pc == (Draft ? 48 : 42)); ++pc;
    }
    void verify_and_prepare(int n) { assert(pc++ == 43 && n == B); }
    void markov(int j, int n) { assert(pc++ == 49+j && n == B); }
};

template<int B> void check() {
    Trace<B> trace;
    run_round<B>(trace);
    assert(trace.pc == 54);
    constexpr int T=6*B, D=5*B, window=128, ring=256, pitch=192;
    int ids[T], pos[T], first[B], len[B], slots[T], stops[2*B], best[T];
    int sampled[B], verified[T], accepted[B], draft[D], dpos[D], dslots[D], indices[D*pitch];
    float logp[T], slp[B], vlp[T];
    uint8_t valid[T], force[T], dvalid[D], dforce[D];
    Io io{};
    io.input_ids=ids; io.positions=pos; io.first_token_positions=first; io.seqlens_q=len;
    io.valid_token_mask=valid; io.gate_force_random=force; io.slot_mapping_store_swa=slots;
    io.stop_token_ids=stops; io.sampled_token_ids=sampled; io.accepted_token_ids=verified;
    io.num_accepted_tokens=accepted; io.token_logprobs=slp; io.accepted_token_logprobs=vlp;
    DraftRows out{draft,dpos,dslots,indices,dvalid,dforce};
    for (int round=0; round<12; ++round) {
        for(int b=0;b<B;b++) {
            int r=6*b;
            first[b]=r; len[b]=6; stops[2*b]=stops[2*b+1]=-1;
            int start=(b%3==0 ? 0 : (b%3==1 ? 126 : 254)) + round;
            for (int i=0;i<6;i++) {
                int p=r+i;
                ids[p]=1000+p; best[p]=i==(b+round)%6 ? 42 : ids[p]+1;
                pos[p]=start+i; slots[p]=ring*b+pos[p]%ring;
                valid[p]=1; force[p]=!i && (b%2); verified[p]=-1; logp[p]=-p; vlp[p]=0;
            }
        }
        for(int b=0;b<B;b++) {
            int n=(b+round)%6, r=b*6;
            assert(!verify(io,b,B,best,logp));
            assert(accepted[b]==n && sampled[b]==42 && slp[b]==-r-n);
            for(int i=0;i<6;i++) {
                assert(verified[r+i]==(i<n ? ids[r+i+1] : -1));
                assert(vlp[r+i]==(i<n ? logp[r+i] : 0));
            }
            for (int j=0;j<5;j++) {
                int d=b*5+j, last=pos[r]+n;
                draft_row(io,out,d,B,window,ring,7);
                assert(draft[d]==(j?7:42) && dpos[d]==last+1+j && dvalid[d] && dforce[d]==(b%2));
                assert(dslots[d]==b*ring+(last+1+j)%ring);
                for (int k=0;k<pitch;k++) {
                    int p=last-127+k;
                    assert(indices[d*pitch+k]==(p<0 || k>=133 ? -1 : b*ring+p%ring));
                }
            }
        }
    }
    stops[1]=best[0]; assert(verify(io,0,B,best,logp)); assert(accepted[0]==0 && sampled[0]==best[0]);
    stops[1]=-1; len[0]=1; assert(!verify(io,0,B,best,logp) && accepted[0]==0);
    first[0]=-1; assert(!verify(io,0,B,best,logp) && sampled[0]==-1);
    draft_row(io,out,0,B,window,ring,7);
    assert(!dvalid[0] && !dforce[0] && dslots[0]==-1 && indices[0]==-1);
    assert(pool_row(0,B+1,0)==-1 && pool_row(B,B+1,4)==5*B+4 && pool_row(B+1,B+1,0)==-1);
    assert(wins(3,1,3,5) && !wins(3,5,3,1));
    printf("B=%d T=%d D=%d OK\n",B,T,D);
}
void reduction() {
    // Same 128-way partition as the device, including a tie across partitions.
    constexpr int vocab = 129280;
    Choice partial[parts]{};
    double sum = 0;
    for (int i=0; i<vocab; ++i) {
        float score = (i==37 || i==vocab-1) ? 1034.f : float(1000 + i%29);
        int part = i/32%parts;
        partial[part] = merge(partial[part], {score,1.f,i});
        sum += std::exp(double(score)-1034.);
    }
    Choice best{};
    for (int i=parts-1; i>=0; --i) best=merge(best,partial[i]);
    assert(best.id==37 && best.high==1034.f);
    assert(std::abs(std::log(best.sum)-std::log(sum))<1e-5);
}

int main() {reduction();check<1>();check<16>();check<17>();check<32>();check<48>();check<64>();}
