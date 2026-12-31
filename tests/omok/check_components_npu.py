"""Rebuild this checkout's extension first. Run from repo root.

python tests/omok/check_components_npu.py --compile
python tests/omok/check_components_npu.py --local
torchrun --standalone --nproc-per-node=8 tests/omok/check_components_npu.py
"""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import deep_gemm as dg
from deep_gemm import _C
from deep_gemm.omok_hc import pack_hc, scratch_bytes
from deep_gemm.omok_moe import pack_ffn
from deep_gemm.omok_paged_mqa import pack_paged_mqa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def compile_kernels():
    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, device="meta", dtype=dtype)
    saved = _C.get_dry_run()
    try:
        _C.set_dry_run(True)
        for draft, t in ((False, 96), (True, 80)):
            _C._omok_ffn(empty(20, dtype=torch.int64), empty(t, 5120), empty(t, 5120),
                         empty(t, 4, 384, dtype=torch.float32), draft, 2)
            _C._omok_hc_check(empty(24, dtype=torch.int64), empty(t, 4, 5120), empty(t, 5120),
                              empty(scratch_bytes(t), dtype=torch.uint8), draft)
        t = 96
        _C._omok_paged_check(empty(4, 16, dtype=torch.int64), empty(4, t, 2048, dtype=torch.uint8),
                             empty(4, t, 64, dtype=torch.int16), empty(4, t, 32),
                             empty(3, t, dtype=torch.int32), empty(t, 133, dtype=torch.int32),
                             empty(t, dtype=torch.uint8), empty(4, t, 512, dtype=torch.int32),
                             empty(t, 32768, dtype=torch.uint8))
    finally:
        _C.set_dry_run(saved)


def check_hc(rows):
    from test_mega_mhc import make_inputs, make_outputs, run_mega_mhc

    a, b = [make_inputs(rows, 5120, seed)[0] for seed in (102, 103)]

    def pack(d):
        norm = NS(weight=d["rmsnorm_weight"], variance_epsilon=d["rmsnorm_eps"], out_scale=d["rmsnorm_scale"])
        return pack_hc(NS(hc_attn_fn=d["fn"], hc_attn_scale=d["mix_scales"], hc_attn=d["mix_bases"],
                          hc_mult=4, hc_shifted=True, hc_sinkhorn_repeat=d["num_sinkhorn_iters"],
                          hc_post_mult_value=d["hc_post_scale"], hc_pre_eps=d["hc_pre_eps"],
                          hc_sinkhorn_eps=d["sinkhorn_eps"], hc_norm_eps=d["hc_norm_eps"], attn_layernorm=norm))

    packed = [pack(a), pack(b)]
    records = torch.cat([p.record for p in packed])
    seed = a["x"].clone()
    a["x"].zero_()
    a["residual"].copy_(seed[:, None, :].expand(-1, 4, -1))
    a["post_mix"].zero_()
    a["comb_res_mix"].copy_(torch.eye(4, dtype=torch.float32, device="npu").expand(rows, -1, -1))
    a["shifted_prev_mix"].zero_()
    a["shifted_prev_mix"][:, 0] = 1
    left = make_outputs(a, "col", "bf16")
    run_mega_mhc(a, left)
    b.update(x=left["y_bf16"], residual=left["new_residual"], post_mix=left["new_post_mix"],
             comb_res_mix=left["new_comb_res_mix"], shifted_prev_mix=left["new_prev_mix"])
    right = make_outputs(b, "col", "bf16")
    run_mega_mhc(b, right)
    ref = torch.einsum("tij,tih->tjh", right["new_comb_res_mix"], right["new_residual"].float())
    ref = (ref + right["new_post_mix"] * right["y_bf16"].float().unsqueeze(1)).bfloat16()
    merged = (ref.float() * right["new_prev_mix"]).sum(1).bfloat16()
    scratch = torch.empty(scratch_bytes(rows), device="npu", dtype=torch.uint8)
    for fused in (True, False):
        x, residual = seed.clone(), torch.empty_like(ref)
        scratch.fill_(0xff)
        _C._omok_hc_check(records, residual, x, scratch, fused)
        for got, expected in ((x, merged), (residual, ref)):
            error = ((got.float() - expected.float()).norm() / expected.float().norm()).item()
            if not error < 0.01:
                raise AssertionError(f"HC rows={rows} fused={fused} rel_l2={error}")


def check_paged(batch, stride):
    # Reversed page layout. Long rows have exactly 512 high-scoring positions
    # outside the first 2048 logical blocks. Short rows cover partial pages.
    t, cols, high = 6*batch, 133, 16384
    cfg = dict(block_size=128, compress_ratios=[2, 1, 1, 1], layer_index_module_map=list(range(4)),
               layer_index_k_map=[0, 1, 1, 1], layer_candidate_source_map={1: 1, 2: 1, 3: 1},
               candidate_source_cfg={1: dict(candidate_block_size=8, candidate_topk_blocks=2048,
                                             topk_block_score_reduce="max")})
    def cache(page, pitch):
        storage = torch.zeros((cols, pitch), dtype=torch.uint8, device="npu")
        storage[:, page*64:page*68] = 127
        if page == 128:
            # Logical pages 128..131 -> physical pages 4..1.
            storage[1:5, :page*64] = 0x22
        return storage[:, :page*68].view(cols, page, 1, 68)
    c1 = cache(128, stride)
    tensors = {f"cache.{i}.ica_cache": c1 for i in range(1, 4)}
    tensors["cache.0.ica_cache"] = cache(64, 4352)
    owners = [pack_paged_mqa(tensors, cfg, i, rows=t) for i in range(4)]
    records = torch.stack([o.record for o in owners])
    table = torch.arange(cols-1, -1, -1, device="cpu", dtype=torch.int32).repeat(t, 1)
    lengths = []
    for r in range(t):
        n = (0, 131, high+515)[(r//6) % 3]
        if n == 131:
            table[r] = table[r].roll(1)
        lengths.append(n)
    short = [min(320, n//2) for n in lengths]
    meta = torch.tensor([lengths, short, [r//6 for r in range(t)]], device="npu", dtype=torch.int32)
    valid = torch.tensor([int(n > 0) for n in lengths], device="npu", dtype=torch.uint8)
    q = torch.full((4, t, 2048), 0x22, dtype=torch.uint8, device="npu")
    sf = torch.full((4, t, 64), 0x7f7f, dtype=torch.int16, device="npu")
    weights = torch.ones((4, t, 32), dtype=torch.bfloat16, device="npu")
    out = torch.full((4, t, 512), -2, dtype=torch.int32, device="npu")
    work = torch.empty((t, 32768), dtype=torch.uint8, device="npu")
    _C._omok_paged_check(records, q, sf, weights, meta, table.npu(), valid, out, work)
    actual = out.cpu().sort(-1).values
    for i in range(4):
        size = 64 if i == 0 else 128
        for r, n in enumerate(short if i == 0 else lengths):
            ids = torch.arange(0, n, device="cpu") if n <= 512 else torch.arange(high, high+512, device="cpu")
            expected = torch.full((512,), -1, dtype=torch.int32, device="cpu")
            expected[:ids.numel()] = table[r, ids//size]*size + ids % size
            torch.testing.assert_close(actual[i, r], expected.sort().values)


def check_ffn(case, batch, draft):
    from test_mega_gate import make_inputs

    buf = case.buffer
    topk = buf.num_topk
    logical = buf.num_experts - 32
    rows = batch * (5 if draft else 6)
    args = make_inputs(rows, 5120, logical)
    x = args["x"]
    # Distinct inputs with stable scores under split-K accumulation.
    args["weight"].zero_()
    args["weight"][:, :32] = torch.randn((logical, 32), device="npu", dtype=x.dtype) * 0.1
    idx = torch.arange(rows, device="npu", dtype=torch.int32)
    valid, random = idx != rows-1, idx % 5 == 1
    def weight(pair):
        data = pair[0]
        data.sf = pair[1]
        return data
    mlp = NS(sym_buffer=buf, gate=NS(weight=args["weight"]), ep_rank=buf.group.rank(),
             num_topk=topk, num_logical_experts=logical, num_physical_experts=logical+32,
             scoring_func="sqrtsoftplus", e_score_correction_bias=args["bias"],
             routed_scaling_factor=1.5, swiglu_clamp_value=case.activation_clamp,
             gate_up_proj_weight=weight(case.transformed_l1_weights),
             down_proj_weight=weight(case.transformed_l2_weights),
             shared_gate_up_proj=NS(weight=weight(case.transformed_shared_l1_weights)),
             shared_down_proj=NS(weight=weight(case.transformed_shared_l2_weights)))
    stats = torch.zeros((logical+32)//8, dtype=torch.int32, device="npu")
    eplb = NS(logical_to_physical_map=args["to_physical_map"], logical_count=args["logical_count"],
              expert_count=stats)
    packed = pack_ffn(mlp, eplb, rows, draft=draft, valid_token_mask=valid, gate_force_random=random)
    ids, prob = buf.topk_idx[:rows], buf.topk_weights[:rows]
    dg.bf16_mega_gate(**args, num_topk=topk, use_shared_as_routed=False, num_shared_experts=0,
                      routed_scaling_factor=1.5, ep_rank=mlp.ep_rank, mask=valid,
                      force_random=random, out=(ids, prob))
    buf.prepare_fp4_fp8_inputs(x)
    payload = [a[:rows].view(torch.uint8) for a in (buf.x, buf.x_sf, buf.shared_l1_acts, buf.shared_l1_acts_sf)]
    ref_ids, ref_prob = ids.clone(), prob.clone()
    ref_payload = [p.clone() for p in payload]
    expected = case.run_fused(stats, out=torch.empty_like(x), low_latency=True)
    ref_count = stats.clone()
    torch.npu.synchronize()
    dist.barrier()
    stats.zero_()
    ids.fill_(-1)
    prob.zero_()
    for p in payload:
        p.zero_()
    out = torch.full_like(x, float("nan"))
    scratch = torch.empty((rows, 4, 384), dtype=torch.float32, device=x.device)
    _C._omok_ffn(packed.record, x, out, scratch, draft, 2)
    torch.npu.synchronize()
    torch.testing.assert_close(ids, ref_ids)
    torch.testing.assert_close(prob, ref_prob, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(stats, ref_count * 2)
    for actual, ref in zip(payload, ref_payload):
        torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(out.float(), expected.float(), rtol=0.02, atol=0.015625)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compile", action="store_true")
    group.add_argument("--local", action="store_true")
    args = parser.parse_args()
    # The JIT queries the current ACL device on first access, even in dry-run mode.
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(rank)
    dg.set_num_sms(32)
    if args.compile:
        compile_kernels()
        print("JIT compile only passed")
        return
    if not args.local:
        dist.init_process_group("hccl")
        if dist.get_world_size() != 8:
            raise RuntimeError("FFN parity requires 8 ranks")
    try:
        for batch in (16, 32, 48):
            check_hc(batch*6)
            check_hc(batch*5)
            check_paged(batch, 114048)
        check_paged(16, 8704)
        if not args.local:
            from test_mega_moe import MegaMoECase
            def case(experts, k, base=None):
                return MegaMoECase(dist.group.WORLD, 5120, 2304, experts, k, 4096, num_shared_experts=1,
                                   with_baseline=False, base=base, mma_type="fp4xfp4+fp4xfp4", shared_w8a8=True)
            target = case(416, 6)
            draft = case(160, 3, target.buffer)
            for batch in (16, 32, 48):
                check_ffn(target, batch, False)
                check_ffn(draft, batch, True)
            dist.barrier()
            draft.destroy()
            target.destroy()
        torch.npu.synchronize()
        print(f"OMOK component checks passed rank={rank} local_only={args.local}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
