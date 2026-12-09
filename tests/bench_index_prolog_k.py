"""Measure the five index-K stages, the original DeepInfer path and the fused DeepGEMM kernel on Ascend."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


TARGET_SPEEDUP = 2.0


def make_case(torch, deep_gemm, args, tokens):
    from deepinfer import PLATFORM
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import FP4_INDEX_KV_FORMAT
    from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
        CastArgs, ContiguousOutArgs, KVCacheOutArgs, NormArgs, RopeArgs,
        fused_norm_rope_cast_store_kvcache as transform,
    )

    generator = torch.Generator().manual_seed(args.seed + tokens)
    device = torch.device('npu', args.device)
    hidden, block = args.hidden, args.block_size
    pages = (tokens + block - 1) // block + 2
    pitch = ((block * 68 + 31) // 32) * 32 + 96
    offset = 64
    layout = args.slots if args.slots != 'auto' else ('scatter' if tokens <= 96 else 'paged')
    rows = torch.arange(tokens)
    if layout == 'scatter':
        physical = torch.randperm(pages * block, generator=generator)[:tokens]
    else:
        physical = torch.randperm(pages, generator=generator)[rows // block] * block + rows % block
    if args.padding_every:
        physical[args.padding_every - 1::args.padding_every] = -1
    valid = rows[physical >= 0]
    valid_slots = physical[valid]

    def integers(shape):
        return torch.randint(-2, 3, shape, generator=generator).to(device=device, dtype=torch.bfloat16)

    x = integers((tokens, hidden))
    wk = integers((128, hidden))
    gamma = torch.randn(128, generator=generator).to(device=device, dtype=torch.bfloat16)
    # Dyadic dot products and quadrant rotations allow byte-for-byte comparison.
    quadrant = torch.randint(4, (4096, 32), generator=generator)
    trig = torch.cat((torch.tensor([1., 0., -1., 0.])[quadrant],
                      torch.tensor([0., 1., 0., -1.])[quadrant]), -1).to(device)
    positions = torch.randint(len(trig), (tokens,), dtype=torch.int32, generator=generator).to(device)
    slots = physical.to(device=device, dtype=torch.int32)
    eps = 1e-6
    initial = torch.randint(256, (offset + pages * pitch + 64,), dtype=torch.uint8, generator=generator)
    backing = initial.to(device)
    cache = backing.as_strided((pages, block, 1, 68), (pitch, 68, 68, 1), offset)
    proj = torch.empty((tokens, 128), device=device, dtype=torch.bfloat16)
    normed = torch.empty_like(proj)
    rotated = torch.empty_like(proj)
    packed = torch.empty((tokens, 64), device=device, dtype=torch.int8)
    scales = torch.empty((tokens, 4 // PLATFORM.fp8_sf_type.itemsize), device=device, dtype=PLATFORM.fp8_sf_type)
    norm_args = NormArgs(gamma, eps)
    rope_args = RopeArgs(positions, trig, 64, args.neox, offset=64)
    cast = CastArgs.from_cache_format(FP4_INDEX_KV_FORMAT)
    quant_out = ContiguousOutArgs(packed, scales)
    cache_out = KVCacheOutArgs(cache, slots, layout=FP4_INDEX_KV_FORMAT)

    # Prepare addresses once to give the standalone scatter a cheap, fixed-shape
    # replay, even with padding. Both scatters copy whole int32 words.
    base = offset + (valid_slots // block) * pitch
    within = valid_slots % block
    data_dst = (((base + within * 64) // 4)[:, None] + torch.arange(16)).flatten().to(device)
    sf_dst = ((base + block * 64 + within * 4) // 4).to(device)
    valid_rows = valid.to(device) if valid.numel() != tokens else None
    dest = backing.view(torch.int32)
    data_words = packed.view(torch.int32)
    sf_words = scales.view(torch.int32).flatten()

    def kproj():
        deep_gemm.bf16_gemm_nt(x, wk, proj)

    def rmsnorm():
        transform(proj, norm_args=norm_args, out_args=normed)

    def rope():
        transform(normed, rope_args=rope_args, out_args=rotated)

    def quantize():
        transform(rotated, cast_args=cast, out_args=quant_out)

    def store():
        data, sf = data_words, sf_words
        if valid_rows is not None:
            data = data.index_select(0, valid_rows)
            sf = sf.index_select(0, valid_rows)
        dest.index_copy_(0, data_dst, data.flatten())
        dest.index_copy_(0, sf_dst, sf)

    def small_ops():
        kproj()
        rmsnorm()
        rope()
        quantize()
        store()

    def before():
        kproj()
        transform(proj, norm_args, rope_args, cast, cache_out)

    def fused():
        deep_gemm.index_prolog_k(x, wk, gamma, positions, trig, slots, cache, eps=eps, is_neox=args.neox)

    calls = dict(kproj=kproj, rmsnorm=rmsnorm, rope=rope, quant=quantize, store=store,
                 small_ops=small_ops, deepinfer_before=before, fused=fused)
    return calls, initial, backing, layout, valid.numel()


def capture(torch, fn, repetitions):
    fn()  # Compile and initialize before capture.
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(repetitions):
            fn()
    return graph


def summarize(samples):
    times = {name: median(values) for name, values in samples.items()}
    if any(not math.isfinite(v) or v <= 0 for values in samples.values() for v in values):
        raise RuntimeError('invalid NPU event sample')
    speedup = times['small_ops'] / times['fused']
    return dict(median_us=times, samples_us=samples, small_ops_speedup=speedup,
                deepinfer_speedup=times['deepinfer_before'] / times['fused'], passed=speedup >= TARGET_SPEEDUP)


def benchmark(torch, deep_gemm, args, tokens):
    calls, initial, backing, layout, valid = make_case(torch, deep_gemm, args, tokens)
    backing.copy_(initial)
    calls['deepinfer_before']()
    reference = backing.cpu()
    if torch.equal(reference, initial):
        raise AssertionError('original DeepInfer path did not update any cache bytes')
    graphs = {name: capture(torch, fn, args.repetitions) for name, fn in calls.items()}
    # Verify the captured calls, including the guard bytes and unused slots.
    for name in ('small_ops', 'deepinfer_before', 'fused'):
        backing.copy_(initial)
        graphs[name].replay()
        torch.testing.assert_close(backing.cpu(), reference, rtol=0, atol=0, msg=f'cache mismatch after {name}')
    for _ in range(args.warmup):
        for graph in graphs.values():
            graph.replay()
    torch.npu.synchronize()

    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    names = list(calls)
    samples = {name: [] for name in names}
    for r in range(args.rounds):
        # Rotate the measurement order. Each graph contains complete dependent calls.
        k = r % len(names)
        for name in names[k:] + names[:k]:
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / args.repetitions)
    return dict(tokens=tokens, valid=valid, slot_layout=layout, **summarize(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, nargs='+', default=[1, 16, 96, 1536, 4096])
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--block-size', type=int, default=64)
    parser.add_argument('--slots', choices=('auto', 'scatter', 'paged'), default='auto')
    parser.add_argument('--padding-every', type=int, default=0, help='skip every Nth input row; 0 stores all rows')
    parser.add_argument('--neox', action='store_true')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=935)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=11)
    parser.add_argument('--repetitions', type=int, default=16)
    parser.add_argument('--output', type=Path, help='write per-round device samples and acceptance results as JSON')
    args = parser.parse_args()
    if min(args.tokens) < 1 or args.hidden < 16 or args.hidden % 16 or args.block_size < 1:
        parser.error('require positive tokens and block size, and positive 16-aligned hidden size')
    if args.warmup < 1 or args.rounds < 3 or args.repetitions < 1 or args.padding_every == 1 or args.padding_every < 0:
        parser.error('require warmup >= 1, rounds >= 3, repetitions >= 1 and padding-every of 0 or >= 2')

    import torch
    import torch_npu
    from deepinfer import PLATFORM
    if not PLATFORM.is_npu or not torch.npu.is_available():
        raise RuntimeError('requires DeepInfer configured for an Ascend NPU')
    import deep_gemm
    torch.npu.set_device(args.device)
    report = dict(target_speedup=TARGET_SPEEDUP, metric='NPU graph elapsed microseconds per call, median',
                  device=torch.npu.get_device_name(args.device), torch=torch.__version__, torch_npu=torch_npu.__version__,
                  deep_gemm=deep_gemm.__file__, config={k: v for k, v in vars(args).items() if k != 'output'}, cases=[])
    print('T   valid   kproj_us   rmsnorm_us   rope_us   quant_us   store_us   small_ops_us   '
          'deepinfer_before_us   fused_us   small/fused   before/fused   2x')
    with torch.inference_mode():
        for tokens in args.tokens:
            row = benchmark(torch, deep_gemm, args, tokens)
            report['cases'].append(row)
            timings = '   '.join(f'{us:.3f}' for us in row['median_us'].values())
            print(f'{tokens}   {row["valid"]}   {timings}   {row["small_ops_speedup"]:.3f}x   '
                  f'{row["deepinfer_speedup"]:.3f}x   {"PASS" if row["passed"] else "FAIL"}', flush=True)
    report['passed'] = all(row['passed'] for row in report['cases'])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
