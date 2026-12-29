"""Run with python tests/omok/test_components_host.py. No torch or CANN dependency."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[2] / "deep_gemm"


def load(name):
    spec = importlib.util.spec_from_file_location("_component_test." + name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


moe = load("omok_moe")
hc = load("omok_hc")
paged = load("omok_paged_mqa")


def replica_map(draft):
    n = 128 if draft else 384
    slots = [[] for _ in range(n)]
    for p in range(n + 32):
        slots[p % n].append(p)
    return [s + [-1] * (33 - len(s)) for s in slots], list(map(len, slots))


class Tensor:
    def __init__(self, shape, *, dtype, device, stride=None, values=None):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.ndim, self.values, self._stride = len(shape), values, stride

    def stride(self, dim=None):
        return self._stride if dim is None else self._stride[dim]

    def is_contiguous(self):
        return self._stride is None

    def data_ptr(self):
        return getattr(self, "address", id(self))

    def tolist(self):
        return self.values

    def item(self):
        return self.values


class Components(unittest.TestCase):
    def setUp(self):
        self.dev = NS(type="npu")
        self.cfg = dict(block_size=128, compress_ratios=[2, 1, 1, 1, 1, 1],
                        layer_index_module_map=[0, 1, 1, 3, 4, 5], layer_index_k_map=[0, 1, 1, 1, 1, 5],
                        layer_candidate_source_map={i: 1 for i in range(1, 6)},
                        candidate_source_cfg={1: dict(candidate_topk_blocks=2048, candidate_block_size=8,
                                                      topk_block_score_reduce="max")})
        self.tensors = {}
        for i, ratio in enumerate(self.cfg["compress_ratios"]):
            self.tensors[f"cache.{i}.ica_cache"] = self.tensors.get(
                f"cache.{self.cfg['layer_index_k_map'][i]}.ica_cache",
                Tensor((1024, 128 // ratio, 1, 68), dtype="u8", device=self.dev,
                       stride=(114048, 68, 68, 1)))
        # Test address identity and offset wiring without allocating real HBM.
        torch = NS(empty=Tensor, tensor=lambda x, **kw: Tensor((len(x),) if isinstance(x, list) else (), values=x, **kw),
                   float8_e4m3fn="fp8", int16="i16", int8="i8", bool="bool",
                   int64="i64", int32="i32", uint8="u8", float32="f32", bfloat16="bf16")
        ext = NS(_omok_ffn_layout=lambda draft: (192 if draft else 128, 256, 1024),
                 _omok_paged_layout=lambda rows: (512, 1024, 1536, 2048, 2560))
        for key, value in (("torch", torch), ("_component_test", NS(_C=ext))):
            if key in sys.modules:
                self.addCleanup(sys.modules.__setitem__, key, sys.modules[key])
            else:
                self.addCleanup(sys.modules.pop, key)
            sys.modules[key] = value

    def test_target_draft_sizes(self):
        for b in (1, 7, 16, 32, 48, 64):
            for draft in (False, True):
                rows = (5 if draft else 6) * b
                moe._check_rows(rows, draft)
                self.assertEqual(hc.scratch_bytes(rows), ((rows + 63) // 64) * 65536)
        for m in (-6, 0, 97, 4098):
            with self.assertRaises(ValueError):
                moe._check_rows(m, False)
        for m in (0, 385):
            with self.assertRaises(ValueError):
                hc.scratch_bytes(m)

    def test_runtime_expert_map(self):
        for draft in (False, True):
            slots, counts = replica_map(draft)
            self.assertEqual(sum(n == 2 for n in counts), 32)
            moe.check_mapping(slots, counts, draft)
            slots[0][0], slots[-1][0] = slots[-1][0], slots[0][0]
            moe.check_mapping(slots, counts, draft)
            slots[0][1] = slots[-1][0]
            with self.assertRaises(ValueError):
                moe.check_mapping(slots, counts, draft)
            slots, counts = replica_map(draft)
            counts[0] = 1
            with self.assertRaises(ValueError):
                moe.check_mapping(slots, counts, draft)

    def test_ffn_binding_and_arena(self):
        def tensor(shape, dtype, values=None):
            return Tensor(shape, dtype=dtype, device=self.dev, values=values)

        for draft in (False, True):
            rows, n, k = (80, 128, 3) if draft else (96, 384, 6)
            local = (n + 32)//8
            def weight(blocks, hidden, shared=False):
                prefix = () if shared else (local,)
                w = tensor(prefix + (blocks, 256, hidden if shared else hidden//2), "fp8" if shared else "i8")
                w.sf = tensor(prefix + (blocks, hidden//64, 256), "i16")
                return w

            arena = tensor((1024,), "i8")
            arena.nbytes = 1024
            sym = NS(buffer=arena, handle=NS(buffer_offsets=tensor((8,), "i64")),
                     group=NS(rank=lambda: 3, size=lambda: 8), num_experts=n+32, num_topk=k, num_shared_experts=1,
                     hidden=5120, intermediate_hidden=2304, num_max_tokens_per_rank=4096, mma_type="fp4xfp4+fp4xfp4",
                     shared_w8a8=True, m2_projected=False, activation="swiglu",
                     topk_idx=tensor((4096, k), "i64"), topk_weights=tensor((4096, k), "f32"))
            sym.topk_idx.address = arena.data_ptr() + (192 if draft else 128)
            sym.topk_weights.address = arena.data_ptr() + 256
            layer = NS(sym_buffer=sym, ep_rank=3, scoring_func="sqrtsoftplus", num_logical_experts=n,
                       num_physical_experts=n+32, num_topk=k, routed_scaling_factor=1.5, swiglu_clamp_value=7.,
                       gate=NS(weight=tensor((n, 5120), "bf16")), e_score_correction_bias=tensor((n,), "f32"),
                       gate_up_proj_weight=weight(18, 5120), down_proj_weight=weight(20, 2304),
                       shared_gate_up_proj=NS(weight=weight(18, 5120, True)),
                       shared_down_proj=NS(weight=weight(20, 2304, True)))
            slots, counts = replica_map(draft)
            state = NS(logical_to_physical_map=tensor((n, 33), "i32", slots),
                       logical_count=tensor((n,), "i32", counts), expert_count=tensor((local,), "i32"))
            masks = dict(valid_token_mask=tensor((rows,), "bool"), gate_force_random=tensor((rows,), "bool"))
            record = moe.pack_ffn(layer, state, rows, draft=draft, **masks).record
            self.assertEqual(record.shape, (20,))
            self.assertEqual(record.values[10:12], [v.data_ptr() for v in masks.values()])
            self.assertEqual(record.values[14:18], [state.expert_count.data_ptr(), arena.data_ptr(),
                                                    sym.handle.buffer_offsets.data_ptr(), 3])
            sym.topk_idx.address += 32
            with self.assertRaisesRegex(ValueError, "Target buffer"):
                moe.pack_ffn(layer, state, rows, draft=draft, **masks)

    def test_hc_binding(self):
        t = lambda shape, dtype="f32": Tensor(shape, dtype=dtype, device=self.dev)
        norm = NS(weight=t((5120,), "bf16"), variance_epsilon=1e-5, out_scale=1.)
        layer = NS(hc_shifted=True, hc_mult=4, hc_sinkhorn_repeat=20, hc_norm_eps=1e-5, hc_pre_eps=1e-4,
                   hc_post_mult_value=2., hc_sinkhorn_eps=1e-6, ffn_layernorm=norm,
                   hc_ffn_fn=t((24, 20480)), hc_ffn_scale=t((3,)), hc_ffn=t((24,)))
        packed = hc.pack_hc(layer, ffn=True)
        self.assertEqual(packed.record.shape, (12,))
        self.assertEqual(packed.record.values[:4], [t.data_ptr() for t in packed.owners])
        self.assertEqual(packed.record.values[8], 20)
        layer.hc_shifted = False
        with self.assertRaises(ValueError):
            hc.pack_hc(layer, ffn=True)

    def test_candidate_ownership(self):
        for rows in (96, 192, 288):
            out = [paged.pack_paged_mqa(self.tensors, self.cfg, i, rows=rows) for i in (0, 1, 3, 4, 5)]
            a, b, c, d, e = [o.record.values for o in out]
            self.assertEqual([len(o.record.values) for o in out], [16]*5)
            self.assertEqual([r[0] for r in (a, b, c, d, e)], [0, 1, 2, 3, 2])
            self.assertEqual([o.scratch_bytes for o in out], [0, 0] + [rows * 32768]*3)
            self.assertEqual([r[3] for r in (a, b, c)], [64, 128, 128])
            self.assertTrue(b[5] == c[5] == d[5] == e[5] != 0)
            self.assertEqual(c[6:11], d[6:11])
            self.assertEqual([x - c[6] for x in c[6:11]], [0, 512, 1024, 1536, 2048])
            self.assertNotEqual(c[6], e[6])

    def test_invalid_source_or_alias(self):
        with self.assertRaises(ValueError):
            paged.pack_paged_mqa(self.tensors, self.cfg, 2, rows=96)
        self.tensors["cache.4.ica_cache"] = self.tensors["cache.5.ica_cache"]
        with self.assertRaises(ValueError):
            paged.pack_paged_mqa(self.tensors, self.cfg, 4, rows=96)
        self.cfg["candidate_source_cfg"][1]["topk_block_score_reduce"] = "mean"
        with self.assertRaises(ValueError):
            paged.pack_paged_mqa(self.tensors, self.cfg, 1, rows=96)


if __name__ == "__main__":
    unittest.main()
