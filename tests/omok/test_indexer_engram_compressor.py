"""Pure host descriptor tests, independent of torch_npu, JIT and the NPU extension."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


def load(name):
    root = Path(__file__).resolve().parents[2] / "deep_gemm"
    spec = importlib.util.spec_from_file_location(name, root / f"omok_{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


pack_engram = load("engram").pack_engram
pack_compressor = load("compressor").pack_compressor
pack_indexer = load("indexer").pack_indexer
pack_paged_mqa = load("paged_mqa").pack_paged_mqa


def fp8(n, k):
    return torch.empty((n, k), dtype=torch.float8_e4m3fn)


def prefix(i):
    return f"model.layers.{i}.self_attn."


def layout(ratio):
    return {
        "neox": False,
        "compressor_eps": 1e-6,
        "current_hidden_proj_layout": [("kv", ratio * 512)],
        "fuse_index_qw": True,
        "index_topk": 512,
        "index_k_eps": 1e-6,
    }


def configuration():
    return {
        "num_layers": 3,
        "block_size": 128,
        "hidden_size": 5120,
        "q_lora_rank": 1280,
        "compress_ratios": [1, 1, 2],
        "layer_kv_map": [0, 0, 2],
        "layer_index_module_map": [0, 1, 2],
        "layer_index_k_map": [0, 0, 2],
        "attention_layouts": [layout(1), layout(1), layout(2)],
    }


def pages(page, width, pad):
    return torch.empty((2, page * width + pad), dtype=torch.uint8)[:, : page * width].view(2, page, 1, width)


def index_weights(i, cache, store):
    p = prefix(i)
    t = {
        f"cache.{i}.ica_cache": cache,
        p + "index_q_proj.weight": fp8(4096, 1280),
        p + "index_q_proj.weight.sf": torch.empty((20, 4096), dtype=torch.int16).T,
        p + "index_w_proj.weight": torch.empty((32, 5120), dtype=torch.bfloat16),
        p + "rotary_emb.cos_sin_cache": torch.empty((256, 64)),
    }
    if store:
        t[p + "index_attn.index_k_module.linear.weight"] = torch.empty((128, 512), dtype=torch.bfloat16)
        t[p + "index_attn.index_k_module.norm.weight"] = torch.empty(128, dtype=torch.bfloat16)
    return t


class TestIndex(unittest.TestCase):
    @staticmethod
    def bind(t, c, i, rows=96):
        return pack_indexer(t, c, i, rows=rows, pack_paged_mqa=pack_paged_mqa)

    def test_source_consumer_and_physical_pages(self):
        c = configuration()
        cache = pages(128, 68, 32)
        t = index_weights(0, cache, True) | index_weights(1, cache, False)
        a, b = self.bind(t, c, 0), self.bind(t, c, 1)
        self.assertEqual(a.record.shape, (32,))
        self.assertEqual(a.record[2], 4096)
        self.assertEqual(a.record[6], t[prefix(0) + "index_attn.index_k_module.linear.weight"].data_ptr())
        self.assertEqual(b.record[6:10].tolist(), [0] * 4)
        self.assertEqual(b.record[10:15].tolist(), [cache.data_ptr(), 2, 128, cache.stride(0), 1])
        self.assertEqual(b.record[17], cache.data_ptr())
        self.assertEqual(b.record[20], cache.stride(0))
        self.assertEqual(a.scratch_bytes, 96 * 2240)
        t["cache.1.ica_cache"] = cache.clone()
        with self.assertRaisesRegex(ValueError, "source's ICA"):
            self.bind(t, c, 1)

    def test_c2_and_scale_layout(self):
        c = configuration()
        t = index_weights(2, pages(64, 68, 512), True)
        sf = prefix(2) + "index_q_proj.weight.sf"
        t[sf] = t[sf].contiguous()
        for b in (2, 4, 8, 16, 32, 64):
            pack = self.bind(t, c, 2, 6 * b)
            self.assertEqual(pack.record[2], 0)
            self.assertEqual(pack.record[12], 64)
            self.assertEqual(pack.scratch_bytes % 512, 0)
            self.assertGreaterEqual(pack.scratch_bytes, 6 * b * 2240)
        t[sf] = torch.empty((4096, 40), dtype=torch.int16)[:, ::2]
        with self.assertRaisesRegex(ValueError, "column-major"):
            self.bind(t, c, 2)

    def test_topk_reuse_and_candidate_owner(self):
        c = configuration()
        c.update(
            layer_candidate_source_map={0: 0, 1: 0},
            candidate_source_cfg={
                0: {"candidate_block_size": 8, "candidate_topk_blocks": 2048, "topk_block_score_reduce": "max"}
            },
        )
        t = index_weights(0, pages(128, 68, 0), True)
        p = self.bind(t, c, 0)
        self.assertEqual(p.record[16], 1)
        self.assertEqual(p.record[21], t["omok.paged.96.0.blocks"].data_ptr())
        c["layer_index_module_map"][1] = 0
        with self.assertRaisesRegex(ValueError, "module sources"):
            self.bind(t, c, 1)


class TestCompressor(unittest.TestCase):
    def test_shared_yoco_and_padded_ring(self):
        c = configuration()
        p = prefix(2)
        weight = torch.empty((1024, 5120), dtype=torch.bfloat16)
        ring = torch.empty((2, 8, 2, 512))[:, :7]
        t = {
            p + "shared_hidden_kv_proj.weight": weight,
            p + "PackedWkv.norm.weight": torch.empty(512, dtype=torch.bfloat16),
            p + "rotary_emb.cos_sin_cache": torch.empty((256, 64)),
            "cache.2.ca_state": ring,
            "cache.2.ca_cache": pages(64, 288, 64),
        }
        packed = pack_compressor(t, c, 2, rows=96)
        self.assertEqual(packed.record[:2].tolist(), [weight[512:].data_ptr(), weight.data_ptr()])
        self.assertEqual(packed.record[8:12].tolist(), [64 * 288 + 64, 2, 7, 8192])
        self.assertEqual(packed.record[-2:].tolist(), [2, 288])
        self.assertGreaterEqual(packed.scratch_bytes, 96 * 5120 + 16 * 8)
        t["cache.2.ca_state"] = ring[:, :6]
        with self.assertRaisesRegex(ValueError, "ring"):
            pack_compressor(t, c, 2, rows=96)

    def test_current_c1_and_packed_views(self):
        c = configuration()
        p = prefix(0)
        t = {
            p + "current_hidden_proj.weight": torch.empty((544, 5120), dtype=torch.bfloat16),
            p + "PackedWkv.norm.weight": torch.empty(512, dtype=torch.bfloat16),
            p + "rotary_emb.cos_sin_cache": torch.empty((256, 64)),
            "cache.0.ca_cache": pages(128, 528, 64),
        }
        packed = pack_compressor(t, c, 0, rows=12)
        self.assertEqual(packed.record[0], t[p + "current_hidden_proj.weight"].data_ptr())
        self.assertEqual(packed.record[1], 0)
        self.assertEqual(packed.record[5], 0)
        with self.assertRaisesRegex(ValueError, "KV source"):
            pack_compressor(t, c, 1, rows=96)


class TestEngram(unittest.TestCase):
    def setUp(self):
        layers = [
            {
                "layer_id": i,
                "hidden": 256,
                "entries_per_token": 24,
                "max_ngram": 4,
                "local_entries": 64 + i,
                "eps": 1e-6,
                "clamp": 1e-6,
            }
            for i in (2, 7)
        ]
        self.config = {"world_size": 8, "hc_mult": 4, "hidden_size": 5120, "engram_layers": layers}
        self.t = {
            "engram.peer_addresses": torch.ones((8, 2), dtype=torch.int64),
            "engram.multipliers": torch.ones((2, 4), dtype=torch.int64),
            "engram.vocab_sizes": torch.full((2, 3, 8), 7, dtype=torch.int32),
            "engram.head_offsets": torch.arange(24, dtype=torch.int32).repeat(2, 1) * 7,
            "engram.force_lb_ngram_ids": torch.zeros((96, 4), dtype=torch.int32),
            "model.layers.7.engram.weight_fused": torch.empty((4, 5120)),
            "model.layers.7.engram.fused_kv_projection.weight": fp8(25600, 6144),
            "model.layers.7.engram.fused_kv_projection.weight.sf": torch.empty((96, 25600), dtype=torch.int16).T,
        }

    def test_second_shard_offsets_and_forced_ids(self):
        p = pack_engram(self.t, self.config, 7, rows=96)
        self.assertEqual(p.record.shape, (16,))
        self.assertEqual(p.record[1], self.t["engram.multipliers"][1].data_ptr())
        self.assertEqual(p.record[7], self.t["engram.force_lb_ngram_ids"].data_ptr())
        self.assertEqual(p.record[8:12].tolist(), [66, 71, 4, 8])
        self.assertEqual(p.record[14:].tolist(), [96 * 6144, 96 * (6144 + 192)])
        self.assertGreaterEqual(p.scratch_bytes, 96 * (6144 + 192 + 51200))

    def test_invalid_hash_or_capacity(self):
        with self.assertRaisesRegex(ValueError, "forced-routing"):
            pack_engram(self.t, self.config, 7, rows=192)
        self.t["engram.head_offsets"][1, -1] = 8 * 71
        with self.assertRaisesRegex(ValueError, "hash range"):
            pack_engram(self.t, self.config, 7, rows=96)


if __name__ == "__main__":
    unittest.main()
