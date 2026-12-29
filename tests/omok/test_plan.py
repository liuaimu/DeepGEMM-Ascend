"""CPU-only contract tests for the single-launch OMOK plan. No NPU extension import."""

import re
import sys
import types
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
PKG = "_omok_host_only"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "deep_gemm")]
sys.modules[PKG] = package
omok = import_module(PKG + ".omok")


def configuration():
    layouts = [
        {
            "use_swa": True,
            "permuted": True,
            "neox": False,
            "is_sparse": False,
            "index_topk": 0,
            "use_q_b_norm": True,
            "yoco_swa_share_hidden": False,
        }
        for _ in range(43)
    ]
    for i in (2, 3, 4, 20, 24):
        layouts[i].update(is_sparse=True, index_topk=512)
    kv, index, keys = [list(range(43)) for _ in range(3)]
    kv[3] = kv[4] = keys[3] = keys[4] = index[3] = 2
    return {
        "world_size": 8,
        "draft_tokens": 5,
        "num_layers": 40,
        "num_draft_layers": 3,
        "hidden_size": 5120,
        "num_heads": 64,
        "hc_mult": 4,
        "hc_shifted": True,
        "q_lora_rank": 1280,
        "head_dim": 512,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "markov_rank": 256,
        "vocab_size": 129280,
        "block_size": 128,
        "noise_token_id": 123,
        "confidence_temperature": (1.0,) * 5,
        "window_size": 128,
        "swa_block_size": 256,
        "draft_target_layer_ids": [37, 38, 39],
        "n_prefill_layer": 20,
        "rms_norm_eps": 1e-6,
        "attention_layouts": layouts,
        "layer_kv_map": kv,
        "layer_index_module_map": index,
        "layer_index_k_map": keys,
        "engram_layers": [{"layer_id": 1, "max_ngram": 4}],
        "compress_ratios": [2 if i in (2, 3, 4) else int(i in (20, 24)) for i in range(40)],
        "engram_scratch_bytes": 8192,
        "compressor_scratch_bytes": 2048 * 1024,
        "indexer_scratch_bytes": 32768,
    }


class View:
    """A tensor *layout* only. Never dereference a synthetic address."""

    device = torch.device("cpu")

    def __init__(self, shape, dtype, stride=None):
        self.shape, self.ndim, self.dtype, self._stride = shape, len(shape), dtype, stride
        self.addr = id(self) * 16

    def numel(self):
        return omok.math.prod(self.shape)

    def size(self, i):
        return self.shape[i]

    def stride(self, i=None):
        return self._stride if i is None else self._stride[i]

    def is_contiguous(self):
        return self._stride is None

    def data_ptr(self):
        return self.addr


def weights(b, c):
    x = {}

    def put(name, *shape, dtype=torch.bfloat16, stride=None):
        x[name] = View(shape, dtype, stride)

    def matrix(name, *shape):
        put(name, *shape, dtype=torch.float8_e4m3fn)
        n, k = shape[-2:]
        put(
            name + ".sf",
            *shape[:-1],
            k // 64,
            dtype=torch.int16,
            stride=(1, n) if len(shape) == 2 else (n * (k // 64), 1, n),
        )

    h, v = 5120, 129280
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        put(name, v, h)
    for name in ("model.output_norm", "MTP_module.post_norm", "MTP_module.projection_norm"):
        put(name + ".weight", h)
    for layer in ("markov_w1", "markov_w2"):
        put(f"MTP_module.{layer}.weight", v, 256)
    put("MTP_module.confidence_head.proj.weight", 1, h + 256)
    matrix("MTP_module.projection.weight", h, h * 3)
    matrix("MTP_module.main_kv_proj.weight", 1536, h)
    pool = "MTP_module.mtp_info_pool."
    put(pool + "token_ids", (b + 1) * 5, dtype=torch.int32)
    put(pool + "confidence", (b + 1) * 5, dtype=torch.float32)
    put(pool + "logprobs", (b + 1) * 5, v, dtype=torch.float32)
    for phase, rows in (("target", 6 * b), ("draft", 5 * b)):
        for k in ("valid_token_mask", "gate_force_random"):
            put(phase + "." + k, rows, dtype=torch.bool)
    for i in range(43):
        draft = i >= 40
        prefix = (f"MTP_module.layers.{i - 40}" if draft else f"model.layers.{i}") + ".self_attn."
        put(prefix + "q_a_norm.weight", 1280)
        put(prefix + ("kv_norm.weight" if draft else "kv_swa_norm.weight"), 512)
        put(prefix + "rotary_emb.cos_sin_cache", 131072, 64, dtype=torch.float32)
        put(prefix + "attn_sink_params", 64, dtype=torch.float32)
        matrix(prefix + ("q_a_kv_proj.weight" if draft else "q_a_kv_swa_proj.weight"), 1792, h)
        matrix(prefix + "q_b_proj.weight", 32768, 1280)
        matrix(prefix + "wv_weight", 8, 1024, 4096)
        matrix(prefix + "out_proj.weight", h, 8192)
        put(f"cache.{i}.swa_cache", b, 256, 1, 528, dtype=torch.uint8, stride=(140000, 528, 528, 1))
        for kind in ("attn", "ffn"):
            put(f"hc.{i}.{kind}", 12, dtype=torch.int64)
        put(f"ffn.{i}.record", 20, dtype=torch.int64)
        if i == 1:
            put("engram.1.record", 16, dtype=torch.int64)
        if c["attention_layouts"][i]["is_sparse"]:
            if c["layer_kv_map"][i] == i:
                put(f"compressor.{i}.record", 16, dtype=torch.int64)
                page = 128 // c["compress_ratios"][i]
                put(f"cache.{i}.ca_cache", 32, page, 1, 288, dtype=torch.uint8, stride=(50000, 288, 288, 1))
            if c["layer_index_module_map"][i] == i:
                put(f"indexer.{i}.record", 32, dtype=torch.int64)
    return x


def round_tensors(b):
    t = 6 * b
    rows = {}
    for key in omok.FIELDS:
        if key.startswith("kv_ca_index_offset_len"):
            continue
        dtype = torch.int32
        if key in ("valid_token_mask", "gate_force_random"):
            dtype = torch.bool
        if "logprobs" in key or key == "confidence_rates":
            dtype = torch.float32
        shapes = {
            "first_token_positions": (b,),
            "seqlens_q": (b,),
            "mtp_info_write_slots": (b,),
            "stop_token_ids": (b, 2),
            "block_tables": (t, 1024),
            "ngram_token_ids": (t, 4),
            "kv_swa_index_offset_len": (t, 2),
            "sampled_token_ids": (b,),
            "num_accepted_tokens": (b,),
            "predict_token_ids": (b, 5),
            "confidence_rates": (b, 5),
            "token_logprobs": (b,),
        }
        rows[key] = torch.empty(shapes.get(key, (t,)), dtype=dtype)
    return rows, {k: rows.pop(k) for k in omok.OUTPUTS}


class OmokPlanTest(unittest.TestCase):
    def test_table_abi(self):
        source = ROOT / "deep_gemm/include/deep_gemm/omok"
        layout = (source / "layout.hpp").read_text()
        for name, fields in (("Plan", omok.PLAN), ("Layer", omok.LAYER)):
            values = layout.split("enum " + name + "Slot {")[1].split(name + "Words")[0]
            self.assertEqual(re.findall(r"\w+", values), list(fields))
        self.assertEqual(
            re.findall(r"__gm__ \w+\* (\w+);", (source / "io.hpp").read_text()),
            [key.replace(".", "") for key in omok.FIELDS],
        )
        api = (ROOT / "csrc/apis/omok.hpp").read_text()
        self.assertEqual(
            re.findall(r"ptr\(\d+, torch::\w+\)\), // (\w+)", api), [key.replace(".", "") for key in omok.FIELDS]
        )
        self.assertEqual(api.count("jit->launch("), 1)

    def test_descriptor_and_liveness(self):
        for b in (1, 16, 17, 32, 48, 64):
            with self.subTest(batch=b):
                cfg = configuration()
                self.assertEqual(omok._geometry(7, b, cfg), (6 * b, 5 * b))
                size, offsets = omok.workspace(b, cfg)
                self.assertEqual(len(set(offsets.values())), len(offsets))
                self.assertTrue(all(x % 512 == 0 and x < size for x in offsets.values()))
                tensors = weights(b, cfg)
                arena = View((size,), torch.uint8)
                words = omok._pack(tensors, cfg, b, arena.device, arena, offsets)
                self.assertEqual(len(words), len(omok.PLAN) + 43 * len(omok.LAYER))

                def field(i, name, words=words):
                    return words[len(omok.PLAN) + i * len(omok.LAYER) + omok.LAYER.index(name)]

                self.assertEqual(field(2, "Indices"), field(3, "Indices"))
                self.assertNotEqual(field(2, "Indices"), field(4, "Indices"))
                self.assertEqual(field(2, "SourceKV"), field(2, "PreRope"))
                self.assertNotEqual(field(2, "PreRope"), field(20, "PreRope"))
                self.assertEqual(field(3, "CA"), field(2, "CA"))
                self.assertEqual(field(2, "CAPageStride"), 50000)
                self.assertEqual(field(42, "PageStride"), 140000)
                self.assertEqual([field(i, "FeatureIndex") for i in range(37, 40)], [1, 2, 3])
                self.assertEqual(field(42, "FFN"), tensors["ffn.42.record"].data_ptr())
                self.assertEqual(field(40, "CA"), 0)

    def test_only_one_host_submission_per_bucket(self):
        for b in (16, 32, 48):
            with self.subTest(batch=b):
                cfg = configuration()
                inputs, outputs = round_tensors(b)
                plan = omok.Plan(b, 0, cfg, {}, torch.empty(1), None, "", "")
                mock = Mock()
                with patch.object(package, "_C", mock, create=True):
                    plan.launch(inputs=inputs, outputs=outputs)
                mock._dsv41_flash_omok.assert_called_once()
                args = mock._dsv41_flash_omok.call_args.args
                self.assertEqual(args[2], b)
                self.assertIs(args[1][11], inputs["block_tables"])
                self.assertIs(args[1][-1], outputs["confidence_rates"])

    def test_reject_before_submit(self):
        cfg = configuration()
        for b in (0, 65, True, 1.5):
            with self.assertRaises(ValueError):
                omok._geometry(0, b, cfg)
        x = weights(16, cfg)
        size, offsets = omok.workspace(16, cfg)
        arena = View((size,), torch.uint8)
        x["model.layers.1.self_attn.q_b_proj.weight.sf"]._stride = (20, 1)
        with self.assertRaisesRegex(ValueError, "q_b_proj"):
            omok._pack(x, cfg, 16, arena.device, arena, offsets)
        inputs, outputs = round_tensors(16)
        outputs["accepted_token_ids"] = inputs["input_ids"]
        with self.assertRaisesRegex(ValueError, "Aliased"):
            omok._check_io(inputs, outputs, cfg, arena.device, 16)
        del inputs["klen.2"]
        with self.assertRaisesRegex(ValueError, "klen"):
            omok._check_io(inputs, outputs, cfg, arena.device, 16)
        cfg["attention_layouts"][2]["is_sparse"] = False
        with self.assertRaisesRegex(ValueError, "compressed"):
            omok._geometry(0, 16, cfg)


if __name__ == "__main__":
    unittest.main()
