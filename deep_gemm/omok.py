"""Single MIX launch for V4.1 Flash, fixed S6 and per-rank B in [1, 64].

Plan creation owns allocation and packing. A round only supplies tensor addresses.
This is an experimental greedy, shifted-mHC, ND-weight backend for Ascend 950.
"""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

PLAN = (
    "Embed",
    "Head",
    "TargetNorm",
    "DraftNorm",
    "Project",
    "ProjectSF",
    "ProjectNorm",
    "MainKV",
    "MainKVSF",
    "Markov1",
    "Markov2",
    "Confidence",
    "PoolIds",
    "PoolLogp",
    "PoolConf",
    "Valid",
    "Force",
    "DraftValid",
    "DraftForce",
    "Noise",
    "Vocab",
    "PoolSlots",
    "Ring",
    "Window",
    "Epsilon",
    "InverseTemp0",
    "InverseTemp1",
    "InverseTemp2",
    "InverseTemp3",
    "InverseTemp4",
    "Residual",
    "X",
    "Y",
    "HCWork",
    "FFNWork",
    "EngramWork",
    "CompressorWork",
    "IndexWork",
    "Quant",
    "SF",
    "PackedSF",
    "Down",
    "QA",
    "Q",
    "Context",
    "ContextSF",
    "ContextTemp",
    "LSE",
    "Mid",
    "MidSF",
    "WindowSlots",
    "DraftSlots",
    "DraftIds",
    "DraftPos",
    "DraftIndices",
    "Features",
    "Shared",
    "MainKeys",
    "Logits",
    "Corrections",
    "MarkovEmb",
    "Best",
    "Logp",
    "Stopped",
    "Partial",
    "Values",
)
LAYER = (
    "HC1",
    "HC2",
    "FFN",
    "Engram",
    "Compressor",
    "Indexer",
    "WQA",
    "WQAScale",
    "QNorm",
    "WQB",
    "WQBScale",
    "KVNorm",
    "Trig",
    "Sink",
    "WV",
    "WVScale",
    "WO",
    "WOScale",
    "Cache",
    "Pages",
    "PageSize",
    "PageStride",
    "CA",
    "CAPages",
    "CAPageSize",
    "CAPageStride",
    "CABytes",
    "Indices",
    "PreRope",
    "SourceKV",
    "FeatureIndex",
    "SaveShared",
    "UseShared",
    "SeparateKV",
    "WKVS",
    "WKVSScale",
    "QBNorm",
)
FIELDS = (
    "input_ids",
    "positions",
    "first_token_positions",
    "seqlens_q",
    "slot_mapping_store_swa",
    "stop_token_ids",
    "mtp_info_write_slots",
    "valid_token_mask",
    "gate_force_random",
    "ngram_token_ids",
    "state_block_idx",
    "block_tables",
    "positions_c.1",
    "positions_c.2",
    "slot_mapping_store_ca.1",
    "slot_mapping_store_ca.2",
    "klen.1",
    "klen.2",
    "context_lens",
    "query_indices",
    "kv_swa_index_offset_len",
    "kv_ca_index_offset_len.1",
    "kv_ca_index_offset_len.2",
    "mtp_info_read_rows",
    "sampled_token_ids",
    "accepted_token_ids",
    "num_accepted_tokens",
    "predict_token_ids",
    "token_logprobs",
    "accepted_token_logprobs",
    "confidence_rates",
)
OUTPUTS = FIELDS[24:]
T = 40
D = 3
H = 5120
V = 129280


def _align(n, step=512):
    return (n + step - 1) // step * step


def _bits(v):
    if not math.isfinite(v) or v <= 0:
        raise ValueError("Expected a positive finite norm epsilon or inverse temperature")
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _geometry(rank, batch, cfg):
    if type(rank) is not int or not 0 <= rank < 8 or type(batch) is not int or not 1 <= batch <= 64:
        raise ValueError("Expected one EP8 rank and a per-rank batch in [1, 64]")
    for key, want in {
        "world_size": 8,
        "draft_tokens": 5,
        "num_layers": T,
        "num_draft_layers": D,
        "hidden_size": H,
        "num_heads": 64,
        "hc_mult": 4,
        "hc_shifted": True,
        "q_lora_rank": 1280,
        "head_dim": 512,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "markov_rank": 256,
        "vocab_size": V,
        "block_size": 128,
    }.items():
        if cfg[key] != want:
            raise ValueError(f"{key} must be {want}, got {cfg[key]}")
    features = cfg["draft_target_layer_ids"]
    if len(features) != 3 or len(set(features)) != 3 or not all(0 <= i < T for i in features):
        raise ValueError("Three distinct target attention features are required")
    win, ring = cfg["window_size"], cfg["swa_block_size"]
    if win < 128 or win % 64 or win + 5 > ring or ring > 2**20:
        raise ValueError("Invalid SWA ring or window for fixed S6")
    if not 0 <= cfg["noise_token_id"] < V or len(cfg["confidence_temperature"]) != 5:
        raise ValueError("Invalid DSpark5 metadata")
    if len(cfg["attention_layouts"]) != T + D or len(cfg["compress_ratios"]) != T:
        raise ValueError("Expected 40 target and 3 draft layouts")
    for i, layout in enumerate(cfg["attention_layouts"]):
        if not layout["use_swa"] or not layout["permuted"] or layout["neox"]:
            raise ValueError(f"Layer {i} needs interleaved fused Q/O RoPE and SWA")
        if i < T and cfg["compress_ratios"][i] not in (0, 1, 2, None):
            raise ValueError(f"Unsupported compression ratio at layer {i}")
        if i < T and cfg["compress_ratios"][i] and not layout["is_sparse"]:
            raise ValueError(f"Layer {i} needs sparse indices for compressed attention")
        if layout["is_sparse"] and (i >= T or layout["index_topk"] != 512):
            raise ValueError(f"Unexpected index layout at layer {i}")
    return batch * 6, batch * 5


def workspace(batch, cfg):
    """Byte offsets. No tensors are allocated by this function."""
    t, d = 6 * batch, 5 * batch
    aligned = _align(t, 16)
    from .omok_hc import scratch_bytes

    sizes = {
        "Residual": t * 4 * H * 2,
        "X": t * H * 2,
        "Y": t * H * 2,
        "HCWork": scratch_bytes(t),
        "FFNWork": t * 4 * 384 * 4,
        "EngramWork": cfg["engram_scratch_bytes"],
        "IndexWork": cfg["indexer_scratch_bytes"],
        "Quant": t * 3 * H,
        "SF": t * 3 * H // 32,
        "PackedSF": t * 3 * H // 32,
        "Down": t * 1792 * 2,
        "QA": t * 1280 * 2,
        "Q": t * 32768 * 2,
        "Context": t * 32768,
        "ContextSF": aligned * 1024,
        "ContextTemp": t * 1024,
        "LSE": t * 64 * 4,
        "Mid": aligned * 8192,
        "MidSF": aligned * 256,
        "WindowSlots": t * cfg["window_size"] * 4,
        "DraftSlots": d * 4,
        "DraftIds": d * 4,
        "DraftPos": d * 4,
        "DraftIndices": d * _align(cfg["window_size"] + 5, 64) * 4,
        "Features": t * 3 * H * 2,
        "Shared": t * H * 2,
        "MainKeys": t * 3 * 512 * 2,
        "Logits": t * V * 4,
        "Corrections": batch * V * 4,
        "MarkovEmb": batch * 256 * 2,
        "Best": t * 4,
        "Logp": t * 4,
        "Stopped": batch,
        "Partial": t * 128 * 12,
    }
    for i, layout in enumerate(cfg["attention_layouts"][:T]):
        if layout["is_sparse"] and cfg["layer_index_module_map"][i] == i:
            sizes[f"indices.{i}"] = t * 512 * 4
        if cfg["compress_ratios"][i] and cfg["layer_kv_map"][i] == i:
            sizes[f"pre.{i}"] = cfg["compressor_scratch_bytes"]
    offsets = {}
    total = 0
    for key, size in sizes.items():
        if type(size) is not int or size < 0:
            raise ValueError(f"Invalid workspace for {key}")
        if size:
            offsets[key] = total
            total += _align(size)
    return total, offsets


def _flash():
    root = Path(os.getenv("DG_FLASH_MLA_ROOT", Path(__file__).resolve().parents[2] / "FlashMLA")).resolve()
    src = root / "csrc"
    if not (src / "ascend_kernels/prefill/sparse/kernel_body.h").is_file():
        raise FileNotFoundError("Set DG_FLASH_MLA_ROOT to the matching FlashMLA source checkout")
    digest = sha256()
    for directory in (src, src / "ascend_kernels/prefill/sparse", src / "3rdparty/kerutils/include"):
        paths = directory.rglob("*") if directory.name == "include" else directory.glob("*")
        for path in sorted(paths):
            if path.is_file() and path.suffix in (".h", ".hpp"):
                digest.update(str(path.relative_to(src)).encode())
                digest.update(path.read_bytes())
    return str(root), digest.hexdigest()


def _record(names, fields):
    unknown = fields.keys() - set(names)
    if unknown:
        raise ValueError(f"Unknown OMOK fields {unknown}")
    return [fields.get(name, 0) for name in names]


def _pack(tensors, cfg, batch, device, arena, offsets):
    import torch

    t, d = 6 * batch, 5 * batch
    bf, fp8 = torch.bfloat16, torch.float8_e4m3fn

    def bind(name, dtype, shape, stride=None):
        x = tensors[name]
        if (
            x.device != device
            or x.dtype != dtype
            or tuple(x.shape) != shape
            or not x.data_ptr()
            or (tuple(x.stride()) != stride if stride is not None else not x.is_contiguous())
        ):
            raise ValueError(f"Invalid {name}. Expected {dtype} {shape} stride={stride} on {device}")
        return x.data_ptr()

    def pair(key, name, shape, dst):
        n, k = shape[-2:]
        dst[key] = bind(name, fp8, shape)
        stride = (1, n) if len(shape) == 2 else (n * (k // 64), 1, n)
        sfkey = {"Project": "ProjectSF", "MainKV": "MainKVSF"}.get(key, key + "Scale")
        dst[sfkey] = bind(name + ".sf", torch.int16, (*shape[:-1], k // 64), stride)

    def addr(name):
        return arena.data_ptr() + offsets[name]

    def cache(name, sizes):
        x = tensors[name]
        if (
            x.device != device
            or x.dtype != torch.uint8
            or x.ndim != 4
            or x.shape[2] != 1
            or x.shape[3] not in sizes
            or x.stride(1) != x.shape[3]
            or x.stride(3) != 1
            or not 0 < x.shape[0] * x.shape[1] < 2**31
            or x.shape[1] < 2
            or not x.shape[1] * x.shape[3] <= x.stride(0) < 2**31
            or not x.data_ptr()
        ):
            raise ValueError(f"Unsupported cache layout for {name}")
        return x

    pool = "MTP_module.mtp_info_pool."
    n = tensors[pool + "token_ids"].numel()
    if n % 5 or n < (batch + 1) * 5:
        raise ValueError("MTP pool needs one reserved slot in addition to all live requests")
    p = {name: addr(name) for name in PLAN if name in offsets}
    p.update(
        Embed=bind("model.embed_tokens.weight", bf, (V, H)),
        Head=bind("lm_head.weight", bf, (V, H)),
        TargetNorm=bind("model.output_norm.weight", bf, (H,)),
        DraftNorm=bind("MTP_module.post_norm.weight", bf, (H,)),
        ProjectNorm=bind("MTP_module.projection_norm.weight", bf, (H,)),
        Markov1=bind("MTP_module.markov_w1.weight", bf, (V, 256)),
        Markov2=bind("MTP_module.markov_w2.weight", bf, (V, 256)),
        Confidence=bind("MTP_module.confidence_head.proj.weight", bf, (1, H + 256)),
        PoolIds=bind(pool + "token_ids", torch.int32, (n,)),
        PoolSlots=n // 5,
        PoolConf=bind(pool + "confidence", torch.float32, (n,)),
        PoolLogp=bind(pool + "logprobs", torch.float32, (n, V)),
        Valid=bind("target.valid_token_mask", torch.bool, (t,)),
        Force=bind("target.gate_force_random", torch.bool, (t,)),
        DraftValid=bind("draft.valid_token_mask", torch.bool, (d,)),
        DraftForce=bind("draft.gate_force_random", torch.bool, (d,)),
        Vocab=V,
        Noise=cfg["noise_token_id"],
        Ring=cfg["swa_block_size"],
        Window=cfg["window_size"],
        Epsilon=_bits(cfg["rms_norm_eps"]),
    )
    pair("Project", "MTP_module.projection.weight", (H, 3 * H), p)
    pair("MainKV", "MTP_module.main_kv_proj.weight", (1536, H), p)
    for j, temp in enumerate(cfg["confidence_temperature"]):
        if not math.isfinite(temp) or temp <= 0:
            raise ValueError("Invalid Markov temperature")
        p[f"InverseTemp{j}"] = _bits(1.0 / temp)
    words = _record(PLAN, p)
    engram = {spec["layer_id"] for spec in cfg["engram_layers"]}
    features = cfg["draft_target_layer_ids"]
    shared = cfg["n_prefill_layer"]
    for i, a in enumerate(cfg["attention_layouts"]):
        draft = i >= T
        prefix = (f"MTP_module.layers.{i - T}." if draft else f"model.layers.{i}.") + "self_attn."
        swa = cache(f"cache.{i}.swa_cache", (528,))
        if swa.shape[1] != p["Ring"]:
            raise ValueError(f"SWA ring mismatch in layer {i}")
        trig = prefix + "rotary_emb.cos_sin_cache"
        bank = {
            "HC1": bind(f"hc.{i}.attn", torch.int64, (12,)),
            "HC2": bind(f"hc.{i}.ffn", torch.int64, (12,)),
            "FFN": bind(f"ffn.{i}.record", torch.int64, (20,)),
            "QNorm": bind(prefix + "q_a_norm.weight", bf, (1280,)),
            "KVNorm": bind(prefix + ("kv_norm.weight" if draft else "kv_swa_norm.weight"), bf, (512,)),
            "Trig": bind(trig, torch.float32, (tensors[trig].size(0), 64)),
            "Sink": bind(prefix + "attn_sink_params", torch.float32, (64,)),
            "Cache": swa.data_ptr(),
            "Pages": swa.size(0),
            "PageSize": swa.size(1),
            "PageStride": swa.stride(0),
            "FeatureIndex": 1 + features.index(i) if i in features else 0,
            "SaveShared": int(not draft and i == shared),
            "QBNorm": int(a["use_q_b_norm"]),
        }
        separate = not draft and a["yoco_swa_share_hidden"]
        if separate:
            if i < shared:
                raise ValueError("YOCO hidden state is not available")
            bank["SeparateKV"] = 1
            pair("WKVS", prefix + "kv_swa_proj.weight", (512, H), bank)
        wa = "q_a_kv_proj.weight" if draft else "q_a_kv_swa_proj.weight"
        pair("WQA", prefix + wa, (1280 if separate else 1792, H), bank)
        pair("WQB", prefix + "q_b_proj.weight", (32768, 1280), bank)
        pair("WV", prefix + "wv_weight", (8, 1024, 4096), bank)
        pair("WO", prefix + "out_proj.weight", (H, 8192), bank)
        if i in engram:
            bank["Engram"] = bind(f"engram.{i}.record", torch.int64, (16,))
            if not p.get("EngramWork"):
                raise ValueError("Missing Engram workspace")
        if a["is_sparse"]:
            src = cfg["layer_index_module_map"][i]
            kv = cfg["layer_kv_map"][i]
            if not 0 <= src <= i or not 0 <= kv <= i:
                raise ValueError("Invalid cross-layer dependency")
            ca = cache(f"cache.{kv}.ca_cache", (288, 528))
            bank.update(
                CA=ca.data_ptr(),
                CAPages=ca.size(0),
                CAPageSize=ca.size(1),
                CAPageStride=ca.stride(0),
                CABytes=ca.size(3),
                Indices=addr(f"indices.{src}"),
            )
            if kv == i:
                bank["Compressor"] = bind(f"compressor.{i}.record", torch.int64, (16,))
                bank["PreRope"] = addr(f"pre.{i}")
                bank["UseShared"] = int(prefix + "shared_hidden_kv_proj.weight" in tensors)
                if bank["UseShared"] and i < shared:
                    raise ValueError("Missing shared compressor input")
            if src == i:
                if not p.get("IndexWork"):
                    raise ValueError("Missing indexer scratch")
                bank["Indexer"] = bind(f"indexer.{i}.record", torch.int64, (32,))
                if cfg["layer_index_k_map"][i] == i:
                    bank["SourceKV"] = addr(f"pre.{kv}")
        words.extend(_record(LAYER, bank))
    return words


def _check_io(inputs, outputs, cfg, device, batch):
    import torch

    rows = 6 * batch
    optional = {key for key in FIELDS if "." in key} | {"ngram_token_ids"}
    for ratio in set(cfg["compress_ratios"]) & {1, 2}:
        for key in ("positions_c", "slot_mapping_store_ca", "klen"):
            optional.remove(f"{key}.{ratio}")
    if cfg["engram_layers"]:
        optional.remove("ngram_token_ids")
    result = []
    for key in FIELDS:
        x = (outputs if key in OUTPUTS else inputs).get(key)
        if x is None and key in optional:
            result.append(None)
            continue
        dtype = torch.int32
        shape = (rows,)
        if key in ("valid_token_mask", "gate_force_random"):
            dtype = torch.bool
        if key in ("token_logprobs", "accepted_token_logprobs", "confidence_rates"):
            dtype = torch.float32
        if key in (
            "first_token_positions",
            "seqlens_q",
            "mtp_info_write_slots",
            "sampled_token_ids",
            "num_accepted_tokens",
            "token_logprobs",
        ):
            shape = (batch,)
        elif key in ("predict_token_ids", "confidence_rates"):
            shape = (batch, 5)
        elif key == "stop_token_ids":
            shape = (batch, 2)
        elif "offset_len" in key:
            shape = (rows, 2)
        elif key == "block_tables":
            if x is None or x.ndim != 2 or not 0 < x.shape[1] <= 2**20 // 128:
                raise ValueError("Expected a bounded page table per query")
            shape = (rows, x.shape[1])
        elif key == "ngram_token_ids":
            shape = (rows, cfg["engram_layers"][0]["max_ngram"])
        if (
            not isinstance(x, torch.Tensor)
            or x.device != device
            or x.dtype != dtype
            or tuple(x.shape) != shape
            or not x.is_contiguous()
            or not x.data_ptr()
        ):
            raise ValueError(f"Expected contiguous {key} {dtype} {shape} on {device}")
        result.append(x)
    spans = []
    for i, x in enumerate(result):
        if x is None:
            continue
        start = x.data_ptr()
        end = start + x.numel() * x.element_size()
        if FIELDS[i] in OUTPUTS and any(start < hi and lo < end for lo, hi in spans):
            raise ValueError(f"Aliased output {FIELDS[i]}")
        spans.append((start, end))
    return result


@dataclass(frozen=True)
class Plan:
    batch_size: int
    rank: int
    config: dict
    tensors: dict
    descriptor: object
    arena: object
    flash_root: str
    revision: str

    def prepare(self, *, inputs, outputs):
        return _check_io(inputs, outputs, self.config, self.descriptor.device, self.batch_size)

    def launch(self, *, inputs, outputs):
        from . import _C

        fields = self.prepare(inputs=inputs, outputs=outputs)
        _C._dsv41_flash_omok(self.descriptor, fields, self.batch_size, self.flash_root, self.revision)


def create_plan(*, rank, batch_size, tensors, config):
    """Keep the plan, registered buffers, inputs and outputs alive through stream completion."""
    import torch

    _geometry(rank, batch_size, config)
    root, revision = _flash()
    device = tensors["lm_head.weight"].device
    if device.type != "npu":
        raise ValueError("An Ascend NPU is required")
    size, offsets = workspace(batch_size, config)
    arena = torch.empty(size, dtype=torch.uint8, device=device)
    words = _pack(tensors, config, batch_size, device, arena, offsets)
    descriptor = torch.tensor(words, dtype=torch.int64, device=device)
    return Plan(batch_size, rank, dict(config), dict(tensors), descriptor, arena, root, revision)


def compile_only(batch_size):
    """Compile the full kernel in DeepGEMM dry-run mode without any weights or EP launch."""
    import torch

    from . import _C

    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ValueError("Expected 1..64 requests")
    root, revision = _flash()
    desc = torch.empty(len(PLAN) + (T + D) * len(LAYER), dtype=torch.int64, device="meta")
    saved = _C.get_dry_run()
    try:
        _C.set_dry_run(True)
        _C._dsv41_flash_omok(desc, [None] * len(FIELDS), batch_size, root, revision)
    finally:
        _C.set_dry_run(saved)
