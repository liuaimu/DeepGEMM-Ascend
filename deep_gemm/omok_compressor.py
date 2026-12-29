"""Bind DeepInfer's C1/C2 projection and strided decode caches to the OMOK device body."""

import math
import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class PackedCompressor:
    record: object
    scratch_bytes: int
    owners: tuple


def pack_compressor(tensors, config, layer_id, *, rows):
    import torch

    if type(rows) is not int or not 0 < rows <= 384 or rows % 6:
        raise ValueError("Expected 1..64 fixed S6 requests")
    if not 0 <= layer_id < config["num_layers"] or config["layer_kv_map"][layer_id] != layer_id:
        raise ValueError("Bind only the KV source of a shared group")
    ratio = config["compress_ratios"][layer_id]
    layout = config["attention_layouts"][layer_id]
    if ratio not in (1, 2) or layout["neox"] or config["hidden_size"] != 5120:
        raise ValueError("Expected V4.1 C1/C2 interleaved RoPE")
    prefix = f"model.layers.{layer_id}.self_attn."
    shared = prefix + "shared_hidden_kv_proj.weight"
    cache = tensors[f"cache.{layer_id}.ca_cache"]
    device = cache.device
    owners = []

    def check(t, dtype, shape, name, contiguous=True):
        if (
            t.device != device
            or t.dtype != dtype
            or tuple(t.shape) != shape
            or not t.data_ptr()
            or (contiguous and not t.is_contiguous())
        ):
            raise ValueError(f"Invalid {name}: expected {dtype} {shape} on {device}")
        owners.append(t)
        return t.data_ptr()

    if shared in tensors:
        weight = tensors[shared]
    else:
        parts = layout["current_hidden_proj_layout"]
        if not parts or tuple(parts[0]) != ("kv", ratio * 512):
            raise ValueError("Expected KV first in the current hidden projection")
        weight = tensors[prefix + "current_hidden_proj.weight"][: ratio * 512]
    check(weight, torch.bfloat16, (ratio * 512, 5120), "projection")
    wgate, wkv = weight.chunk(2) if ratio == 2 else (None, weight)
    gamma = check(tensors[prefix + "PackedWkv.norm.weight"], torch.bfloat16, (512,), "gamma")
    trig = tensors[prefix + "rotary_emb.cos_sin_cache"]
    check(trig, torch.float32, (trig.size(0), 64), "RoPE table")
    eps = float(layout["compressor_eps"])
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid compressor norm epsilon")

    pages, page_size, _, width = cache.shape
    check(cache, torch.uint8, (pages, page_size, 1, width), "compressed KV", False)
    if (
        width not in (288, 528)
        or pages < 1
        or page_size * ratio != config["block_size"]
        or cache.stride(-1) != 1
        or cache.stride(1) != width
        or cache.stride(0) < page_size * width
    ):
        raise ValueError("Invalid compressed KV page layout")
    state = tensors.get(f"cache.{layer_id}.ca_state")
    state_ptr = blocks = ring = state_stride = 0
    if ratio == 2:
        if state is None:
            raise ValueError("C2 requires the previous gate/latent ring")
        blocks, ring = state.shape[:2]
        state_ptr = check(state, torch.float32, (blocks, ring, 2, 512), "C2 state", False)
        state_stride = state.stride(0)
        if blocks < 1 or ring <= 6 or state.stride()[1:] != (1024, 512, 1) or state_stride < ring * 1024:
            raise ValueError("C2 requires a gate-first ring longer than the query")
    elif state is not None:
        raise ValueError("C1 has no compression ring")

    # [rows,512] pre-RoPE BF16 + [rows,1024] FP32 projection + two int32[batch] vectors.
    size = rows * 5120 + ((rows // 6 * 8 + 511) // 512) * 512
    words = [
        wkv.data_ptr(),
        0 if wgate is None else wgate.data_ptr(),
        gamma,
        trig.data_ptr(),
        cache.data_ptr(),
        state_ptr,
        pages,
        page_size,
        cache.stride(0),
        blocks,
        ring,
        state_stride,
        trig.size(0),
        struct.unpack("<I", struct.pack("<f", eps))[0],
        ratio,
        width,
    ]
    return PackedCompressor(torch.tensor(words, dtype=torch.int64, device=device), size, tuple(owners))
