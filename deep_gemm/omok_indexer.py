"""V4.1 ND index-K and QW descriptors, followed by the paged MQA descriptor."""

import math
import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class PackedIndexer:
    record: object
    scratch_bytes: int
    owners: tuple


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def pack_indexer(tensors, config, layer_id, *, rows, pack_paged_mqa=None):
    import torch

    if pack_paged_mqa is None:
        from .omok_paged_mqa import pack_paged_mqa

    if type(rows) is not int or not 0 < rows <= 384 or rows % 6:
        raise ValueError("Expected 1..64 fixed S6 requests")
    if not 0 <= layer_id < config["num_layers"] or config["layer_index_module_map"][layer_id] != layer_id:
        raise ValueError("Only index module sources compute new topk indices")
    layout = config["attention_layouts"][layer_id]
    ratio = config["compress_ratios"][layer_id]
    if (
        ratio not in (1, 2)
        or layout["neox"]
        or not layout["fuse_index_qw"]
        or layout["index_topk"] != 512
        or config["q_lora_rank"] != 1280
    ):
        raise ValueError("Expected interleaved C1/C2 indexer with fused QW, topk=512, rank=1280")
    cache = tensors[f"cache.{layer_id}.ica_cache"]
    prefix = f"model.layers.{layer_id}.self_attn."
    device = cache.device
    owners = []

    def bind(t, dtype, shape, name, contiguous=True):
        if (
            t.device != device
            or t.dtype != dtype
            or tuple(t.shape) != shape
            or not t.data_ptr()
            or (contiguous and not t.is_contiguous())
        ):
            raise ValueError(f"Invalid indexer {name}: expected {dtype} {shape} on {device}")
        owners.append(t)
        return t.data_ptr()

    pages, page_size = cache.shape[:2]
    bind(cache, torch.uint8, (pages, page_size, 1, 68), "ICA", False)
    if (
        pages <= 0
        or page_size * ratio != config["block_size"]
        or cache.stride(1) != 68
        or cache.stride(3) != 1
        or cache.stride(0) < 68 * page_size
    ):
        raise ValueError("Invalid ICA page stride or block size")
    source = config["layer_index_k_map"][layer_id]
    shared = tensors[f"cache.{source}.ica_cache"]
    if (
        source > layer_id
        or shared.data_ptr() != cache.data_ptr()
        or shared.shape != cache.shape
        or shared.stride() != cache.stride()
        or shared.device != device
    ):
        raise ValueError("Index-K consumer must read the source's ICA pages")
    wq = bind(tensors[prefix + "index_q_proj.weight"], torch.float8_e4m3fn, (4096, 1280), "Wq")
    sf = tensors[prefix + "index_q_proj.weight.sf"]
    bind(sf, torch.int16, (4096, 20), "Wq.sf", False)
    pitch = 0 if sf.is_contiguous() else sf.stride(1)
    if not sf.is_contiguous() and (sf.stride(0) != 1 or not 4096 <= pitch <= 0x7FFFFFFF):
        raise ValueError("Expected contiguous or column-major MX scale pairs")
    ww = bind(tensors[prefix + "index_w_proj.weight"], torch.bfloat16, (32, 5120), "Ww")
    trig = tensors[prefix + "rotary_emb.cos_sin_cache"]
    bind(trig, torch.float32, (trig.size(0), 64), "RoPE table")
    wk = gamma = hi = lo = 0
    if source == layer_id:
        k = prefix + "index_attn.index_k_module."
        wk = bind(tensors[k + "linear.weight"], torch.bfloat16, (128, 512), "Wk")
        gamma = bind(tensors[k + "norm.weight"], torch.bfloat16, (128,), "gamma")
        eps = float(layout["index_k_eps"])
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Invalid index K norm epsilon")
        hi = _bits(eps)
        lo = _bits(eps - struct.unpack("<f", struct.pack("<I", hi))[0])

    paged = pack_paged_mqa(tensors, config, layer_id, rows=rows)
    if (
        paged.record.device != device
        or paged.record.dtype != torch.int64
        or paged.record.shape != (16,)
        or paged.scratch_bytes < 0
    ):
        raise ValueError("Expected a flat paged MQA record on the same device")
    owners.append(paged)
    # K's temporary BF16 [T,128] is dead before QW. Reuse its bytes for Q.
    # Q [T,32,64] uint8, SF [T,32,2] int16, W [T,32] BF16.
    workspace_offset = ((rows * (2048 + 128 + 64) + 511) // 512) * 512
    words = [
        wq,
        sf.data_ptr(),
        pitch,
        ww,
        trig.data_ptr(),
        trig.size(0),
        wk,
        gamma,
        hi,
        lo,
        cache.data_ptr(),
        pages,
        page_size,
        cache.stride(0),
        ratio,
        workspace_offset,
    ]
    record = torch.cat((torch.tensor(words, dtype=torch.int64, device=device), paged.record))
    return PackedIndexer(record, workspace_offset + paged.scratch_bytes, tuple(owners))
