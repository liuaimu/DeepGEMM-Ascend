"""Binding for shifted mHC in the V4.1 single-launch decode kernel."""
from dataclasses import dataclass
import math
import struct


@dataclass(frozen=True)
class PackedHC:
    record: object
    owners: tuple


def scratch_bytes(rows):
    """Keep this separate from the transient FFN/attention scratch."""
    if type(rows) is not int or not 1 <= rows <= 384:
        raise ValueError("shifted mHC supports 1..384 rows")
    return ((rows + 63) // 64) * 64 * (8 * 26 + 2 * 24) * 4


def _fp32(x):
    if not math.isfinite(x):
        raise ValueError("nonfinite HC parameter")
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def pack_hc(layer, *, ffn=False):
    """Pass the DeepInfer HCLayerMixin, once per attention or FFN sub-layer."""
    import torch

    if not layer.hc_shifted or layer.hc_mult != 4 or layer.hc_sinkhorn_repeat < 1:
        raise ValueError("requires shifted four-stream HC and positive Sinkhorn iterations")
    kind = "ffn" if ffn else "attn"
    norm = getattr(layer, kind + "_layernorm")
    fn = getattr(layer, "hc_" + kind + "_fn")
    scale = getattr(layer, "hc_" + kind + "_scale")
    base = getattr(layer, "hc_" + kind)
    tensors = (fn, scale, base, norm.weight)
    if fn.device.type != "npu":
        raise ValueError("expected NPU mHC parameters")
    for t, shape, dtype in zip(tensors, ((24, 20480), (3,), (24,), (5120,)),
                               (torch.float32, torch.float32, torch.float32, torch.bfloat16)):
        if tuple(t.shape) != shape or t.device != fn.device or t.dtype != dtype or not t.is_contiguous():
            raise ValueError(f"expected contiguous HC parameter {shape}, {dtype} on {fn.device}")
    words = [*(t.data_ptr() for t in tensors), _fp32(layer.hc_norm_eps), _fp32(layer.hc_pre_eps),
             _fp32(layer.hc_post_mult_value), _fp32(layer.hc_sinkhorn_eps), int(layer.hc_sinkhorn_repeat),
             _fp32(norm.variance_epsilon), _fp32(norm.out_scale), 0]
    return PackedHC(torch.tensor(words, dtype=torch.int64, device=fn.device), tensors)
