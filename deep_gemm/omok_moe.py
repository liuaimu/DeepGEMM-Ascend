"""Ascend V4.1 text decode FFN bindings for the single-launch MIX kernel.

Call pack_ffn once after MLP.post_load_weights and SymmBuffer allocation.
Keep each PackedFFN live until the last stream consumer finishes. Rebind on
weight, map, mask storage or HCCL handle replacement. Change mask *contents*
in place at replay. The same EP ranks must submit the same sequence of layers.
"""
from dataclasses import dataclass
import math
import struct


@dataclass(frozen=True)
class PackedFFN:
    record: object
    owners: tuple
    rows: int
    draft: bool
    valid: object
    force_random: object


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _check_rows(rows, draft):
    width, topk, local = (5, 3, 20) if draft else (6, 6, 52)
    if type(rows) is not int or rows <= 0 or rows % width or rows > 4096 or rows * topk > local * 128:
        raise ValueError(f"unsupported FFN graph shape: rows={rows}, draft={draft}")


def check_mapping(mapping, counts, draft):
    """Validate a CPU snapshot, including non-default EPLB permutations."""
    logical = 128 if draft else 384
    if len(mapping) != logical or len(counts) != logical:
        raise ValueError("wrong logical expert count")
    slots = []
    for row, count in zip(mapping, counts):
        if len(row) != 33 or not 1 <= count <= 33 or any(p != -1 for p in row[count:]):
            raise ValueError("bad replica count or padding")
        slots.extend(row[:count])
    if sorted(slots) != list(range(logical + 32)):
        raise ValueError("physical slots must be a permutation")


def pack_ffn(mlp, eplb_layer, rows, *, draft=False, valid_token_mask=None, gate_force_random=None):
    """Bind the four already transformed NZ weight/SF pairs without copying weights."""
    import torch

    _check_rows(rows, draft)
    logical, physical, topk = (128, 160, 3) if draft else (384, 416, 6)
    local = physical // 8
    sym = mlp.sym_buffer
    if sym is None or sym.handle is None:
        raise ValueError("a live EP8 SymmBuffer is required")
    rank = sym.group.rank()
    if (sym.group.size(), sym.num_experts, sym.num_topk, sym.num_shared_experts,
        sym.hidden, sym.intermediate_hidden, sym.num_max_tokens_per_rank,
        sym.mma_type, sym.shared_w8a8, sym.m2_projected, sym.activation) != (
            8, physical, topk, 1, 5120, 2304, 4096, "fp4xfp4+fp4xfp4", True, False, "swiglu"):
        raise ValueError("expected V4.1 EP8 W4A4 with W8A8 shared weights and 4096 registered rows")
    if not 0 <= rank < 8 or mlp.ep_rank != rank or mlp.scoring_func != "sqrtsoftplus":
        raise ValueError("EP rank or gate score mismatch")
    if (mlp.num_logical_experts, mlp.num_physical_experts, mlp.num_topk) != (logical, physical, topk):
        raise ValueError("MLP layer and FFN descriptor disagree")
    device = sym.buffer.device
    if device.type != "npu":
        raise ValueError("expected NPU storage")
    owners = [sym, sym.handle, sym.buffer, mlp, eplb_layer]

    def ptr(t, dtype, shape, name):
        if (t is None or t.device != device or t.dtype != dtype or tuple(t.shape) != shape
                or not t.is_contiguous() or not t.data_ptr()):
            raise ValueError(f"invalid {name}: require contiguous {dtype} {shape} on {device}")
        owners.append(t)
        return t.data_ptr()

    def pair(t, n, k, shared=False):
        prefix = () if shared else (local,)
        dtype = torch.float8_e4m3fn if shared else torch.int8
        return [ptr(t, dtype, prefix + (n, 256, k if shared else k // 2), "NZ weight"),
                ptr(t.sf, torch.int16, prefix + (n, k // 64, 256), "NZ scale")]

    # A Draft-only allocation has a different progress stride. Never reinterpret
    # it as a Draft view of the Target arena. Offsets come from the real C++ layout.
    idx_off, weights_off, nbytes = _layout(draft)
    idx = ptr(sym.topk_idx, torch.int64, (4096, topk), "physical IDs")
    prob = ptr(sym.topk_weights, torch.float32, (4096, topk), "route weights")
    base = sym.buffer.data_ptr()
    if (idx - base, prob - base) != (idx_off, weights_off) or sym.buffer.nbytes < nbytes:
        raise ValueError("create the Target buffer first and reuse its handle for Draft")
    bias = mlp.e_score_correction_bias
    if bias is None:
        bias = torch.zeros(logical, dtype=torch.float32, device=device)
    if valid_token_mask is None:
        valid_token_mask = torch.ones(rows, dtype=torch.bool, device=device)
    if gate_force_random is None:
        gate_force_random = torch.zeros(rows, dtype=torch.bool, device=device)
    scale = float(mlp.routed_scaling_factor)
    clamp = math.inf if mlp.swiglu_clamp_value is None else float(mlp.swiglu_clamp_value)
    if not math.isfinite(scale) or not clamp >= 0:
        raise ValueError("bad router scale or SwiGLU clamp")
    clamp = torch.tensor(clamp, dtype=torch.bfloat16, device="cpu").item()
    mapping, counts = eplb_layer.logical_to_physical_map, eplb_layer.logical_count
    words = [
        *pair(mlp.gate_up_proj_weight, 18, 5120),
        *pair(mlp.down_proj_weight, 20, 2304),
        *pair(mlp.shared_gate_up_proj.weight, 18, 5120, True),
        *pair(mlp.shared_down_proj.weight, 20, 2304, True),
        ptr(mlp.gate.weight, torch.bfloat16, (logical, 5120), "gate"),
        ptr(bias, torch.float32, (logical,), "bias"),
        ptr(valid_token_mask, torch.bool, (rows,), "valid mask"),
        ptr(gate_force_random, torch.bool, (rows,), "force_random"),
        ptr(mapping, torch.int32, (logical, 33), "physical map"),
        ptr(counts, torch.int32, (logical,), "logical counts"),
        ptr(eplb_layer.expert_count, torch.int32, (local,), "expert count"),
        base, ptr(sym.handle.buffer_offsets, torch.int64, (8,), "peer offsets"),
        rank, _bits(scale), _bits(clamp),
    ]
    # Initialization only. Never read the device map or synchronize in replay.
    check_mapping(mapping.tolist(), counts.tolist(), draft)
    return PackedFFN(torch.tensor(words, dtype=torch.int64, device=device), tuple(owners),
                     rows, draft, valid_token_mask, gate_force_random)


def _layout(draft):
    from . import _C
    return _C._omok_ffn_layout(draft)
