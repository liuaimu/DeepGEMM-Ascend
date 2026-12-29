"""Prepare V4.1 Flash Engram records for the persistent Ascend MIX kernel."""

import math
import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class PackedEngram:
    record: object
    scratch_bytes: int
    owners: tuple


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _align(n):
    return (n + 511) // 512 * 512


def pack_engram(tensors, config, layer_id, *, rows):
    """Bind already registered DeepEP shards. The owner of the buffer must outlive this record."""
    import torch

    layers = config["engram_layers"]
    if type(rows) is not int or not 0 < rows <= 4096 or rows % 6:
        raise ValueError("Engram requires full S6 rows")
    if (config["world_size"], config["hidden_size"], config["hc_mult"]) != (8, 5120, 4):
        raise ValueError("Engram requires ENP8, hidden=5120 and four residual streams")
    ids = [layer["layer_id"] for layer in layers]
    if len(ids) != len(set(ids)) or layer_id not in ids:
        raise ValueError("Missing or ambiguous Engram layer id")
    index = ids.index(layer_id)
    spec = layers[index]
    # The SF packs are pairs of UE8M0 bytes, one byte per 32 FP8 elements.
    if any(
        (layer["entries_per_token"], layer["hidden"]) != (24, 256) or not 0 < layer["local_entries"] <= (1 << 31) // 8
        for layer in layers
    ):
        raise ValueError("Expected 24 entries of 256 FP8 values and 4 SF pairs per entry")
    prefix_rows = sum(layer["local_entries"] for layer in layers[:index])
    gram = spec["max_ngram"]
    if not 2 <= gram <= 25 or 24 % (gram - 1):
        raise ValueError("Invalid n-gram width")
    heads = 24 // (gram - 1)
    eps, clamp = float(spec["eps"]), float(spec["clamp"])
    if not math.isfinite(eps) or eps <= 0 or not math.isfinite(clamp) or clamp < 0:
        raise ValueError("Invalid RMS epsilon or signed-root clamp")

    peers = tensors["engram.peer_addresses"]
    owners = []

    def ptr(key, dtype, shape, *, layer=False, stride=None):
        t = tensors[key]
        if (
            t.dtype != dtype
            or t.device != peers.device
            or tuple(t.shape) != shape
            or (not t.is_contiguous() if stride is None else t.stride() != stride)
            or not t.data_ptr()
        ):
            raise ValueError(f"Invalid Engram tensor {key}, expected {dtype} {shape} stride={stride}")
        owners.append(t)
        return (t[index] if layer else t).data_ptr()

    forced = 0
    if "engram.force_lb_ngram_ids" in tensors:
        name = "engram.force_lb_ngram_ids"
        cap = tensors[name].size(0)
        if cap < rows:
            raise ValueError("Insufficient forced-routing n-gram rows")
        forced = ptr(name, torch.int32, (cap, gram))
    count = len(layers)
    layer_key = f"model.layers.{layer_id}.engram."
    projection = layer_key + "fused_kv_projection.weight"
    sf_offset = _align(rows * 6144)
    kv_offset = sf_offset + _align(rows * 96 * 2)
    words = [
        ptr("engram.peer_addresses", torch.int64, (8, 2)),
        ptr("engram.multipliers", torch.int64, (count, gram), layer=True),
        ptr("engram.vocab_sizes", torch.int32, (count, gram - 1, heads), layer=True),
        ptr("engram.head_offsets", torch.int32, (count, 24), layer=True),
        ptr(projection, torch.float8_e4m3fn, (25600, 6144)),
        ptr(projection + ".sf", torch.int16, (25600, 96), stride=(1, 25600)),
        ptr(layer_key + "weight_fused", torch.float32, (4, 5120)),
        forced,
        prefix_rows,
        spec["local_entries"],
        gram,
        heads,
        _bits(eps),
        _bits(clamp),
        sf_offset,
        kv_offset,
    ]
    # These tiny immutable tables are inspected once at bind time. A bad
    # modulus or offset would otherwise let a hash address an unregistered peer.
    offsets = tensors["engram.head_offsets"][index].tolist()
    moduli = tensors["engram.vocab_sizes"][index].flatten().tolist()
    for offset, modulus in zip(offsets, moduli):
        if modulus <= 0 or offset < 0 or offset + modulus > 8 * spec["local_entries"]:
            raise ValueError("Engram hash range exceeds registered shards")
    return PackedEngram(
        torch.tensor(words, dtype=torch.int64, device=peers.device), kv_offset + _align(rows * 25600 * 2), tuple(owners)
    )
