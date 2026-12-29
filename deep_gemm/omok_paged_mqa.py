"""V4.1 S6 index attention bindings. Keep one tensors dictionary per in-flight graph."""
from dataclasses import dataclass

DENSE, SOURCE, FIRST, REUSE = range(4)
WORDS = 16
BLOCKS, WIDTH = 2048, 8


@dataclass(frozen=True)
class PackedPagedMQA:
    record: object
    scratch_bytes: int
    owners: tuple


def _route(config, layer):
    ratio = config["compress_ratios"][layer]
    if ratio not in (1, 2) or config["block_size"] != 128:
        raise ValueError("paged MQA needs C1/C2 pages of 128/64 tokens")
    modules = config["layer_index_module_map"]
    if modules[layer] != layer:
        raise ValueError("an index-module consumer must reuse its producer's final indices")
    sources = config.get("layer_candidate_source_map", {})
    source = sources.get(layer)
    if source is None:
        return DENSE, None, None
    cfg = config["candidate_source_cfg"][source]
    if (source > layer or sources.get(source) != source or modules[source] != source
            or ratio != 1 or config["compress_ratios"][source] != 1
            or cfg["candidate_block_size"] != WIDTH or cfg["candidate_topk_blocks"] != BLOCKS
            or cfg["topk_block_score_reduce"] != "max"):
        raise ValueError("expected a C1 max-reduction candidate group with 2048 blocks of 8")
    if layer == source:
        return SOURCE, source, None
    # A candidate list may be shared by several different index-K caches.
    # Only consumers with the same K producer can read the same compact snapshot.
    k_map = config["layer_index_k_map"]
    key = k_map[layer]
    if not 0 <= key <= layer:
        raise ValueError("index K must already have been written")
    first = min(i for i in range(source + 1, layer + 1)
                if sources.get(i) == source and modules[i] == i and k_map[i] == key)
    return (FIRST if first == layer else REUSE), source, first


def _state(tensors, key, device, dtype, shape):
    import torch

    if key not in tensors:
        tensors[key] = torch.empty(shape, device=device, dtype=dtype)
    value = tensors[key]
    if (value.device != device or value.dtype != dtype or tuple(value.shape) != shape
            or not value.is_contiguous() or not value.data_ptr()):
        raise ValueError(f"invalid shared candidate state {key}")
    return value


def pack_paged_mqa(tensors, config, layer_id, *, rows):
    """Pack once outside capture. The caller executes index module sources in layer order."""
    import torch

    if type(rows) is not int or not 0 < rows <= 384 or rows % 6:
        raise ValueError("paged MQA requires 1..64 fixed S6 requests")
    mode, source, first = _route(config, layer_id)
    cache = tensors[f"cache.{layer_id}.ica_cache"]
    page = 128 // config["compress_ratios"][layer_id]
    stride = cache.stride(0)
    if (cache.dtype != torch.uint8 or not cache.data_ptr() or cache.ndim != 4
            or tuple(cache.shape[1:]) != (page, 1, 68) or not 0 < cache.shape[0] <= (1 << 31) // page
            or stride < page * 68 or stride % 4 or cache.stride(1) != 68 or cache.stride(3) != 1):
        raise ValueError("expected a paged MXFP4 ICA cache with 64 data + 4 SF bytes per token")
    owners = [cache]
    words = [mode, cache.data_ptr(), cache.shape[0], page, stride, 0, 0, 0, 0, 0, 0]
    if mode != DENSE:
        prefix = f"omok.paged.{rows}.{source}"
        blocks = _state(tensors, prefix + ".blocks", cache.device, torch.int32, (rows, BLOCKS))
        words[5] = blocks.data_ptr()
        owners.append(blocks)
    if mode in (FIRST, REUSE):
        from . import _C

        if stride not in (114048, 8704):
            raise ValueError(f"unsupported C1 sparse raw page stride {stride}")
        other = tensors[f"cache.{first}.ica_cache"]
        if (cache.data_ptr() != other.data_ptr() or cache.shape != other.shape
                or cache.device != other.device or cache.stride() != other.stride()):
            raise ValueError("REUSE needs the same raw ICA storage as FIRST")
        splits, physical, compact, info, size = _C._omok_paged_layout(rows)
        metadata = _state(tensors, f"{prefix}.compact.{first}", cache.device, torch.uint8, (size,))
        owners.append(metadata)
        words[6:11] = [metadata.data_ptr() + offset for offset in (0, splits, physical, compact, info)]
    words.extend([0] * (WORDS - len(words)))
    record = torch.tensor(words, device=cache.device, dtype=torch.int64)
    # Preparation uses [T,16 bytes] + 512 bytes, then score exchange uses the same space.
    scratch_bytes = rows * BLOCKS * WIDTH * 2 if mode in (FIRST, REUSE) else 0
    return PackedPagedMQA(record, scratch_bytes, tuple(owners))
