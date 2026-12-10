"""Public entry point for the Ascend index-K prologue."""

import math
from contextlib import nullcontext

import torch

from . import _C


def index_prolog_k(
    x: torch.Tensor,
    wk: torch.Tensor,
    gamma: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    slots: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    eps: float,
    is_neox: bool = False,
) -> torch.Tensor:
    """Project pre-RoPE KV and update the paged MXFP4 index cache in place.

    x[T,H], wk[128,H] and RMS weight gamma[128] are BF16, with H a multiple
    of 16. positions[T] (int32/int64) indexes float32 [cos(32) | sin(32)]
    rows. Rotate the last 64 channels in adjacent pairs or NeoX half-pairs.
    All inputs use dense ND storage along their last axis.

    slots[T] (int32) addresses the uint8 cache [pages,B,1,68]. Valid slots
    must be unique and in [0,pages*B). -1 skips the token, including its RoPE
    lookup. Each page has B*64 packed value bytes followed by B*4 scale bytes.
    Page stride and storage offset may include other layers' caches. Returns
    the same cache tensor.
    """
    dry_run = _C.get_dry_run()
    meta_compile = dry_run and x.is_meta
    if not (x.device.type == 'npu' or meta_compile):
        raise ValueError('index_prolog_k requires an Ascend NPU')
    tensors = (x, wk, gamma, positions, cos_sin_cache, slots, index_k_cache)
    if any(t.device != x.device for t in tensors):
        raise ValueError('index_prolog_k tensors must be on the same device')
    if x.ndim != 2 or x.size(1) == 0 or x.size(1) % 16:
        raise ValueError('x must be [T,H] with positive 16-aligned H')
    rows, hidden = x.shape
    if wk.shape != (128, hidden) or gamma.shape != (128,):
        raise ValueError('expected wk[128,H] and gamma[128]')
    if x.dtype != torch.bfloat16 or wk.dtype != x.dtype or gamma.dtype != x.dtype:
        raise TypeError('x, wk and gamma must be bfloat16')
    if x.stride(-1) != 1 or wk.stride(-1) != 1 or not gamma.is_contiguous():
        raise ValueError('x and wk must be K-contiguous and gamma contiguous')
    if positions.shape != (rows,) or slots.shape != (rows,) or not (positions.is_contiguous() and slots.is_contiguous()):
        raise ValueError('positions and slots must be contiguous vectors of length T')
    if positions.dtype not in (torch.int32, torch.int64) or slots.dtype != torch.int32:
        raise TypeError('positions must be int32/int64 and slots int32')
    if cos_sin_cache.ndim != 2 or cos_sin_cache.size(1) != 64 or cos_sin_cache.stride(-1) != 1 or cos_sin_cache.dtype != torch.float32:
        raise ValueError('cos_sin_cache must have 64 contiguous float32 coefficients per position')
    if index_k_cache.ndim != 4 or index_k_cache.shape[2:] != (1, 68) or index_k_cache.dtype != torch.uint8:
        raise ValueError('index_k_cache must be uint8 [pages,B,1,68]')
    pages, block_size = index_k_cache.shape[:2]
    if index_k_cache.stride(-1) != 1 or (block_size > 1 and index_k_cache.stride(1) != 68):
        raise ValueError('the bytes within an index cache page must be contiguous')
    if pages > 1 and index_k_cache.stride(0) < block_size * 68:
        raise ValueError('index cache pages overlap')
    if not math.isfinite(eps) or eps < 2.0**-126:
        raise ValueError('eps must be a positive normal float32 value')
    if rows == 0:
        return index_k_cache
    if not pages or not block_size:
        raise ValueError('nonempty inputs require a nonempty cache')

    if not meta_compile:
        import torch_npu
        # Logical Torch strides alone do not distinguish ND from FRACTAL_NZ.
        # Base NCHW/NHWC labels are also used by torch_npu for ordinary ND views.
        if any(torch_npu.get_npu_format(t) not in (0, 1, 2) for t in tensors):
            raise ValueError('index_prolog_k requires ND tensors')
    from .tilelang_ops.index_prolog_k import make_index_prolog_k

    with (nullcontext() if meta_compile else torch.npu.device(x.device)):
        kernel = make_index_prolog_k(hidden, block_size, eps, is_neox,
                                     'int32' if positions.dtype == torch.int32 else 'int64', _C.get_num_sms())
        if not dry_run:
            kernel(x, wk, gamma, positions, cos_sin_cache, slots, index_k_cache.view(pages, block_size * 68))
    return index_k_cache
