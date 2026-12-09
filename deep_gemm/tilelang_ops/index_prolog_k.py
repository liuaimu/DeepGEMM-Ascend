"""Single mixed-core kernel for the 128-channel paged index-K prologue."""

import math
import struct

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit(target='ascend')
def make_index_prolog_k(hidden: int, block_size: int, eps: float, is_neox: bool, position_dtype: str, cores: int):
    tile_m, tile_k = 32, math.gcd(128, hidden)
    half_m = tile_m // 2
    dim, rope_dim = 128, 64
    value_bytes, scale_bytes = dim // 2, dim // 32
    page_bytes = block_size * (value_bytes + scale_bytes)
    eps_hi = struct.unpack('=f', struct.pack('=f', eps))[0]
    eps_lo = eps - eps_hi
    tokens, npos, pages = T.dynamic('tokens'), T.dynamic('npos'), T.dynamic('pages')
    x_stride = T.dynamic('x_stride', dtype='int64')
    w_stride = T.dynamic('w_stride', dtype='int64')
    page_stride = T.dynamic('page_stride', dtype='int64')
    trig_stride = T.dynamic('trig_stride', dtype='int64')

    @T.macro
    def inverse_rms(square_sum):
        # Compensated rstd as in v41f_qkv_lora. Division by 128 is exact.
        mean = S.vmuls(square_sum, 1.0 / dim)
        variance = S.vadds(mean, eps_hi)
        delta = S.vsub(variance, mean)
        low = S.vadds(S.vadd(S.vsub(mean, S.vsub(variance, delta)), S.vadds(S.vneg(delta), eps_hi)), eps_lo)
        estimate = S.vdiv(S.vdup(1.0, T.float32), S.vsqrt(variance))
        squared = S.vmul(estimate, estimate)
        square_error = S.alloc_var(T.float32)
        square_error = S.vneg(squared)
        S.vmula(square_error, estimate, estimate)
        residual = S.alloc_var(T.float32)
        residual = S.vdup(1.0, T.float32)
        S.vmula(residual, S.vneg(variance), squared)
        S.vmula(residual, S.vneg(variance), square_error)
        S.vmula(residual, S.vneg(low), squared)
        S.vmula(residual, S.vneg(low), square_error)
        result = S.alloc_var(T.float32)
        result = estimate
        S.vmula(result, S.vmuls(estimate, 0.5), residual)
        return result

    @T.macro
    def rotate_tail(tail, cs):
        # 'tail' is one contiguous 64-channel FP32 vector; cs=[cos(32), sin(32)].
        lane = T.reinterpret(S.vci(0, T.int32), 'uint32x64')
        if is_neox:
            angle = S.vand(lane, S.vdup(31, T.uint32))
            pair_bit = S.vdup(32, T.uint32)
        else:
            angle = S.vshrs(lane, 1)
            pair_bit = S.vdup(1, T.uint32)
        cos = S.vselr(cs, angle)
        sin = S.vselr(cs, S.vadds(angle, 32))
        partner = S.vselr(tail, S.vxor(lane, pair_bit))
        first = S.alloc_var(T.float32)
        second = S.alloc_var(T.float32)
        first = S.vmul(partner, S.vneg(sin))
        S.vmula(first, tail, cos)
        second = S.vmul(tail, cos)
        S.vmula(second, partner, sin)
        return S.vsel(first, second, S.vcmps(S.vand(lane, pair_bit), 0, op='eq'))

    @T.macro
    def join_bf16(even, odd):
        lo = T.reinterpret(S.vcvt(even, T.bfloat16, part=0), 'uint16x128')
        hi = T.reinterpret(S.vcvt(odd, T.bfloat16, part=1), 'uint16x128')
        return T.reinterpret(S.vor(lo, hi), 'bfloat16x128')

    @T.macro
    def pack_index_key(key):
        even = S.vcvt(key, T.float32, part=0)
        odd = S.vcvt(key, T.float32, part=1)
        # Reduce pairs, then groups of 16, then the four groups of 32.
        maxima16 = S.vcgmax(S.vmax(S.vabs(even), S.vabs(odd)))
        a, b = S.vdintlv(maxima16, maxima16)
        maxima = S.vmaxs(S.vmax(a, b), 6.0 * 2.0**-126)
        scale_bits = T.reinterpret(S.vmuls(maxima, 1.0 / 6.0), 'uint32x64')
        exponent = S.vadds(S.vshrs(S.vsub(scale_bits, S.vdup(1, T.uint32)), 23), 1)
        inverse = T.reinterpret(S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23), 'float32x64')
        lane = T.reinterpret(S.vci(0, T.int32), 'uint32x64')
        inv_pair = S.vselr(inverse, S.vshrs(lane, 4))
        codes = S.vcvt(S.vmul(key, join_bf16(inv_pair, inv_pair)), T.float4_e2m1fn)
        return codes, exponent

    @T.prim_func
    def main(
        x: T.StridedTensor((tokens, hidden), (x_stride, 1), T.bfloat16),
        wk: T.StridedTensor((dim, hidden), (w_stride, 1), T.bfloat16),
        gamma: T.Tensor((dim,), T.bfloat16),
        positions: T.Tensor((tokens,), position_dtype),
        trig: T.StridedTensor((npos, rope_dim), (trig_stride, 1), T.float32),
        slots: T.Tensor((tokens,), T.int32),
        cache: T.StridedTensor((pages, page_bytes), (page_stride, 1), T.uint8),
    ):
        with T.MixedKernel(cores) as (core, aiv):
            a_l1 = T.alloc_l1((tile_m, tile_k), T.bfloat16)
            b_l1 = T.alloc_l1((dim, tile_k), T.bfloat16)
            acc = T.alloc_l0c((tile_m, dim), T.float32)
            projected = T.alloc_shared((half_m, dim), T.float32)
            weights = T.alloc_shared((dim,), T.bfloat16)
            angles = T.alloc_shared((rope_dim,), T.float32)
            packed = T.alloc_shared((dim,), T.float4_e2m1fn)
            packed_bytes = T.view(packed, (value_bytes,), T.uint8)
            scales = T.alloc_shared((32,), T.uint8)
            T.copy(gamma, weights)

            for tile in T.Persistent([T.ceildiv(tokens, tile_m)], cores, core, group_size=1):
                start = tile * tile_m
                live = T.min(tile_m, tokens - start)
                for k in T.Pipelined(hidden // tile_k, num_stages=2):
                    begin = k * tile_k
                    T.copy(x[start : start + live, begin : begin + tile_k], a_l1[:live, :])
                    T.copy(wk[:, begin : begin + tile_k], b_l1)
                    T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=k == 0)
                T.dual_copy(acc, projected)
                row_base = start + aiv * half_m
                for i in T.serial(T.max(0, T.min(half_m, tokens - row_base))):
                    token = row_base + i
                    slot = slots[token]
                    if slot >= 0:
                        T.copy(trig[positions[token], :], angles)
                        with T.SimdVF():
                            lo = S.vld(projected[i, 0])
                            hi = S.vld(projected[i, 64])
                            even, odd = S.vdintlv(lo, hi)
                            projection = join_bf16(even, odd)
                            pe = S.vcvt(projection, T.float32, part=0)
                            po = S.vcvt(projection, T.float32, part=1)
                            squares = S.vadd(S.vmul(pe, pe), S.vmul(po, po))
                            rstd = inverse_rms(S.vdupv(S.vcadd(squares)))
                            w = S.vld(weights[0])
                            normalized = join_bf16(S.vmul(S.vmul(pe, rstd), S.vcvt(w, T.float32, part=0)),
                                                  S.vmul(S.vmul(po, rstd), S.vcvt(w, T.float32, part=1)))
                            prefix, tail = S.vintlv(S.vcvt(normalized, T.float32, part=0), S.vcvt(normalized, T.float32, part=1))
                            rotated = rotate_tail(tail, S.vld(angles[0]))
                            ke, ko = S.vdintlv(prefix, rotated)
                            codes, exponent = pack_index_key(join_bf16(ke, ko))
                            S.vsts(packed[0], codes, S.pset(32), dist='PK4_B32', extent=dim)
                            S.vsts(scales[0], T.reinterpret(exponent, 'uint8x256'), S.pset(32, 'PAT_VL4'),
                                   dist='PK4_B32', extent=scale_bytes)

                        page = T.cast(slot // block_size, 'int64')
                        offset = slot % block_size
                        data_start = offset * value_bytes
                        sf_start = block_size * value_bytes + offset * scale_bytes
                        T.copy(packed_bytes, cache[page, data_start : data_start + value_bytes])
                        T.copy(scales[:scale_bytes], cache[page, sf_start : sf_start + scale_bytes])

    return main
