"""Check the public K prologue against an independent host oracle and the entire cache backing."""

import pytest
import torch


def pack_rows(key):
    groups = key.float().reshape(-1, 4, 32)
    peak = groups.abs().amax(-1).clamp_min(6.0 * 2.0**-126)
    fraction, power = torch.frexp(peak)
    # 6 == 0.75 * 2**3. frexp keeps the power-of-two boundary exact.
    exponent = power - 3 + (fraction > 0.75).int()
    scaled = torch.ldexp(groups, -exponent[..., None])
    magnitude = scaled.abs()
    # Round midpoint ties to the even E2M1 code.
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for low, edge in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        code += (magnitude >= edge) if low % 2 else (magnitude > edge)
    code |= scaled.signbit().byte() << 3
    packed = code[..., ::2] | (code[..., 1::2] << 4)
    return packed.reshape(-1, 64), (exponent + 127).byte()


def golden(x, wk, gamma, positions, trig, is_neox, eps):
    proj = (x.float() @ wk.float().T).bfloat16().float()
    inv = torch.rsqrt(proj.square().mean(-1, keepdim=True).double() + eps).float()
    key = (proj * inv * gamma.float()).bfloat16()
    cs = trig[positions.long()]
    cos, sin = cs.chunk(2, -1)
    tail = key[:, 64:].float()
    a, b = tail.chunk(2, -1) if is_neox else (tail[:, ::2], tail[:, 1::2])
    first = a * cos - b * sin
    second = b * cos + a * sin
    key[:, 64:] = torch.cat((first, second), -1) if is_neox else torch.stack((first, second), -1).flatten(1)
    return pack_rows(key)


@pytest.fixture(scope='module')
def op():
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('requires an Ascend NPU')
    import deep_gemm
    return deep_gemm.index_prolog_k


def test_fp4_oracle_midpoints():
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    row = torch.cat((mid.repeat(4), -mid.repeat(4), mid.repeat(4), torch.zeros(32)))
    data, sf = pack_rows(row)
    pos = [0x20, 0x42, 0x64, 0x76] * 4
    assert data[0].tolist() == pos + [v ^ 0x88 for v in pos] + pos + [0] * 16
    assert sf[0].tolist() == [127, 127, 127, 1]


@pytest.mark.parametrize('n,b,h,neox,pos_dtype', [
    (0, 8, 512, False, torch.int64),
    (1, 8, 512, True, torch.int32),
    (16, 8, 512, False, torch.int32),
    (17, 32, 512, True, torch.int64),
    (33, 8, 512, False, torch.int64),
    (131, 64, 576, True, torch.int32),
])
def test_paged_cache(op, n, b, h, neox, pos_dtype):
    gen = torch.Generator().manual_seed(935 + n)
    pages = (n + b - 1) // b + 2
    page_bytes, guard = b * 68, 96
    stride = page_bytes + guard
    backing = torch.randint(256, (guard + pages * stride,), dtype=torch.uint8, generator=gen)
    expected = backing.clone()
    device_backing = backing.to('npu')
    cache = device_backing.as_strided((pages, b, 1, 68), (stride, 68, 68, 1), guard)
    x = torch.randint(-4, 5, (n, h + 16), generator=gen).bfloat16()
    w = torch.randint(-4, 5, (128, h + 16), generator=gen).bfloat16()
    gamma = torch.randn(128, generator=gen).bfloat16()
    # Exact nontrivial rotations avoid platform trigonometry or FMA ambiguity.
    quadrant = torch.randint(4, (53, 32), generator=gen)
    trig = torch.cat((torch.tensor([1., 0., -1., 0.])[quadrant],
                      torch.tensor([0., 1., 0., -1.])[quadrant]), -1)
    pos = torch.randint(len(trig), (n,), dtype=pos_dtype, generator=gen)
    shuffled = torch.randperm(pages * b, generator=gen)
    others = shuffled[(shuffled != b - 1) & (shuffled != b)]
    slots = torch.cat((torch.tensor([b - 1, b]), others))[:n].int()
    slots[2::4] = -1
    valid = slots >= 0
    if valid.any():
        data, sf = golden(x[valid, :h], w[:, :h], gamma, pos[valid], trig, neox, 1e-6)
        for slot, value, scale in zip(slots[valid].tolist(), data, sf):
            page, off = divmod(slot, b)
            buf = expected.narrow(0, guard + page * stride, page_bytes)
            buf[:b * 64].view(b, 64)[off] = value
            buf[b * 64:].view(b, 4)[off] = scale
    pos[~valid] = len(trig) + 16
    ret = op(x.to('npu')[:, :h], w.to('npu')[:, :h], gamma.to('npu'), pos.to('npu'),
             trig.to('npu'), slots.to('npu'), cache, eps=1e-6, is_neox=neox)
    assert ret is cache
    torch.testing.assert_close(device_backing.cpu(), expected, rtol=0, atol=0)


def test_fp4_midpoints_on_device(op):
    x = torch.zeros((2, 512), dtype=torch.bfloat16)
    x[0, 0] = 1
    w = torch.zeros((128, 512), dtype=torch.bfloat16)
    w[:, 0] = 1
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], dtype=torch.bfloat16)
    gamma = torch.cat((mid.repeat(4), -mid.repeat(4), mid.repeat(4), torch.zeros(32))).bfloat16()
    trig = torch.cat((torch.ones(32), torch.zeros(32))).view(1, 64)
    cache = torch.full((1, 8, 1, 68), 0xA5, dtype=torch.uint8, device='npu')
    pos = torch.zeros(2, dtype=torch.int32, device='npu')
    slots = torch.tensor([7, -1], dtype=torch.int32, device='npu')
    op(x.to('npu'), w.to('npu'), gamma.to('npu'), pos, trig.to('npu'), slots, cache, eps=1e-6)
    expected = torch.full((544,), 0xA5, dtype=torch.uint8)
    positive = [0x20, 0x42, 0x64, 0x76] * 4
    expected[448:512] = torch.tensor(positive + [v ^ 0x88 for v in positive] + positive + [0] * 16)
    expected[540:544] = torch.tensor([127, 127, 127, 1])
    assert torch.equal(cache.cpu().view(-1), expected)
