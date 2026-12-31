"""Five-way parity against two independent launches on a fixed NextN batch."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
from test_index_prolog import dg
from test_index_prolog_paged_mqa_logits_topk import inputs


def make_decode_case(dg, length, page, padded):
    # Use the four-way suite's randomized page table, packed index history and NZ weights.
    _, _, _, _, args, _ = inputs(dg, 96, 96, length, page, 6, 512, nz=padded)
    del args["latent"]
    args["x"] = args["x"][:96].contiguous()
    gen = torch.Generator().manual_seed(951 + length)
    batch = torch.arange(16, dtype=torch.int32)
    request = batch.repeat_interleave(6)
    start = 2 * (length - 3) + batch % 2
    raw = start[request.long()] + torch.arange(96, dtype=torch.int32) % 6
    live = request < (14 if padded else 16)
    emit = live & (raw % 2 == 1)
    logical = raw // 2
    table = args["block_table"].cpu()
    slots = torch.full((96,), -1, dtype=torch.int32)
    slots[emit] = table[emit, (logical[emit] // page).long()] * page + logical[emit] % page
    angles = torch.randn(length + 1, 32, generator=gen)
    trig = torch.cat((angles.cos(), angles.sin()), 1).npu()
    sizes = torch.where(live, (raw + 1) // 2, 0).view(96, 1).int().npu()
    args.update(positions=logical.to(torch.int64 if padded else torch.int32).npu(),
                slots=slots.npu(), cos_sin_cache=trig, context_lens=sizes,
                schedule_meta=dg.get_paged_mqa_logits_metadata(sizes, 32, args["indices"]))
    pages = args["index_k_cache"].shape[0]
    cmp = dict(
        wkv=(torch.randn(512, 5120, generator=gen) * 0.01).bfloat16().npu(),
        wgate=(torch.randn(512, 5120, generator=gen) * 0.01).bfloat16().npu(),
        state_cache=torch.randn(16, 7, 2, 512, generator=gen).npu(),
        cmp_norm_weight=torch.randn(512, generator=gen).bfloat16().npu(),
        start_pos=raw.npu(), cmp_cos_sin_cache=trig,
        cmp_kv_cache=torch.full((pages, page, 1, 288), 0xA5, dtype=torch.uint8, device="npu"),
        state_block_table=request.npu(), valid_token_mask=live.npu(),
    )
    return args, cmp


@pytest.mark.parametrize("length,page,padded", [
    (257, 64, False),       # all logical positions selected
    (1025, 128, True),      # last three writes cross a page boundary
    (4096, 64, False),
    (8192, 64, False),      # full-row selection upper bound
    (8193, 64, False),      # online selection with a one-key tail
    (8193, 128, True),      # masked requests and a partial second query
    (65535, 64, True),      # masked requests, last partial uint16 page
    (65536, 64, False),     # last unsigned 16-bit key
    (65537, 64, False),     # first key requiring high index bits
    (32771, 64, False),     # 65536 cached raw tokens plus six verification rows
    (32769, 64, True),      # long context, invalid requests and ring wrap
])
@torch.inference_mode()
def test_decode_c2_parity(dg, length, page, padded):
    args, cmp = make_decode_case(dg, length, page, padded)
    check_composition(dg, args, cmp)


@pytest.mark.parametrize("length", [8193, 32771, 65535, 65536, 65537])
@torch.inference_mode()
def test_decode_c2_mixed_final_rows(dg, length):
    args, cmp = make_decode_case(dg, length, 64, False)
    # Exercise a partial output, exactly K, and a final compaction within
    # one kernel. Also force several consecutive blocks to reuse each AIV.
    sizes = [1, 512, 513, 0, 511, length, 1024, 1536, 1537, 63, 64, 65]
    args["context_lens"] = torch.tensor(sizes * 8, dtype=torch.int32).view(96, 1).npu()
    args["indices"][48:] = torch.arange(48, 96, dtype=torch.int32).npu()
    args["schedule_meta"] = dg.get_paged_mqa_logits_metadata(
        args["context_lens"], 32, args["indices"])
    args["qr"].zero_()
    check_composition(dg, args, cmp)


@pytest.mark.parametrize("length", [8193, 33282, 65536])
@torch.inference_mode()
def test_decode_c2_query_bands(dg, length):
    args, cmp = make_decode_case(dg, length, 64, False)
    lens, slots, ids = args["context_lens"], args["slots"], args["indices"]
    qr = args["qr"].clone()
    rows = torch.arange(96)
    # Check padding on either side of each 32-row cut, including empty inputs.
    masks = [rows < n for n in (0, 1, 5, 6, 7, 29, 30, 31, 32, 33, 34, 59, 60,
                                61, 62, 63, 64, 65, 66, 67, 92, 95, 96)]
    # A zero at the beginning of a band does not imply an empty suffix.
    masks += [(rows < 7) | (rows == i) for i in (31, 32, 33, 47, 63, 64, 65, 79, 80, 94, 95)]
    for i, mask in enumerate(masks):
        valid = mask.npu()
        cmp["valid_token_mask"] = valid
        args["context_lens"] = lens.masked_fill(~valid.view(96, 1), 0)
        args["slots"] = slots.masked_fill(~valid, -1)
        args["indices"] = rows.int().npu() if i % 2 else ids
        args["schedule_meta"] = dg.get_paged_mqa_logits_metadata(
            args["context_lens"], 32, args["indices"])
        if i % 3 == 0:
            args["qr"].zero_()
        else:
            args["qr"].copy_(qr)
        check_composition(dg, args, cmp)


def check_composition(dg, args, cmp):
    state = cmp["state_cache"].clone()
    main = cmp["cmp_kv_cache"].clone()
    index = args["index_k_cache"].clone()
    latent = dg.mega_compressor(
        args["x"].view(16, 6, 5120), cmp["wkv"], cmp["wgate"], state,
        cmp["cmp_norm_weight"], cmp["start_pos"], args["positions"], args["slots"],
        cmp["cmp_cos_sin_cache"], main, state_block_table=cmp["state_block_table"],
        seqused=cmp["valid_token_mask"], fixed_token_metadata=True)
    want, _ = dg.index_prolog_paged_mqa_logits_topk(**dict(args, latent=latent, index_k_cache=index))
    got, actual = dg.mega_full_index_decode_c2(**args, **cmp)
    for name, result, expected in [
        ("state", cmp["state_cache"], state), ("main", cmp["cmp_kv_cache"], main),
        ("pre_rope_kv", actual, latent), ("index", args["index_k_cache"], index),
        ("topk", got, want),
    ]:
        torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0,
                                   msg=lambda detail: f"{name}: {detail}")


@torch.inference_mode()
def test_decode_c2_rejects_invalid_inputs(dg):
    args, cmp = make_decode_case(dg, 1025, 64, False)
    for bad in [dict(topk=256), dict(x=args["x"][:-1]), dict(valid_token_mask=cmp["valid_token_mask"][:16]),
                dict(cmp_kv_cache=cmp["cmp_kv_cache"][:-1]), dict(state_cache=cmp["state_cache"][:, :6])]:
        with pytest.raises((RuntimeError, ValueError)):
            dg.mega_full_index_decode_c2(**{**args, **cmp, **bad})


@torch.inference_mode()
def test_decode_c2_shared_pages(dg):
    args, cmp = make_decode_case(dg, 1025, 64, False)
    index, main = args["index_k_cache"], cmp["cmp_kv_cache"]
    n, page = index.shape[:2]
    packed = index.new_full((n, page * (68 + 288) + 64), 165)
    args["index_k_cache"] = packed[:, :page * 68].view_as(index).copy_(index)
    cmp["cmp_kv_cache"] = packed[:, page * 68:-64].view_as(main).copy_(main)
    before, state = packed.clone(), cmp["state_cache"].clone()
    for offset in (0, page * 68 - 4):
        bad = packed[:, offset:offset + page * 288].view_as(main)
        with pytest.raises((RuntimeError, ValueError)):
            dg.mega_full_index_decode_c2(**args, **dict(cmp, cmp_kv_cache=bad))
    assert torch.equal(before, packed)
    assert torch.equal(state, cmp["state_cache"])
    check_composition(dg, args, cmp)
    assert torch.equal(before[:, -64:], packed[:, -64:])


@pytest.mark.parametrize("batch,width,padding", [(24, 4, 0), (54, 4, 0), (56, 4, 2), (64, 6, 0)])
@torch.inference_mode()
def test_rc3_decode_c2_buckets(dg, batch, width, padding):
    # Independent BSH Compressor uses per-request metadata. The grouped kernel
    # sees the flattened, per-token form, including masked graph padding.
    t, length, page = batch * width, 8193, 64
    args = inputs(dg, t, t, length, page, width, 512)[4]
    del args["latent"]
    args["x"] = args["x"][:t].contiguous()
    gen = torch.Generator().manual_seed(7300 + t)
    blocks = torch.arange(batch, dtype=torch.int32)
    owner = blocks.repeat_interleave(width)
    starts = 2 * length - width + blocks % 2
    raw = starts.repeat_interleave(width) + torch.arange(t, dtype=torch.int32) % width
    live = owner < batch - padding
    emit = live & (raw % 2 == 1)
    logical = raw // 2
    slots = torch.full((t,), -1, dtype=torch.int32)
    slots[emit] = args["block_table"].cpu()[emit, (logical[emit] // page).long()] * page + logical[emit] % page
    angle = torch.randn(2 * length + 2, 32, generator=gen)
    trig = torch.cat((angle.cos(), angle.sin()), 1).npu()
    lens = torch.where(live, (raw + 1) // 2, 0).view(t, 1).int().npu()
    args.update(positions=(2 * logical).npu(), slots=slots.npu(), cos_sin_cache=trig,
                context_lens=lens, schedule_meta=dg.get_paged_mqa_logits_metadata(lens, 32, args["indices"]))
    state = torch.randn(batch, 7, 2, 512, generator=gen).npu()
    main = torch.full((args["index_k_cache"].size(0), page, 1, 288), 165, dtype=torch.uint8, device="npu")
    index = args["index_k_cache"].clone()
    kv, gate = [(torch.randn(512, 5120, generator=gen) * 0.01).bfloat16().npu() for _ in range(2)]
    norm = torch.randn(512, generator=gen).bfloat16().npu()
    actual_state, actual_main = state.clone(), main.clone()
    latent = dg.mega_compressor(
        args["x"].view(batch, width, 5120), kv, gate, state, norm, starts.npu(),
        args["positions"], args["slots"], trig, main, state_block_table=blocks.npu(),
        seqused=((blocks < batch - padding).int() * width).npu(), cmp_ratio=2)
    expected, _ = dg.index_prolog_paged_mqa_logits_topk(**dict(args, latent=latent, index_k_cache=index))
    tokens, actual = dg.mega_full_index_decode_c2(
        **args, wkv=kv, wgate=gate, state_cache=actual_state, cmp_norm_weight=norm, start_pos=raw.npu(),
        cmp_cos_sin_cache=trig, cmp_kv_cache=actual_main, state_block_table=owner.npu(),
        valid_token_mask=live.npu(), decode_width=width)
    for result, reference in [(actual_state, state), (actual_main, main), (actual, latent),
                              (args["index_k_cache"], index), (tokens, expected)]:
        torch.testing.assert_close(result.cpu(), reference.cpu(), rtol=0, atol=0)
