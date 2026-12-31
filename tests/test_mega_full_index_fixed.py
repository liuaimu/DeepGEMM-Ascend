"""Fixed C1 and packed Prefill parity against two standalone launches."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
from test_index_prolog import dg, prolog_inputs
from test_index_prolog_paged_mqa_logits_topk import inputs


def prefix_topk(dg, args, latent, cache, length, group, page, *, prefer_lower_index=False):
    """Use the model's local dense TopK or the Decode prefix DeepSelect rule."""
    keys = ("x", "qr", "wqb", "ww", "descale_qr", "descale_wqb", "rope_sin", "rope_cos",
            "softmax_scale", "wk", "norm_weight", "positions", "slots", "cos_sin_cache", "eps", "is_neox")
    q, sf, weights, _ = dg.index_prolog(
        **prolog_inputs({key: args[key] for key in keys}), latent=latent, index_k_cache=cache.clone()
    )
    raw = cache.cpu().reshape(-1, page * 68)
    outputs = []
    for start in range(0, len(q), group):
        rows = slice(start, start + group)
        blocks = raw[args["block_table"][start].cpu().long()]
        data = blocks[:, :page * 64].contiguous().view(torch.int8).reshape(-1, 64)[:length]
        scales = blocks[:, page * 64:].contiguous().view(torch.int16).reshape(-1, 2)[:length]
        query = (q[rows].view(torch.int8), sf[rows].view(torch.int16).reshape(-1, 32, 2))
        lens = args["context_lens"][rows].flatten()
        inputs = (query, (data.npu(), scales.npu()), weights[rows].bfloat16(), torch.zeros_like(lens), lens)
        logits = dg.fp8_fp4_mqa_logits(*inputs, max_seqlen_k=65536)
        if prefer_lower_index:
            # Stable CPU ordering breaks score ties by the smaller logical index.
            # Keep sorting scratch bounded for the longest prefix.
            chunks = []
            for lo in range(0, len(lens), 64):
                scores = logits[lo:lo+64, :length].float().cpu()
                ends = lens[lo:lo+64].cpu().unsqueeze(1)
                scores.masked_fill_(torch.arange(length) >= ends, -torch.inf)
                ids = scores.argsort(dim=1, descending=True, stable=True)[:, :512]
                chunks.append(ids.sort(dim=1).values.int())
            ids = torch.cat(chunks).to(lens.device)
        else:
            from deep_select.interface import topk
            _, ids = topk(logits, 512, sorted=False, end=lens, indices_type=torch.int32,
                          sorted_index=True, return_value=False)
        outputs.append(ids)
    return torch.cat(outputs)


@pytest.mark.parametrize("path,batch,length,page", [
    ("decode_c1", 16, 4096, 64),
    ("decode_c1", 16, 32771, 64),
    ("decode_c1", 16, 65542, 128),
    ("decode_c1", 16, 257, 128),
    ("prefill_c1", 1, 4096, 64),
    ("prefill_c1", 1, 4096, 128),
    ("prefill_c1", 1, 8192, 64),
    ("prefill_c1", 16, 256, 64),
    ("prefill_c1", 16, 1024, 64),
    ("prefill_c1", 8, 513, 128),
    ("prefill_c1", 2, 3072, 64),
    ("prefill_c1", 2, 3073, 128),
    ("prefill_c1", 1, 8193, 64),
    ("prefill_c1", 4, 1024, 128),
    ("prefill_c2", 1, 2048, 64),
    ("prefill_c2", 4, 513, 64),
    ("prefill_c2", 8, 575, 128),
    ("prefill_c2", 1, 3071, 128),
    ("prefill_c2", 1, 3072, 64),
    ("prefill_c2", 1, 3073, 64),
    ("prefill_c2", 2, 4097, 128),
    ("prefill_c2", 16, 1024, 64),
    ("prefill_c2", 1, 8191, 128),
    ("prefill_c2", 1, 8192, 64),
    ("prefill_c2", 1, 8193, 64),
    ("prefill_c2", 1, 32768, 64),
    ("prefill_c2", 4, 1024, 128),
    ("prefill_c2", 16, 128, 64),
])
def test_fixed_index(dg, path, batch, length, page):
    check_fixed_index(dg, path, batch, length, page)


@pytest.mark.parametrize("length", [6144, 32768])
def test_prefill_c2_flat_scores(dg, length):
    check_fixed_index(dg, "prefill_c2", 1, length, 64, ties=True)


@pytest.mark.parametrize("length,ties", [(6144, True), (8193, False), (50176, True)])
def test_prefill_c2_tie_policy_switch(dg, length, ties):
    # Same shape and JIT cache, different logical winner sets at the cutoff.
    for local in (False, True, False):
        check_fixed_index(dg, "prefill_c2", 1, length, 64, ties=ties, prefer_lower_index=local)


@pytest.mark.parametrize("length,page,block,width,ties", [
    (65542, 128, 8, 2048, False),
    (65542, 128, 8, 2048, True),
    (4096, 128, 8, 2048, False),
    (4095, 128, 8, 512, True),  # Partial last block, all IDs fit.
    (4096, 128, 8, 504, False),  # Truncated list still needs block scores.
    (4097, 128, 8, 2048, True),  # First length with page-order tie breaking.
    (513, 64, 16, 512, False),
])
def test_decode_c1_yoco_candidates(dg, length, page, block, width, ties):
    check_fixed_index(dg, "decode_c1", 16, length, page, ties, (block, width))


@pytest.mark.parametrize("active,ties", [
    ((), False),
    (tuple(range(5)), True),
    (tuple(range(6)), False),
    (tuple(range(10)), False),
    (tuple(range(11)), True),
    ((0, 4, 9), True),   # Row 32 is empty but the second band has work.
    ((2, 7, 15), False),  # Row 64 is empty but the last band has work.
])
@pytest.mark.parametrize("length", [4096, 65542])
def test_decode_c1_candidate_padding(dg, active, ties, length):
    empty = tuple(i for i in range(96) if i // 6 not in active)
    check_fixed_index(dg, "decode_c1", 16, length, 128, ties, (8, 2048), empty_rows=empty)


@pytest.mark.parametrize("batch,length,page,block,width,ties", [
    (1, 4096, 128, 8, 2048, False),
    (1, 65542, 128, 8, 2048, True),
    (4, 8193, 64, 16, 512, False),
    (16, 256, 64, 8, 2048, False),
    (16, 512, 64, 8, 64, True),
    (16, 513, 64, 8, 72, False),
    (16, 513, 64, 8, 64, True),
    (4, 1024, 128, 8, 128, True),
    (4, 1025, 128, 8, 128, False),
])
def test_prefill_c1_yoco_candidates(dg, batch, length, page, block, width, ties):
    check_fixed_index(dg, "prefill_c1", batch, length, page, ties, (block, width))


@pytest.mark.parametrize("batch,kept,length,page,ties", [
    (1, 1, 4096, 128, False),
    (1, 96, 65542, 128, False),  # Same query count as Decode, full 4096-row KV.
    (2, 134, 100352, 128, True),
    (4, 134, 8193, 64, False),
    (8, 134, 4096, 128, False),  # 1024 + 48 compact queries
    (16, 134, 3073, 64, False),  # 2048 + 96 compact queries
    (4, 134, 8192, 64, False),
    (4, 134, 8193, 64, True),  # First online split, all candidate blocks fit
    (1, 513, 8704, 64, False),  # One query in the tail wave
    (1, 640, 16384, 128, True),  # Last complete block list
    (1, 641, 16385, 64, False),  # Overflow requires block selection
    (1, 255, 6145, 64, True),  # Page tie order on a partial MQA tile
    (1, 1025, 8192, 128, True),
    (1, 2049, 4097, 64, False),
])
def test_prefill_c1_compact_queries(dg, batch, kept, length, page, ties):
    check_fixed_index(dg, "prefill_c1", batch, length, page, ties, (8, 2048), kept)


def test_prefill_c1_compact_jit_switch(dg):
    # 8193 keys span 1025 blocks. Switch JIT schedules without changing Q,
    # the page size, or the candidate block size, then revisit the paired path.
    for length, width, ties in [(8192, 2048, True), (8193, 2048, False),
                                (8193, 1024, True), (8193, 1032, True)]:
        check_fixed_index(dg, "prefill_c1", 1, length, 128, ties, (8, width), 536)


@pytest.mark.parametrize("kept,length,width,ties", [
    (513, 8193, 1032, False),  # Uneven batches and a partial 64-lane store
    (536, 8193, 2048, True),
    (640, 16384, 4096, False),  # Ten rows per vector core at maximum width
])
def test_prefill_c1_compact_candidate_rows(dg, kept, length, width, ties):
    # Empty rows at the start, inside a batch and across its boundary must
    # also get token padding without overwriting earlier candidate rows.
    check_fixed_index(dg, "prefill_c1", 1, length, 64, ties, (8, width), kept,
                      empty_rows=(0, 3, 7, 8, 9, 10, kept - 2))


@torch.inference_mode()
def check_fixed_index(dg, path, batch, length, page, ties=False, candidate=None, kept=None, *,
                      empty_rows=(), prefer_lower_index=False, raw_positions=False, decode_rows=96):
    prefill = path.startswith("prefill")
    ratio = 2 if path.endswith("c2") else 1
    t = 4096 if prefill else decode_rows
    rows = t // ratio
    group = t // batch
    query_group = group if kept is None else kept
    queries = batch * query_group
    _, _, _, _, a, _ = inputs(dg, queries, rows, length, page, query_group, 512, ties=ties)
    del a["latent"]
    a["x"] = a["x"][:queries].contiguous()
    gen = torch.Generator().manual_seed(2600 + length)
    history = length - group // ratio
    row = torch.arange(rows, dtype=torch.int32)
    pos = history + row % (group // ratio)
    table_rows = (row.long() * ratio // group) * query_group
    slots = a["block_table"].cpu()[table_rows, pos.long() // page] * page + pos % page
    qpos = torch.arange(queries, dtype=torch.int32) % query_group + group - query_group
    lens = (history + (qpos + 1) // ratio).view(queries, 1)
    if empty_rows:
        lens[list(empty_rows)] = 0
    lens = lens.npu()
    if raw_positions:
        assert path == "prefill_c2"
        pos = pos * 2
    angle = torch.randn((2 if raw_positions else 1) * length + 1, 32, generator=gen)
    trig = torch.cat([angle.cos(), angle.sin()], 1).npu()
    a.update(context_lens=lens, slots=slots.npu(), positions=pos.npu(), cos_sin_cache=trig,
             schedule_meta=dg.get_paged_mqa_logits_metadata(lens, 32, a["indices"]))
    c = dict(wkv=(torch.randn(512, 5120, generator=gen) * 0.01).bfloat16().npu(),
             cmp_norm_weight=torch.randn(512, generator=gen).bfloat16().npu(),
             cmp_cos_sin_cache=trig,
             cmp_kv_cache=torch.full((a["index_k_cache"].size(0), page, 1, 288),
                                     165, dtype=torch.uint8, device="npu"))
    cu = torch.arange(batch + 1, dtype=torch.int32).npu()
    if prefill:
        c["cu_seqlens"] = cu * group
    if ratio == 2:
        c.update(wgate=(torch.randn(512, 5120, generator=gen) * 0.01).bfloat16().npu(),
                 state_cache=torch.randn(batch, 7, 2, 512, generator=gen).npu(),
                 state_block_table=cu[:-1], start_pos=cu * (length * ratio),
                 cu_compressed_seqlens=cu * (group // ratio))
    elif not prefill:
        c["start_pos"] = pos.npu()
    main = c["cmp_kv_cache"].clone()
    index = a["index_k_cache"].clone()
    direct = index.clone() if prefill else None
    state = c["state_cache"].clone() if ratio == 2 else None
    source = a["x"]
    if candidate:
        block, width = candidate
        source = torch.randn(t, 5120, generator=gen).bfloat16().npu()
        c["kv_hidden"] = source
        blocks = torch.full((queries, width), -9, device="npu", dtype=torch.int32)
        a.update(candidate_blocks=blocks, candidate_block_size=block)
    ref = dg.mega_compressor(
        source if prefill else source.view(t, 1, 5120), c["wkv"], c.get("wgate"), state,
        c["cmp_norm_weight"], c.get("start_pos", cu[:-1] * group), a["positions"], a["slots"],
        trig, main, state_block_table=c.get("state_block_table"), cu_seqlens=c.get("cu_seqlens"),
        cu_compressed_seqlens=c.get("cu_compressed_seqlens", c.get("cu_seqlens")),
        cmp_ratio=ratio, start_pos_is_cu_k=ratio == 2)
    topk, _ = dg.index_prolog_paged_mqa_logits_topk(**dict(a, latent=ref, index_k_cache=index))
    if path == "prefill_c2" and length > 4096:
        topk = prefix_topk(dg, a, ref, index, length, group, page, prefer_lower_index=prefer_lower_index)
    if prefer_lower_index:
        c["prefer_lower_index"] = True
    if candidate:
        expected_blocks = blocks.clone()
        blocks.fill_(-8)
    got, latent = getattr(dg, "mega_full_index_" + path)(**a, **c)
    pairs = [(latent, ref), (c["cmp_kv_cache"], main), (a["index_k_cache"], index), (got, topk)]
    if candidate:
        pairs.append((blocks, expected_blocks))
    if state is not None:
        pairs.append((c["state_cache"], state))
    if direct is not None:
        # TopK alone can hide a missing scale store on short causal rows.
        for offset in range(0, rows, 256):
            sl = slice(offset, offset + 256)
            dg.index_prolog_k(
                latent=ref[sl], wk=a["wk"], norm_weight=a["norm_weight"],
                positions=a["positions"][sl], cos_sin_cache=trig, slots=a["slots"][sl],
                index_k_cache=direct, eps=a["eps"], is_neox=False)
        pairs.extend([(index, direct), (a["index_k_cache"], direct)])
    for actual, expected in pairs:
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("batch,width", [(54, 4), (56, 4), (64, 6)])
def test_rc3_decode_c1_buckets(dg, batch, width):
    check_fixed_index(dg, "decode_c1", batch, 8193, 128, candidate=(8, 1024),
                      decode_rows=batch * width)
