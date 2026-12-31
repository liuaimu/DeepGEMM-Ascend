# Mega Full Index Decode C2

`deep_gemm.mega_full_index_decode_c2` combines fixed NextN C2 compression,
index K, index Q/W, paged MQA logits and sorted TopK in one mixed kernel
on Ascend 950 with 32 Cube and 64 Vector cores. It has its own JIT entry.
This path targets dense layers that produce both main and index KV from
the same batch. Keep the existing path for shared KV, candidate blocks,
sparse attention, variable verification lengths and unsupported shapes. See [fixed five-way paths](../mega_full_index_fixed/README.md) for C1 and Prefill.

## RC3 paged Decode

Use the engine's fixed draft count plus one for the decode_width keyword.
The paged C1 and C2 paths accept a physical row count T from 32 to 384
in multiples of four. T includes graph padding. The specialized C2 path
is retained for T=96 with decode_width=6. Other paged C2 shapes use the
grouped entry with one state owner per live request. Each request occupies
a contiguous run of at most decode_width rows with consecutive positions.
The separate non-paged Decode entry still requires the original 96-row shape.

## Input contract

Start with the keyword arguments for
`index_prolog_paged_mqa_logits_topk`. Omit `latent`, candidate arguments
and layout options. Use logical DATA | SF pages and TopK 512.
Pass the following compressor arguments in the same call.

| Argument | Contract |
| --- | --- |
| `x` | Shared contiguous BF16 [T, 5120] |
| decode_width | 4 or 6 (default 6). T=96 with width 6 requires 16 groups of six, including whole padding groups |
| `wkv`, `wgate` | Separate contiguous BF16 [512, 5120] projections |
| `cmp_norm_weight`, `norm_eps` | BF16 [512] and main RMSNorm epsilon |
| `state_cache` | FP32 ring with more than six entries per block. DeepInfer layout [blocks, ring, 2, 512] stores gate first |
| `start_pos`, `valid_token_mask`, `state_block_table` | Raw positions int32 [T], validity bool [T], block IDs int32 [T] |
| `positions`, `slots` | Compressed RoPE positions int32 or int64 [T] and physical slots int32 [T] shared by the two caches |
| `cmp_cos_sin_cache` | Main interleaved RoPE table FP32 [N, 64] |
| `cmp_kv_cache` | Main uint8 [pages, page, 1, 288] with the same physical mapping as the index cache [pages, page, 1, 68] |

Use a uniform validity flag and state block within each request. Active
requests must own disjoint state blocks. Set slots to -1 for inactive
and non-emitting rows. Emitting rows have odd raw positions. Supply valid
RoPE indices and unique live slots. The caller owns these value invariants.
The host checks tensor metadata without reading device values.

The index arguments `norm_weight`, `eps`, `is_neox` and `cos_sin_cache`
remain independent of the main compressor. Context lengths must include
only keys visible to each query. Repeated request IDs must have consistent
page tables.

## Outputs and scheduling

The function returns `(logical_topk_indices, pre_rope_kv)`, int32 [T, 512]
and BF16 [T, 512]. Padding uses INT_MAX. It updates the state ring, main
KV cache and index K cache in place. Logical indices still need the model's
usual slot conversion.

V2.1 overlaps Q/W input transfers and Cube projection with the compressor
Vector epilogue. Q/W depends only on the original inputs and weights.
On Q/W cores the first wait (flag 9) runs on FIX, so both Vector lanes
must publish completion before the first write to shared UB. Index K
still waits on MTE2 before loading pre-RoPE rows from GM. The K-only
path keeps the same wait. The second barrier (flag 10) publishes the
updated index cache and Q/W before selection.

A paired diagnostic on Ascend 950 (page size 64, 100 measured rounds)
reduced median time through the second barrier from 24.35 to 21.28 us
at 32771 keys. This estimate uses instrumented kernel variants. The
unmodified V2.1 kernel measured 63.36 us on the same workload on device 7,
compared with 66.65 us for V2.

The mixed SIMT kernel reserves 208 KiB of dynamic UB.
Q/W uses a conversion tile at 176 KiB. The whole-row scheduler assigns
three queries to each of 32 cores for the fixed 96-row input. With six
consecutive rows per request, both halves use the same page mapping.

* Up to 512 visible keys, update K and return all visible positions.
* From 513 to 8192 keys, use the original M=32 compact full-row selector.
* Above 8192 keys, use M=64. Process two queries per MAD tile, followed
  by a one-query tail. A single Vector function processes the pair using
  two independent 16-bit valid counts (0 to 512). Each row retains its
  own threshold and wide index state. The two rows use scratch serially.
  The online selector reserves a 4 KiB VF stack.

V2.2 changes scheduling above 8192 keys only. Each Vector subcore loads
its query weights once per query block. The score reduction returns its
UB slot to FIX as soon as it has generated the logits. TopK then reads
the logits while Cube can refill that score slot. On 64-token pages the
second subcore handles all KV scale packing, with one UB buffer per KV
stage. It normally owns one query while the first subcore owns two.
With 128-token pages the direct scale path remains in use.

On Ascend 950, 32771 keys and 64-token pages, median kernel time fell
from 63.42 to 60.99 us on device 6 and from 63.48 to 60.93 us on device 7
(100 measured iterations per build with msprof). At 4096 keys the
difference was under 0.1 us on each device.

V2.3 uses the existing stable position selection on the last pass. It
gathers and interleaves the two halves of each selected index directly,
skipping threshold calculation and candidate writeback. For rows up to
512 candidates, it retains the existing order and INT_MAX padding.
The packed output occupies 2048 bytes of the row's retired key buffer.
MTE3 can drain one row while Vector processes the next. A fence protects
row reuse at the next query block. The exit handshake drains the last DMA.

Paired Decode requests cache retention for paged KV data and scales.
The Cube side prefetches the page-table line four splits ahead when the
target split exists. The page mapping and logical order are unchanged.

At 32771 keys, median kernel time changed from 61.00 to 59.99 us
on device 6 and from 60.97 to 59.94 us on device 7. The latter repeated
at 59.94 us. P90 ranged from 60.23 to 60.31 us across the three runs.
These are synthetic operator timings, with 100 samples per run.

The paired dispatch is enabled only by the fixed Decode C2 kernel.
Other MQA callers retain per-row selection.

## Verification

Build the extension first. On an allocated device run
`python -m pytest -q tests/test_mega_full_index_decode_c2.py`.
Each parity case compares all three mutations and both returned tensors
against separate `mega_compressor` and `index_prolog_paged_mqa_logits_topk`
launches with zero tolerance. This checks composition against those kernels.
End-to-end model accuracy and performance require separate evaluation.
