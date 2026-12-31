# Fixed five-way paged index

Each entry point launches a mixed Cube/Vector kernel for the main KV
compressor, Index K projection and cache update, Index Q/W, paged MQA
logits and TopK. The kernel returns logical indices [T, 512] and the BF16
pre-RoPE tensor [S, 512]. It updates both caches in place and updates the
FP32 state ring only for C2. No additional projection of W is required.

| Python function in deep_gemm | T | S | Additional compressor metadata |
| --- | ---: | ---: | --- |
| mega_full_index_decode_c1 | 96 | 96 | start_pos [96] |
| [mega_full_index_decode_c2](../mega_full_index_decode_c2/README.md) | 96 | 96 | fixed 16 × 6, per-token start_pos, valid_token_mask and state_block_table |
| mega_full_index_prefill_c1 | 4096 | 4096 | cu_seqlens [B+1] |
| mega_full_index_prefill_c2 | 4096 | 2048 | cu_seqlens, cu_compressed_seqlens, start_pos = cu_seqlens_k, state_block_table [B] |

## Inputs and limits

Start with the dense keyword arguments of `index_prolog_paged_mqa_logits_topk`.
Omit latent, layout switches and candidates. Add wkv [512, 5120],
cmp_norm_weight [512], cmp_cos_sin_cache [N, 64], cmp_kv_cache and the
metadata above. C2 also requires wgate [512, 5120] and state_cache.
C1 has no gate, state or state block table. Use contiguous int32 metadata
and B between 1 and 16 for packed Prefill. Prefix sums start at zero.
For Prefill C2, the K prefix sums include history in raw token units.
The difference between adjacent K and Q lengths gives each request's
history length. Compressed Q prefix sums must describe exactly the
emitted rows for those histories. Do not pass per-request starts in
place of the K prefix sums.

Use Ascend 950 with 32 Cube cores, contiguous BF16 x [T, 5120], FP4 main
cache records of 288 bytes and index records of 68 bytes. The two caches
must have the same physical slot numbering and page size (64 or 128).
Use interleaved 64-channel main RoPE. Supply S valid compressed positions
and S slots, with unique nonnegative live slots. Decode C2 uses -1 on
non-emitting rows. State blocks must be exclusively owned by requests.

Supply context_lens [T, 1], indices [T] and block_table [T, pages_per_row]
for **every query**, including Prefill. The visible lengths count compressed
keys, exclude future keys and never exceed max_context_len. Repeated request
IDs must use the same page mapping. Caller-supplied device values are not
read back or validated on the host. See the [parity tests](../../tests/test_mega_full_index_fixed.py)
for complete examples.

## Scheduling and model boundary

The first barrier publishes the main pre-RoPE rows. In Decode the Q/W
Cubes can load weights and start MAD while the compressor finishes the
vector epilogue. Their first FIX waits for both vector subcores. K still
waits for the published rows before it reads the compressor output.
Prefill stages eight Q heads per band. The default K tile has 32 rows.
After the second barrier, MQA reads the updated physical cache, including
new tokens. When all positions qualify, the kernel still updates K and
can omit Q/W and scoring. For longer sequences it uses full-row or online
selection according to the supplied max_context_len.

Prefill C1 and C2 compact mode use M64 and two 64 KiB score slots per
vector subcore. The supplied max_context_len determines the layout.

| max_context_len | Queries per block | Key rows per vector subcore | TopK output scratch |
| --- | ---: | --- | ---: |
| 513–3072 | 16 | 8 × 3072 | 16 KiB |
| 3073–8192 | 8 | 4 × 8192 | 8 KiB |

Each vector subcore loads its weights once per block across KV splits.
It reduces the partial final tile into the same rows and selects only
the visible prefix. Two adjacent valid results can share a DMA.
An unpaired tail or a pair crossing the short-row threshold uses
individual stores. The selection rule and tie order are unchanged.

For 64-channel RoPE in compact mode, each Cube projects two 64-row K
tiles for C1 or one for C2 before starting Q/W. The two projection
slots in upper UB are disjoint from the norm weights and RoPE data.
Vector subcores finish 32 rows per tile and drain their stores before
reusing K storage. The combined layout fits in 208 KiB.

In the shared Index K writer, the contiguous-store mask covers every
row on a vector subcore, including all 64 rows for a 128-row tile.
Publish the scales for a contiguous run with a single DMA. For regression
tests, compare both caches against separate 256-row Index K calls.

With 64-token pages, each core takes a 32-query band at a time.
The assignment rotates by ten bands for each 1024-query wave.
C1 with 128-token pages rotates by eight bands. Each schedule splits
at request boundaries.
Rows with at most 512 visible keys get their indices directly, with
up to eight consecutive short rows per DMA. Blocks containing only
such rows skip MQA. C2 with 128-token pages handles short rows in
the MQA epilogue. In compact mode with a limit up to 1024 keys,
each Cube takes two mirrored 64-query bands from a group of 1024
queries. The first eight Cubes take bands (0,15), (1,14), through
(7,8). The other three groups repeat that assignment. A request
boundary inside a band still ends the current block. Larger limits
keep the contiguous range of 128 queries per Cube.

Outputs use sequence-local logical key IDs with INT_MAX padding. The
DeepInfer Prefill consumer needs a gathered-K offset (ks) and -1 padding.
Decode needs physical slots and -1 padding. Use the model's existing
conversion before consumption. These operator APIs do not enable model
dispatch. Keep separate paths for shared KV without a local projection,
candidate selection, context parallelism and unsupported shapes.
