# IndexerPrologueQw development status

| Item | Evidence |
| --- | --- |
| Specification | The [operator definition and design](README.md) records the API, frozen geometry, finite-input MXFP4 numerical contract and tensor layouts from the CANNBot DSL sample. |
| Reference structure | DeepGEMM’s `mega_gate` supplies the binding, JIT and mixed Cube/Vector kernel pattern. |
| Target | Ascend 950, `dav-3510`. The two GEMMs, FP32 accumulation and group quantization place the operator in the complex review tier. |
| Review scope | `harness.review=auto`. The semantic review covers the token count from `qr`, extra `x` rows, paired scales along K, interleaved tail RoPE, signed nibbles, tie-to-even and the all-zero scale byte. Cube and Vector reviews cover tile bounds, UB layout and cross-pipeline ownership. |
| Correctness suite | [Pytest cases](../../tests/test_indexer_prologue_qw.py) cover decode, aligned and partial token blocks, raw FP8 storage, preallocated outputs and rejected inputs. |
| Selected kernel | Up to 128 tokens with a 24-core or larger grid use 16 two-head Q tasks concurrently with W. T ≥ 256 reuses QR and RoPE across 16-head groups. The Vector epilogue converts each head to MXFP4 using round-to-odd BF16 magnitudes and hardware round-to-even E2M1. The W projection remains FP32 through scaling and store. |
| Device validation | All 12 pytest cases passed on physical card 7. The upstream oracle passed at T=1, 96, 257, 2048, 3073 and 4096. All three outputs at T=262144 passed a repeated-row boundary check. |
| Performance acceptance | T=96 and T=4096 are the priority workloads. The [benchmark protocol](README.md#performance-measurement) records packed-zero equivalence, tokenwise output checks and msprof Task Duration(us). See [性能实测](性能实测.md) and the [Ascend 950DT msprof CSV](../../benchmarks/indexer_prologue_qw_950dt_msprof.csv). |
| Additional test harness | `harness.test_gate=off` in the parent project's AGENTS.md. |
