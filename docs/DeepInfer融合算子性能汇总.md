# DeepInfer 融合算子性能汇总

重点场景为 Decode 96 token 和 Prefill 4096 token，覆盖 DeepGemm-Ascend 的 8 个融合算子。现场基线取自 `a5_16_200:/home/l00833134/00Agent/DeepInfer/data` 的 Decode、Prefill 工作簿，分别含 601、1102 条设备任务。融合后数据来自同机 Ascend 950DT 的单算子采集。表内耗时均为 **µs**，仅计设备任务执行时间。[原始模型工作簿](../benchmarks/indexer_prologue_qw_deepinfer_data.zip) · [MQA、MHC/Gate 逐任务明细及融合路由采样](../benchmarks/deepinfer_fusion_report_evidence.zip)

## 两个目标场景总览

下表箭头左侧是模型现场耗时，右侧是独立融合核耗时。“缺同形状”表示缺少能与该次现场调用对照的融合核 duration。共享投影、不同分块和不同输出配置会改变对照范围。仓库版本为 `387ab91`。清单中两处分页 MQA 按仓库的分页稠密、分页稀疏两个入口统计。

| 新算子 | Decode · 96 token | Prefill · 4096 token | 对照范围 |
| --- | --- | --- | --- |
| IndexerPrologueQw | W32 **33.312 → 9.579**；W1056 **47.318 → 9.579** | W1056 **611.682 → 67.062** | 现场含主 Q 及部分 KV 的共享计算；融合核仅算 index Q/W |
| IndexPrologK | 页长 64 **7.971 → 6.109**；页长 128 **8.644 → 5.838** | 页长 64 **14.398 → 12.762**；页长 128 **20.986 → 17.976** | 按实际 K 行数、压缩率和基准页长对齐；四组现场耗时比分别为 **1.305×、1.481×、1.128×、1.167×** |
| MQA Logits + TopK | 现场走分页路径 | 直接链 **17.640/块**，**547.626/层**；缺同分块融合实测 | 三层各有 32 个 Q=128 块；现场使用 FP4 |
| Sparse MQA Logits + TopK | 现场走分页稀疏路径 | 四次均在紧凑段 **Q=1**，两项合计 **10.174**；缺 Q=4096 样本 | 单列紧凑段，防止把单 token 成本计入 4K |
| Paged MQA Logits + TopK | 直接链 **58.925**；候选源五项合计 **127.492**；缺 Q=96 融合实测 | 现场走非分页稠密路径 | 候选源还要输出候选块，直接链的融合算子仅输出 token 索引 |
| Paged Sparse MQA Logits + TopK | FIRST **73.847**；REUSE **39.199**；缺 Q=96 融合实测 | 现场走非分页稀疏路径 | 两项为稀疏 logits 与 token TopK；索引还原、物理槽转换另计 |
| MegaCompressor | 含共享投影 **29.314**；96×1 融合 **27.929 / 23.200**，16×6 融合 **33.329 / 25.884** | 含共享投影 **141.712**；1×4096 融合 **122.947 / 122.563** | 融合值依次为 FP4 / FP8 缓存；工作簿未标缓存格式和 B×S |
| MegaMHC + MegaGate | **18.976 → 15.045**（40 对现场任务） | **210.751 → 235.665**（20 对现场任务） | H=5120、384 个专家、top‑6；独立基准与现场的输出和路由配置有差异 |

**结果判断。** IndexPrologK 在四组形状上均低于现场两任务合计。MegaMHC + MegaGate 在同输入基准中，Decode 和 Prefill 均约快 1.13×；其中 Prefill 融合值高于模型现场串联值 24.914 µs。各算子的现场基线存在共享任务，尤其是 Q/W 和 compressor 共用 W1056 投影，不能将各行节省量相加推算整模加速。

## IndexerPrologueQw 与 IndexPrologK

**Q/W。** 同一次 index 层调用先加总各任务的 `Duration(us)`，再跨调用取中位数。W32 直接产生 index 权重，W1056 同时计算 1024 个 KV 通道和 32 个 index 权重。联合 Q-B 投影还产生主 Q 的 32768 列。融合核保留 FP32 投影至 RoPE、返回 FP32 W，模型路径的中间 Q 和 index W 为 BF16。[逐项实测与口径](indexer_prologue_qw/仿真与优化.md) · [原始融合采集](../benchmarks/indexer_prologue_qw_sim_950dt_op_summary.zip)

| 阶段及 W 宽度 | 现场调用 | W 投影 | Slice | Cast | 联合 Q-B | Index Q RoPE + MXFP4 | 现场合计 | 独立融合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode 96，W32 | 5 | 5.161 | — | — | 22.054 | 6.258 | 33.312 | 9.579 |
| Decode 96，W1056 | 3 | 14.633 | 2.005 | 1.462 | 22.358 | 7.230 | 47.318 | 9.579 |
| Prefill 4096，W1056 | 3 | 109.585 | 4.841 | 3.951 | 451.552 | 41.999 | 611.682 | 67.062 |
| Prefill 紧凑段 1，W32 | 5 | 4.029 | — | — | 17.677 | 7.852 | 29.597 | 6.328 |

两行 Decode 共用 T=96 的独立融合结果。以同计算契约的 cannbot-dsl 为对照，T=96 为 11.614 → 9.579 µs（1.212×），T=4096 为 74.497 → 67.062 µs（1.111×）。[同板对照明细](../benchmarks/indexer_prologue_qw_sim_950dt_msprof.csv) · [T=1 补测](../benchmarks/indexer_prologue_qw_t1_950dt_op_summary.zip)

**K。** 现场链为 K 投影与归一化、RoPE、量化、缓存写入的融合尾段。行数按压缩率推定，基准页长按 128 除以压缩率匹配。Prefill 即使压紧了后续 Q，K 分支仍可处理全量 KV。融合后使用最新 Cube/Vector 重叠实现，31 次重放。现场及同输入基准均按任务 duration 求和，排除了两次发射之间的间隙。[现场行号与压缩率](../benchmarks/index_prolog_k_deepinfer_model.csv) · [优化版逐次任务耗时](../benchmarks/index_prolog_k_cv_950dt_traces.zip)

| 阶段 | K 行数 / 页长 | 现场次数 | K 投影 | K 变换与写入 | 现场合计 | 同输入复现的原链 | 优化融合 | 现场合计 / 融合 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode 96 | 96 / 64 | 3 | 3.510 | 4.269 | 7.971 | 7.385 | 6.109 | 1.305× |
| Decode 96 | 96 / 128 | 1 | 3.843 | 4.801 | 8.644 | 7.463 | 5.838 | 1.481× |
| Prefill 4096 | 2048 / 64 | 3 | 4.808 | 9.674 | 14.398 | 18.567 | 12.762 | 1.128× |
| Prefill 4096 | 4096 / 128 | 1 | 6.382 | 14.604 | 20.986 | 26.827 | 17.976 | 1.167× |

## 四种 MQA Logits + TopK

下表按原始发射顺序配对。直接链和稀疏链的合计只含 logits 与 token TopK。候选源合计另外含两个块最大值任务及一次块 TopK。最右列保留下游仍要执行的设备工作。FIRST 构建稀疏 KV 快照，REUSE 读取快照并用本次 Q 重新打分。[现场逐调用与 Excel 行号](../benchmarks/deepinfer_fusion_report_evidence.zip)

| 现场路径 | 次数 | Logits | Token TopK | 候选块处理 | 每次合计 | 后续工作 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Decode，分页稠密直接链 | 3 | 42.705 | 16.220 | — | 58.925 | 物理槽转换 4.345 |
| Decode，分页稠密候选源 | 1 | 75.645 | 18.697 | 块最大值 3.874 + 8.506，块 TopK 20.770 | 127.492 | 物理槽转换 4.662 |
| Decode，分页稀疏 FIRST | 1 | 60.959 | 12.888 | — | 73.847 | 索引还原 4.313，物理槽转换 4.169 |
| Decode，分页稀疏 REUSE | 3 | 26.779 | 12.589 | — | 39.199 | 索引还原 3.529，物理槽转换 5.124 |
| Prefill 4096，非分页稠密直接链 | 96 块 / 3 层 | 10.899 | 6.647 | — | 17.640 | 完整 Q 需覆盖每层 32 块 |
| Prefill 紧凑段，非分页稠密候选源 | 1 | 8.195 | 3.948 | 块最大值 3.836 + 3.673，块 TopK 2.947 | 22.599 | Q=1 |
| Prefill 紧凑段，非分页稀疏 | 4 | 7.235 | 2.939 | — | 10.174 | 索引还原 2.422，Q=1 |

**4K 的实际分块。** 前三层各有 32 次稠密 logits。每块 Q 尺度转置的输入前导维均为 4096，对应 32 头 × 128 个查询；K 尺度的前导维为 2048。三层 logits + token TopK 各自累计 **557.354、540.068、547.626 µs**，层中位数为 **547.626 µs**。统计排除了尺度转置、缓存加载及等待。第 753 行起进入单查询候选源，随后四次稀疏调用也属于紧凑段。Decode 的元数据准备同样单独执行，例如首次分页稀疏调用前的第 335 行为 34.633 µs。

**融合后的实测范围。** 下表给出仓库在 Q=128、KV=32768、FP4、32 头、D=128、k=512 的受控设备采集，供核对融合核本身的成本。稀疏行在此档有 8192 个候选。Q、有效 KV、页表、候选分布和排序契约共同决定工作量，不能把这里的融合耗时直接填入上面的模型现场列。[分页稠密采集](../benchmarks/paged_mqa_logits_topk_950dt_kernel.csv) · [非分页稀疏采集](../benchmarks/sparse_mqa_logits_topk_950dt_kernel.csv) · [分页稀疏采集](../benchmarks/paged_sparse_mqa_logits_topk_950dt_kernel.csv)

| 独立路径 | Logits | DeepSelect | 同输入串联 | 融合后 | 串联 / 融合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 非分页稀疏 | 24.098 | 12.440 | 36.501 | 26.736 | 1.365× |
| 分页稠密 | 45.891 | 15.386 | 61.261 | 50.689 | 1.209× |
| 分页稀疏 FIRST | 27.631 | 12.468 | 40.360 | 29.408 | 1.372× |
| 分页稀疏 REUSE | 15.997 | 12.434 | 28.526 | 18.718 | 1.524× |

非分页稠密实现已有整次 Q=4096、FP8、全可见 KV 的 NPU event 网格，未提供与上述 FP4 分块相匹配的融合设备 duration。DeepInfer 调用要求按索引排序、越界填 −1；稠密 Prefill 还传入索引偏移。仓库非分页稠密接口返回行内无序相对索引，短行填 INT32_MAX。分页及稀疏接口支持按索引排序；仍需保留候选源、还原及物理页转换的输出语义。[稠密基准的计时与形状](../benchmarks/mqa_logits_topk_950dt.md) · [融合入口](../csrc/apis/attention.hpp)

## MegaCompressor

C2 路径每阶段各出现三次。W1056 投影的 1024 列服务主 KV，另外 32 列服务 index 分支。下表把共享投影完整列出，同时给出只覆盖投影后主 KV 的小计，便于判断融合范围。[模型阶段与 Excel 行号](../benchmarks/mega_compressor_deepinfer_model_profile.csv)

| 模型阶段 | 共享投影 | 更新 ring | C2 加权压缩 | RMSNorm、RoPE、量化及写缓存 | 投影后三项 | 含投影四项 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode 96 | 14.633 | 7.503 | 3.048 | 4.504 | 14.798 | 29.314 |
| Prefill 4096 | 109.585 | 4.087 | 18.585 | 9.177 | 32.354 | 141.712 |

| 优化融合实测 | FP4 缓存 | FP8 缓存 | 输出压缩行数 |
| --- | ---: | ---: | ---: |
| Decode 96×1 | 27.929 | 23.200 | 48 |
| Decode 16×6 | 33.329 | 25.884 | 48 |
| Prefill 1×4096 | 122.947 | 122.563 | 2048 |

融合值从原始 `comparison/optimized-*/kernels.csv` 的 16 次单任务 duration 复算。相同的 96 个 token 在不同 B×S 拆分下耗时不同；现场还缺少缓存量化格式，因而无法为 Decode 或 Prefill 给出唯一速度比。[原始逐核采集](../benchmarks/mega_compressor_950dt_breakdown_raw.zip) · [实现与形状说明](mega_compressor/timings.md)

## MegaMHC + MegaGate

`mega_mhc_gate` 在一次设备任务内完成 shifted mHC，并用归一化后的 BF16 激活做专家路由。在模型工作簿内，按同一路径上连续的 mHC → Gate 配对，限定 384 个路由专家、top‑6。Decode 排除了后段 3 对 128 专家任务；Prefill 排除了 gather 后的 20 对紧凑段任务。[算子入口](../csrc/apis/mega_mhc.hpp) · [同输入校验与测量脚本](../tests/test_mega_mhc_gate.py)

| 阶段 | 现场对数 | 现场 mHC | 现场 Gate | 现场合计 | 同输入独立串联 | 同输入独立融合 | 同输入加速 | 现场合计 / 独立融合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode 96 | 40 | 10.050 | 8.897 | 18.976 | 16.941 | 15.045 | 1.126× | 1.261× |
| Prefill 4096 | 20 | 155.271 | 55.939 | 210.751 | 266.623 | 235.665 | 1.131× | 0.894× |

独立采集使用物理 6 号卡、H=5120、384 专家、top‑6、BF16 输出及测试路由参数。按 `bench_msprof` 的设备 duration 先取每个采集批次的均值，再对批次取中位数；串联按同一批次的 mHC 和 Gate 配对相加。T=96 每路 4 批、每批 25 次，T=4096 每路 2 批、每批 17 次。现场 mHC 输出特化和 Gate 的路由映射配置与该基准有差异。4K 的受控对照证明该基准内融合有效；模型接入后的耗时仍待同配置采集。[板端原始采样与来源](../benchmarks/deepinfer_fusion_report_evidence.zip)

## 数据与复核

远程源工作簿已与归档核对 SHA-256。现场合计均按每次调用内求和后取中位数；分别对各小算子取中位数再相加可能得到不同结果。Index-K 的原有汇总中另有含间隙的链路跨度，MegaCompressor 的原有文档中另有图回放 event 耗时，本报告统一采用设备任务 duration。所有“现场合计 / 独立融合”仅表示两组采集的耗时比。整模收益需要在相同输入、路由、KV 状态和输出配置下接入后复采。

| 可复核数据 | 内容 |
| --- | --- |
| [DeepInfer 模型工作簿](../benchmarks/indexer_prologue_qw_deepinfer_data.zip) | Decode SHA-256 以 `6098f48e` 开头，Prefill 以 `0942d355` 开头；含 Q/W 原始工作簿和任务明细 |
| [本报告逐任务明细](../benchmarks/deepinfer_fusion_report_evidence.zip) | `model/mqa_and_mhc_gate_tasks.csv` 保留现场 MQA、候选处理和目标形状 mHC/Gate 的 Excel 行号；`board/` 保留与本报告路由数据对应的三个设备采样 JSON |
| [Index-K 优化版采集](../benchmarks/index_prolog_k_cv_950dt_traces.zip) | `optimized/index_prolog_k_950dt_samples.csv` 的 `task_sum_us`，仅取 `production` 和 `fused` 路径 |
| [MegaCompressor 优化版采集](../benchmarks/mega_compressor_950dt_breakdown_raw.zip) | `comparison/optimized-*/kernels.csv` 的 `us`，每次调用一个设备任务 |
