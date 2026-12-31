# Prefill C2 共享 Index K 的两个五合一入口

| Python 入口 | MQA 读取位置 | 共享输出 |
|---|---|---|
| `deep_gemm.mega_full_index_prefill_c2_nonpaged`（第 6 组） | 按请求拼接的连续 K 和 scale | dense_k、dense_sf |
| `deep_gemm.mega_full_index_prefill_c2_dense`（第 7 组） | 分页缓存 | dense_k、dense_sf |

两个入口分别 JIT 编译。两者都从分页缓存读取历史，生成新增的 2048 行，同时更新分页缓存和连续输出。已有的 `mega_full_index_prefill_c2` 入口可继续用于无需共享的调用和不支持的形状。

## 调用约定

限长序列 Prefill C2 生产层。当前验收范围是总 Q 为 4096、每请求正的 Q 长度为 128 的倍数、Page 为 64、TopK 为 512、RoPE 维度为 64、最长压缩后 KV 为 32768～65536、prefer_lower_index=True。常规回退由调用方在启动前选择。

设各请求本块结束时的压缩长度为 L[i]，N 为其总和。indices 对每条查询给出该请求在连续缓冲区中的起点，即前面各请求的 L 之和。context_lens 仍给出每条查询的有效可见长度。调用前在 CPU 端核对有效页映射、写入槽位、位置、连续偏移与容量。可共享只读历史页，写入页不能与其他请求冲突。

```python
# kwargs 使用原 Prefill C2 的关键字参数和上面约定的 indices。
fn = (deep_gemm.mega_full_index_prefill_c2_nonpaged if use_group6
      else deep_gemm.mega_full_index_prefill_c2_dense)
k = torch.empty((N, 64), device=kwargs["x"].device, dtype=torch.int8)
sf = torch.empty((N, 2), device=k.device, dtype=torch.int16)
args = dict(kwargs, prefer_lower_index=True, dense_k=k, dense_sf=sf)
topk, pre_rope_kv = fn(**args)
```

输出缓冲区需要连续、独立、容量覆盖所有请求。无需预填历史。实际部署可提前分配并在全部消费者读完后复用。调用发生后两个缓存及压缩状态可能已改变，不能在同一状态上重试另一个入口。
