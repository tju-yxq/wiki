---
title: SGLang 静态双池显存浪费实测（Qwen3.8-Flash-Next）
description: 在 AgentX Weka 256K 长上下文负载下，实测 SGLang 0.5.23 对 Qwen3.8-Flash-Next（BF16 TP8+EP8）静态划分 Linear/Mamba 状态池与 Full-Attention/QSA KV 池造成的显存浪费、Radix 缓存驻留与调度排队表现
---

# SGLang 静态双池显存浪费实测（Qwen3.8-Flash-Next）

> 实验状态：已完成第 1 轮默认静态比例基线实测（`mamba-full-memory-ratio = 0.9`、`concurrency = 8`、`duration = 120s`，`status = completed`、`complete = True`，共采集 2,305 条逐 rank 采样，解析错误 0）；高并发长窗口与同总显存比例对照尚待补齐。
>
> 运行环境：8 × NVIDIA A800-SXM4-80GB（`NSL-A800-2`，TP8 + EP8，驱动 `595.112.13` / CUDA `13.2`），SGLang `0.5.23`（`torch 2.14.1+cu130` + `HybridPoolLogger` 源码埋点），`Qwen3.8-Flash-Next`（BF16，336 GiB），AgentX `1.0.7`（本地 Weka 256K trace，seed 42，RadixCache 开启）。
>
> 统计口径：严格区分 **Warmup 高压缓存灌入阶段（0–151 s，87 条零延迟请求）** 与 **正式 Profiling 窗口（151–312 s，120 s 真实回放，完成 5 条请求）**；同时严格区分 `active`（运行中不可驱逐锁死）、`prefix_evictable`（Radix 可驱逐前缀缓存）与 `free`（连缓存都未使用的纯空闲搁浅显存），不将可驱逐前缀缓存混作活跃饱和。

## 一、实验背景与问题

以 `Qwen3.8-Flash-Next`（`Qwen4ExpForConditionalGeneration`）为代表的混合注意力模型在推理时多种缓存对象共存，单个对象的大小跨度约 **0.5 KB 至 8 MB**，且增长规律与生命周期各异：Full Attention / QSA 的 KV 与稀疏索引随上下文长度线性增长，而 Linear / Mamba / GDN 与 PLE 等循环状态按请求槽位固定大小分配、几乎不随上下文长度增长。

在 SGLang `0.5.23` 中，针对混合注意力模型存在两套显存管理机制：
- **统一底层 buffer（`--enable-unified-memory`）**：仅支持有限的三池组合 `[mamba, swa, full]`，且伴随地址映射（V2P translate）与数据搬移/压实开销；更重要的是，源码 `qwen4_exp.py:38` 明确禁止在 `Qwen3.8-Flash-Next` 上开启该选项（`raise ValueError("Qwen4-Exp does not support --enable-unified-memory yet")`）。
- **默认静态分池**：在引擎初始化阶段，根据 `--mamba-full-memory-ratio` 将剩余缓存显存静态切分给 **Linear/Mamba 状态池**与 **Full-Attention/QSA KV 池**（源码 `kv_cache_configurator.py:3351-3390`）：

$$\text{mamba\_budget} = \text{total\_rest\_memory} \times \frac{\text{mamba\_full\_memory\_ratio}}{1 + \text{mamba\_full\_memory\_ratio}}$$

在默认 `--mamba-full-memory-ratio 0.9` 下，Linear/Mamba 池直接划走 **47.4%**，Full-Attention/QSA 池划走 **52.6%**，启动后两池物理完全隔离、运行时无法互相借用。

本实验旨在真实长上下文多轮 Agent 负载下，实测并量化 SGLang 静态双池划分机制带来的**显存浪费**，回答两个核心问题：

1. 在 AgentX Weka 256K 负载下，SGLang 静态划分的两池预分配容量与真实显存需求偏离多大？有多少显存因无法跨池调配而长期处于搁浅浪费状态？
2. 这种池间显存压力不一致在突发高压期与稳态回放期分别对 Radix 前缀缓存驻留与调度排队产生了什么影响？

## 二、实验配置与统计口径

### 2.1 模型、引擎与硬件环境

| 配置项 | 参数与说明 |
|---|---|
| 服务器与 GPU | `NSL-A800-2`，8 × NVIDIA A800-SXM4-80GB（启动前校验 8 卡均 `< 10 MiB` 空闲） |
| 驱动与软件栈 | NVIDIA Driver `595.112.13` / CUDA `13.2`；PyTorch `2.14.1+cu130`；SGLang `0.5.23`（源码目录 `/root/yk/sglang` 可编辑加载） |
| 模型权重 | `Qwen3.8-Flash-Next`（`Qwen4ExpForConditionalGeneration`，BF16，131 分片，336 GiB） |
| 并行与算子 | TP8 + EP8；`--moe-runner-backend triton`；QSA 压缩索引强制 `page_size = 64`、BF16 indexer |
| 显存与静态划分 | `--mem-fraction-static 0.78`，`--mamba-full-memory-ratio 0.9`，`--max-running-requests 256`，RadixCache 开启 |
| 关键适配项 | `--no-ple-offload-embedding`（详见 §5.1 说明）；本轮未开启 MTP，KV cache 为默认 BF16 |
| 解析器配置 | `--tool-call-parser qwen3_coder`，`--reasoning-parser qwen3` |

### 2.2 负载数据与运行流程

客户端采用 `agentx-harness==1.0.7` 的 `agentx profile` 与本地 393 条 Weka 256K trace（`weka_trace`，`seed = 42`）。第 1 轮先以默认并发 `concurrency = 8`、`duration = 120s` 打通全链路并量化双池显存浪费：

- **Warmup 阶段（`00:55:50` – `00:58:12 UTC`，耗时 141.4 s；时间轴 `0–151 s` 含前 ~10 s 空载启动等待）**：AgentX 以零请求间隔、`max_tokens = 1` 向 8 条 lane 连续灌入 **87 条**长上下文轨迹请求预热缓存（全部成功，0 error）。
- **Formal Profiling 阶段（`00:58:12` – `01:00:52 UTC`，名义 120 s + 40 s grace）**：按真实 Weka trace 到达间隔回放；受限于 120 s 短窗口与 `c = 8` 轻载，共发出 6 条请求、完成 5 条、1 条因 grace 超时取消。
- **Drain 收尾**：压测结束后等待全部 8 个 TP rank 输出 `active = 0` 的干净样本后退出，全部 2,305 条采样通过恒等式校验。

### 2.3 统计口径：为什么不用「首次一池满时另一池空闲」

仅取“首次有一个池占满时另一个池的空闲大小”作为浪费度量存在两处硬伤：

1. **容易混淆 RadixCache 可驱逐缓存与活跃饱和**：SGLang 默认开启 RadixAttention，只要跑过数条长序列，`Full/QSA` 池就会被可驱逐前缀缓存（`prefix_evictable`）填到 ~100%；仅看总引用率无法区分“活跃请求打满”还是“历史前缀把空闲空间当缓存用满”。
2. **单点瞬时极值无法反映持续浪费**：Warmup 零延迟灌入与正式回放的负载特征不同，必须分阶段统计并对齐调度队列（`#queue-req`、`#running-req`）。

因此，本实验通过源码埋点 `HybridPoolLogger`（`SGLANG_HYBRID_POOL_LOG_INTERVAL=1`，无 GPU 同步开销）逐秒采集各 rank 上两池的 `capacity`、`free`、`referenced`、`active`（= `private + prefix_protected`）与 `prefix_evictable`，**以“在 Full/QSA 池已顶满或受限时，Linear/Mamba 池中连 Radix 缓存都未用上的纯空闲容量（搁浅显存）”作为 SGLang 显存浪费的核心量化指标**，并同时汇报按 `active` 口径核算的未用配额。

## 三、实测结果：SGLang 静态双池显存浪费量化

### 3.1 显存浪费核心汇总（默认 `ratio = 0.9`，单卡总缓存池 `17.814 GiB`，8 卡合计 `142.51 GiB`）

在 `--mem-fraction-static 0.78`、`--no-ple-offload-embedding` 下，每张 A800 权重（含 GPU 驻留 PLE）占 `43.24 GB`，剩余 `17.814 GiB/GPU` 按静态比例切分为 **Linear/Mamba 池 `8.481 GiB`（623 slots，47.6%）** 与 **Full/QSA 池 `9.333 GiB`（767,424 tokens，52.4%）**。实测各口径下的显存浪费如下：

| 显存浪费口径 | 单卡浪费 | 8 卡合计浪费 | 占 Linear 池比例 | **占两池总缓存显存比例** |
|---|---:|---:|---:|---:|
| **全程最小纯空闲浪费**（连 Radix 前缀缓存都装不满） | **6.575 GiB** | **52.60 GiB** | 77.5% | **36.9%** |
| **Warmup 高压期平均纯空闲浪费**（Full 池顶满、排队峰值 14） | **7.319 GiB** | **58.55 GiB** | 86.3% | **41.1%** |
| **Formal 窗口平均纯空闲浪费**（Full 池 Radix 持续 99.5% 驱逐） | **6.646 GiB** | **53.17 GiB** | 78.4% | **37.3%** |
| **Full 活跃峰值时刻纯空闲浪费**（Full 活跃 76.5% / 总引用 99.9%） | **6.983 GiB** | **55.87 GiB** | 82.3% | **39.2%** |
| **Active 活跃口径未用配额**（Linear 全程未被活跃请求使用） | **≥ 8.209 GiB** | **≥ 65.67 GiB** | 96.8% | **46.1%** |

### 3.2 两池静态配额与真实需求对照（单卡 TP0 口径，8 卡一致）

| 指标（单卡） | Linear / Mamba 池 | Full-Attention / QSA 池 | 错配倍率 / 搁浅规模 |
|---|---:|---:|---|
| 静态预分配容量（`capacity`） | **8.481 GiB**（623 slots） | **9.333 GiB**（767,424 tokens） | 静态分配比 **1 : 1.10** |
| 全程峰值总引用（`referenced` = active + evictable） | 1.906 GiB（**22.5%**，140 slots） | **9.331 GiB（100.0% 顶满）** | 总引用需求比 **1 : 4.9** |
| 全程峰值活跃锁死（`active`） | **0.272 GiB（仅 3.2%，20 slots）** | **7.136 GiB（76.5%，586,880 tokens）** | 活跃峰值需求比 **1 : 26.2** |
| 全程最小纯空闲（`min_free`） | **6.575 GiB（77.5% 全程闲置）** | **0.002 GiB（彻底见底）** | 8 卡全程至少 **52.60 GiB** 搁浅 |

*(注：组件明细中，`Linear` 池以 `conv_ssm` 为主体，单槽约 `14.43 MB`，外加 `ple_short_conv` 等；`Full/QSA` 池由 `kv`（`12,288 B/token`）与 `qsa_compressed`（`768 B/token`）构成。)*

### 3.3 分阶段统计：Warmup 高压突发期 vs 正式 120s 回放窗口

按 `agentx.log` 的精确时间戳将 283 个 TP0 采样点（覆盖 312.1 s）拆分为 Warmup（`0–151 s`，`n = 124`）与 Formal Profiling（`151–312 s`，`n = 159`）：

| 阶段 | 采样点 | Full/QSA `active` 均值 / 峰值 | Full/QSA `referenced` 均值 / ≥95% 占比 | Linear `active` 均值 / 峰值 | Linear 纯空闲浪费均值（占总池 / 8 卡合计） | 调度排队 `#queue-req` 均值 / 峰值 / >0 占比 |
|---|---:|---:|---:|---:|---:|---:|
| **Warmup（0–151 s，87 条零延迟请求）** | 124 | 1.153 / **7.136 GiB**（76.5%） | 7.240 GiB / 65.3% | 0.058 / **0.272 GiB**（3.2%） | **7.319 GiB/卡**（**41.1%** / **58.55 GiB**） | 4.90 / **14** / **82.3%** |
| **Formal Profiling（151–312 s，120 s 回放）** | 159 | 1.005 / **2.154 GiB**（23.1%） | 9.286 GiB / 100.0% | 0.080 / **0.163 GiB**（1.9%） | **6.646 GiB/卡**（**37.3%** / **53.17 GiB**） | **0.00** / **0** / **0.0%** |

### 3.4 双池占用与调度队列分阶段联动时序图

![SGLang 静态双池显存占用与调度排队分阶段时序图](/img/sglang/fig_run1_pool_imbalance.png)

结合三面板对齐时间轴可以看到：

1. **Warmup 突发高压期（`0–151 s`，虚线左侧）**：87 条长上下文请求集中涌入后，第 54 秒 `Full/QSA` 池触及 `9.33 GiB` 静态上限，同期下方等待队列 `#queue-req` 跃升至 **14** 并维持高位至 warmup 结束；其间 `Full/QSA` 活跃锁死最高达 `7.14 GiB`（76.5%），而中图 `Linear/Mamba` 池上方大片浅绿色区域（均值 `7.32 GiB/卡`、8 卡合计 **`58.6 GiB`**）完全闲置、无法被 Full 池借用。
2. **Formal Profiling 轻载回放期（`151–312 s`，虚线右侧）**：进入 120 s 正式窗口后，由于 `concurrency = 8` 且按真实间隔发包，`#queue-req` 全程为 **0**、`#running-req` 仅 0–2 条、`Full/QSA` 活跃占用均值 `1.01 GiB` / 峰值 `2.15 GiB`（23.1%，活跃期多在 `1.0–2.2 GiB`、尾段回落至 `0.5 GiB` 并归零），粉色区域维持 99.5% 来自 RadixCache 保留的可驱逐前缀。即便在轻载稳态下，`Full/QSA` 与 `Linear` 的活跃均值比仍达 **`12.5 : 1`**（`1.005 vs 0.080 GiB`）、总引用比达 **`5.1 : 1`**（`9.286 vs 1.835 GiB`），远偏离 `1.1 : 1` 的静态分配比。

*(参考端到端读数：正式 120 s 窗口完成 5 条长上下文请求，AgentX 报告 `output_token_throughput = 13.36 tok/s`、`TTFT P50 = 698.6 ms / P95 = 813.8 ms`、`ITL P50 = 59.7 ms`；因样本量过小且未饱和，仅作链路验收参考，不用于性能劣化结论。)*

## 四、核心结论

1. **SGLang 静态双池在 `Qwen3.8-Flash-Next` 上存在显著的池间搁浅显存浪费**：默认 `mamba-full-memory-ratio = 0.9` 下，Linear/Mamba 池全程至少有 **6.575 GiB/卡（8 卡 52.60 GiB，占两池总缓存显存 36.9%）** 连 Radix 前缀缓存都未用上；在 Warmup 高压期与正式回放期内，平均纯空闲浪费分别达到总缓存显存的 **41.1%（58.55 GiB）** 与 **37.3%（53.17 GiB）**。
2. **静态切分比与真实负载需求存在量级偏离**：两池静态配额接近对半（`1 : 1.10`），但真实长上下文负载下 Full/QSA 与 Linear 的活跃需求比高达 **12.5×（正式均值）至 26.2×（突发峰值）**，含前缀缓存总引用比亦达 **4.9×–5.1×**；Linear 池有 **96.8%** 的静态配额全程未被活跃请求使用。
3. **显存浪费直接压缩有效前缀缓存容量并提前触发排队边界**：由于两池物理隔离无法互借，总缓存池中近四成显存搁浅在闲置的 Linear 池内，直接把 `Full/QSA` 池可用于保留长前缀的容量压低了一半，使系统在突发高压或更高并发下更早撞上 Radix 驱逐与准入排队上限；且静态比例对并发度、上下文长度及是否开启 MTP 高度敏感，难以靠固定经验值一劳永逸配平。

## 五、实验说明、适用边界与后续计划

### 5.1 硬件兼容与环境适配边界

- **A800（SM80）FP8 算子限制**：实测确认 SGLang `0.5.23` 的 `Fp8MoEMethod`（MoE 专家层）及 QSA 稀疏注意力 `_compact_kv` 内核均依赖 `fp8e4nv`（SM89/SM90+），在 A800 上无法运行 `Qwen3.8-Flash-Next-FP8` 权重或 `--kv-cache-dtype fp8_e4m3`，故本实验采用 BF16 权重 + TP8/EP8 + BF16 KV。
- **宿主机共享内存约束与 `--no-ple-offload-embedding`**：`a800-2` 宿主机 377 GiB 内存中约 235 GiB 被其他容器的 `/dev/shm` 占用，默认 `--ple-offload-embedding`（CPU pinned）会在加载权重时触发宿主机 OOM；关闭 offload 将 PLE 权重留在 GPU 后稳定运行（单卡权重占 43.24 GB，总静态缓存池 17.81 GiB/卡）。该调整缩小了总缓存池绝对基数，但不改变两池静态切分比例失配与搁浅浪费的本质机制。
- **脚本与埋点修复**：本轮修正了 `/root/yk/sglang` 中 `hybrid_pool_logger.py` 对 `np.int64` 无法 JSON 序列化的缺陷，并将编排脚本的遥测停滞看门狗由 60 s 放宽至 600 s，避免长上下文首次 prefill 期间被误杀。
- **当前结论边界**：第 1 轮正式窗口仅跑了 `c = 8`、`120 s`（完成 5 条请求、`queue = 0`），**尚未在正式稳态窗口内将系统压入容量饱和区**，因此本报告严格就「SGLang 静态双池的显存浪费规模与需求错配」及「Warmup 突发期的排队现象」下结论，**暂不宣称已测得稳态端到端吞吐劣化百分比**。

### 5.2 下一步对照实验计划

| 实验阶段 | 目标配置 | 核心目的 |
|---|---|---|
| **小模型 1 分钟参数预检** | `Qwen3.8-Flash-Next-1.9B-A1.8B-small`（5.2 GiB，同 `Qwen4Exp` 架构） | 在上 336 GiB 大模型前，1 分钟内验证新启动参数（MTP3、新 `ratio`、日志口径）无报错 |
| **高并发长窗口实测** | BF16 TP8 + **MTP3（`NEXTN` 3 步）** + **`c = 16 / 20`** + 长窗口（`300–1800 s`） | 在正式窗口内将 Full/QSA 池压入真饱和区，实测高并发与投机解码下的显存浪费与排队 |
| **同总显存静态比例对照** | 固定 `--mem-fraction-static 0.78`，对比 `ratio = 0.9` vs **`0.15 ~ 0.20`** | 在总显存一分不加的前提下把搁浅的 Linear 显存还给 Full/QSA 池，直接量化静态显存浪费导致的**端到端吞吐与 TTFT 劣化** |
