---
title: SGLang 静态双池显存失衡实测（Qwen3.8-Flash-Next）
description: 在 AgentX Weka 256K 长上下文负载下，实测 SGLang 0.5.23 对 Qwen3.8-Flash-Next（BF16 TP8+EP8）静态划分 Linear/Mamba 状态池与 Full-Attention/QSA KV 池后的真实占用、Radix 缓存驻留、搁浅空闲显存与调度排队表现
---

# SGLang 静态双池显存失衡实测（Qwen3.8-Flash-Next）

> 实验状态：已完成第 1 轮默认静态比例基线实测（`mamba-full-memory-ratio = 0.9`、`concurrency = 8`、`duration = 120s`，`status = completed`、`complete = True`，共采集 2,305 条逐 rank 采样，解析错误 0）；高并发长窗口对照与同预算比例扫描尚待补齐。
> 运行环境：8 × NVIDIA A800-SXM4-80GB（`NSL-A800-2`，TP8 + EP8，驱动 `595.112.13` / CUDA `13.2`），SGLang `0.5.23`（`torch 2.14.1+cu130` + `HybridPoolLogger` 源码埋点），`Qwen3.8-Flash-Next`（BF16，336 GiB），AgentX `1.0.7`（本地 Weka 256K trace，seed 42，RadixCache 开启）。
> 统计口径：严格区分 **Warmup 高压缓存灌入阶段（0–151 s，87 条零延迟请求）**与**正式 Profiling 窗口（151–312 s，120 s 真实回放，完成 5 条请求）**；同时严格区分 `active`（运行中不可驱逐锁死）、`prefix_evictable`（Radix 可驱逐前缀缓存）与 `free`（连缓存都未使用的纯空闲），不将可驱逐前缀缓存混作活跃饱和。
> 相关实验记录：[混合注意力 block size 实测](/notes/ai-infra/block-size-weekly)、[SWA/Full 模型 block size 实测](/notes/ai-infra/block-size-gemma4)、[Qwen3.8 KV 预算与吞吐实测](/notes/ai-infra/qwen38-kv-budget)。

## 一、实验背景与问题

前沿开源大模型（Qwen、Kimi、DeepSeek 等）已全面转向混合注意力架构：同一模型内多种缓存对象共存，单个对象的大小跨度约 **0.5 KB 至 8 MB**，且增长规律与生命周期各异——包括随上下文长度线性增长的 Full Attention KV 与稀疏索引（index key）、按请求固定大小分配的循环状态（`recurrent_state` + `conv_cache` / PLE 状态），以及滚动更新的 SWA / 压缩状态等。

围绕“如何管理多种异构缓存对象”，现有推理框架演化出两类主流方案，但各自都存在结构性缺陷：

| 方案路线 | 代表实现 | 核心机制 | 存在的结构性问题 |
|---|---|---|---|
| **统一页大小路线** | Jenga（SOSP'25） | LCM 最小公倍数两级分配 | 缓存对象多且尺寸不规则时，LCM 大页过大（如 Kimi K3 达 40 GB），加剧大页内部碎片 |
| **统一页大小路线** | vLLM（[前序实测](/notes/ai-infra/qwen38-kv-budget)） | 简单模型改 Full `block_size` 对齐；复杂模型按注意力类型分组打包、取 `max(group_size)` 为统一页大小 | `block_size` 不可控（尾部浪费、prefix 匹配粒度变粗）；分组打包带来明显**页内结构性浪费**（DeepSeek V4 Pro 除 main group 外利用率 70%–80%，Qwen3.8-Flash-Next 驻留浪费达 14.1%–19.0%） |
| **按类型分池路线** | SGLang 默认静态分池（**本实验**） | 初始化按比例为各缓存类型切分独立显存池 | **池间无法动态调配**：两池真实显存需求随负载剧烈倾斜时，一池已受限甚至迫使前缀缓存持续驱逐，另一池却大片显存空转搁浅 |
| **按类型分池路线** | SGLang `--enable-unified-memory` | 为有限三池 `[mamba, swa, full]` 提供共享底层 buffer | 存在 V2P 地址映射与数据搬移/压实（compaction）开销（且 PD 分离 KV 传输时会阻塞 compaction）；**且对 `Qwen3.8-Flash-Next`（`Qwen4Exp`）当前直接不支持** |

核查 SGLang `0.5.23` 源码确认：
1. `qwen4_exp.py:38` 显式禁止统一内存：`if cfg.enable_unified_memory: raise ValueError("Qwen4-Exp does not support --enable-unified-memory yet")`；
2. `kv_cache_configurator.py:3351-3390` 在初始化阶段按静态比例切分剩余显存：

$$\text{mamba\_budget} = \text{total\_rest\_memory} \times \frac{\text{mamba\_full\_memory\_ratio}}{1 + \text{mamba\_full\_memory\_ratio}}$$

在默认 `--mamba-full-memory-ratio 0.9` 下，Linear/Mamba 状态池直接分走 **47.4%**，Full-Attention/QSA 池分走 **52.6%**，启动后物理完全隔离、运行时不可互借。

在组内已通过 vLLM 实测验证「统一页路线存在 14%–19% 页内结构性浪费、且回收 10%–30% 显存在饱和并发下可带来 1.23×–1.87× 超线性吞吐收益」的基础上，本实验旨在补齐 **SGLang 静态分池路线**的实测证据，回答两个核心问题：

1. 在 AgentX Weka 256K 真实长上下文负载下，SGLang 静态双池的**预分配容量比**与**真实运行需求比**究竟偏离多大？有多少显存因无法跨池借用而处于搁浅空闲状态？
2. 这种显存压力不一致在突发高压与稳态回放阶段分别如何影响 Radix 前缀缓存驻留、调度排队与端到端性能？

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

客户端沿用 `agentx-harness==1.0.7` 的 `agentx profile` 与本地 393 条 Weka 256K trace（`weka_trace`，`seed = 42`），与前序 vLLM 实验保持同源数据。第 1 轮先以脚本默认并发 `concurrency = 8`、`duration = 120s` 打通全链路并摸底双池水位：

- **Warmup 阶段（`00:55:50` – `00:58:12 UTC`，耗时 141.4 s）**：AgentX 以零请求间隔、`max_tokens = 1` 向 8 条 lane 连续灌入 **87 条**长上下文轨迹请求以预热前缀缓存（全部成功，0 error）。
- **Formal Profiling 阶段（`00:58:12` – `01:00:52 UTC`，名义 120 s + 40 s grace）**：按真实 Weka trace 到达间隔回放；受限于 120 s 短窗口与 `c = 8` 轻载，该阶段共发出 6 条请求、完成 5 条、1 条因 grace 超时取消。
- **Drain 收尾**：压测结束后等待全部 8 个 TP rank 输出 `active = 0` 的干净样本后退出，全部 2,305 条采样通过恒等式校验。

### 2.3 统计口径：为什么不用「首次一池满时另一池空闲」

初版想法曾考虑用“首次有一个池占满时另一个池的空闲大小”来度量显存压力不一致，但该定义存在两处硬伤：

1. **混淆 RadixCache 可驱逐缓存与真实活跃饱和**：SGLang 默认开启 RadixAttention，只要跑过数条长序列，`Full/QSA` 池就会被可驱逐前缀缓存（`prefix_evictable`）填到 ~100%；仅看总引用率无法区分“正在运行的请求把池子撑爆”还是“历史前缀把空闲空间当缓存用满”。
2. **单点瞬间极值无法代表持续压力与阶段差异**：Warmup 零延迟突发灌入和正式稳态回放的负载形态完全不同，必须按阶段拆开并用时间轴对齐调度队列（`#queue-req`、`#running-req`）。

因此，本实验借助源码埋点 `HybridPoolLogger`（`SGLANG_HYBRID_POOL_LOG_INTERVAL=1`，无 GPU 同步开销）输出每个 rank 上两池的 `capacity`、`free`、`referenced`、`active`（= `private + prefix_protected`）与 `prefix_evictable`，**将 Warmup 与 Formal Profiling 严格分阶段统计**，并同时汇报纯空闲（`free`，连 Radix 缓存都没用上的搁浅显存）与非活跃容量（`capacity - active`）。

## 三、实测结果：双池静态分配与真实占用的结构性错配

### 3.1 静态预分配与全程极值总览（单卡 TP0 口径，8 卡完全一致）

在 `--mem-fraction-static 0.78`、`--mamba-full-memory-ratio 0.9`、`--no-ple-offload-embedding` 下，每张 A800 权重（含 GPU 驻留 PLE）占 `43.24 GB`，剩余可分配给两池的总静态容量为 **`17.814 GiB/GPU`**（8 卡合计 `142.51 GiB`）：

| 指标（单卡） | Linear / Mamba 池 | Full-Attention / QSA 池 | 对比关系 |
|---|---:|---:|---|
| 静态预分配容量（`capacity`） | **8.481 GiB**（623 slots） | **9.333 GiB**（767,424 tokens） | 静态分配比 **1 : 1.10**（47.6% vs 52.4%） |
| 全程峰值总引用（`referenced` = active + evictable） | 1.906 GiB（**22.5%**，140 slots） | **9.331 GiB（100.0% 顶满）** | Full 池总引用达 Linear 的 **4.9×** |
| 全程峰值活跃锁死（`active`） | **0.272 GiB（仅 3.2%，20 slots）** | **7.136 GiB（76.5%，586,880 tokens）** | 真实活跃需求峰值相差 **26.2×** |
| 全程最小纯空闲（`min_free`） | **6.575 GiB（77.5% 全程未用）** | **0.002 GiB（彻底见底）** | 8 卡全程至少 **52.60 GiB** Linear 绝对闲置 |

*(注：组件明细中，`Linear` 池以 `conv_ssm` 为主体，单槽约 `14.43 MB`，外加 `ple_short_conv` 等；`Full/QSA` 池由 `kv`（`12,288 B/token`）与 `qsa_compressed`（`768 B/token`）构成。)*

### 3.2 分阶段统计：Warmup 高压突发期 vs 正式 120s 回放窗口

按 `agentx.log` 的精确时间戳将 283 个 TP0 采样点（覆盖 312.1 s）拆分为 Warmup（`0–151 s`，`n = 124`）与 Formal Profiling（`151–312 s`，`n = 159`）：

| 阶段 | 采样点 | Full/QSA `active` 均值 / 峰值 | Full/QSA `referenced` 均值 / ≥95% 占比 | Linear `active` 均值 / 峰值 | Linear `free` 均值 / 占 Linear 比（8 卡合计） | 调度排队 `#queue-req` 均值 / 峰值 / >0 占比 |
|---|---:|---:|---:|---:|---:|---:|
| **Warmup（0–151 s，87 条零延迟请求）** | 124 | 1.153 / **7.136 GiB**（76.5%） | 7.240 GiB / 65.3% | 0.058 / **0.272 GiB**（3.2%） | **7.319 GiB/卡** / **86.3%**（**58.55 GiB**） | 4.90 / **14** / **82.3%** |
| **Formal Profiling（151–312 s，120 s 回放）** | 159 | 1.005 / **2.154 GiB**（23.1%） | 9.286 GiB / 100.0% | 0.080 / **0.163 GiB**（1.9%） | **6.646 GiB/卡** / **78.4%**（**53.17 GiB**） | **0.00** / **0** / **0.0%** |

在 Warmup 阶段 `Full/QSA` 活跃峰值时刻（`active = 7.136 GiB / 76.5%`、`referenced = 9.327 GiB / 99.9%`、`queue = 6`），同一时刻 `Linear` 池的 `active` 仅为 **`0.218 GiB`（2.6%）**，`free` 高达 **`6.983 GiB/卡`（82.3%，8 卡合计 `55.87 GiB`）**。

### 3.3 双池占用与调度队列分阶段联动时序图

![SGLang 静态双池显存占用与调度排队分阶段时序图](/img/sglang/fig_run1_pool_imbalance.png)

结合三面板对齐时间轴，两阶段的行为差异与显存错配特征一目了然：

1. **Warmup 突发高压期（`0–151 s`，虚线左侧）**：87 条长上下文请求集中涌入后，第 ~53 秒 `Full/QSA` 池迅速触及 `9.33 GiB` 静态上限，同期下方等待队列 `#queue-req` 瞬间跃升至 **14** 并维持高位至 warmup 结束；其间 `Full/QSA` 活跃锁死最高冲到 `7.14 GiB`（76.5%），而中图 `Linear/Mamba` 池上方大片浅绿色区域（均值 `7.32 GiB/卡`、8 卡合计 **`58.6 GiB`**）完全无法被 Full 池借用。
2. **Formal Profiling 轻载回放期（`151–312 s`，虚线右侧）**：进入 120 s 正式窗口后，由于 `concurrency = 8` 且按真实间隔发包，并发压力回落，`#queue-req` 全程为 **0**、`#running-req` 仅 1–2 条、`Full/QSA` 活跃占用稳定在 `1.0–2.2 GiB`（11%–23%）。此时 `Full/QSA` 的粉色区域之所以仍贴紧 `9.33 GiB` 上限（99.5%），是因为 RadixCache 将 warmup 遗留的前缀保留在可驱逐缓存中。
3. **两池真实需求比在两个阶段均严重偏离静态比例**：即便在轻载正式窗口中，`Full/QSA` 与 `Linear` 的**活跃均值比仍达 `12.6 : 1`**（`1.005 vs 0.080 GiB`）、**含前缀缓存总引用比达 `5.1 : 1`**（`9.286 vs 1.835 GiB`），而静态初始化比例却是近乎对半的 `1.1 : 1`（`9.333 vs 8.481 GiB`）——导致 `Linear` 池连前缀缓存都填不满（全程仅用到 ~22%，**8 卡仍有 53.2 GiB 纯空闲**），而 `Full/QSA` 池却被迫在 `9.33 GiB` 的狭小空间里反复驱逐历史前缀。

*(参考端到端读数：正式 120 s 窗口仅完成 5 条长上下文请求，AgentX 报告 `output_token_throughput = 13.36 tok/s`、`TTFT P50 = 698.6 ms / P95 = 813.8 ms`、`ITL P50 = 59.7 ms`；因样本量过小且未饱和，本读数仅作链路验收参考，不用于性能劣化结论。)*

## 四、机制归纳与对显存管理方案的启示

将本轮 SGLang 实测与前序 vLLM 实验（[Qwen3.8 KV 预算与吞吐实测](/notes/ai-infra/qwen38-kv-budget)）放在同一坐标系下，可以得出三条清晰的阶段性结论：

1. **静态比例划分与长上下文 Agent 负载存在量级上的结构性错配**：在默认 `mamba-full-memory-ratio = 0.9` 下，SGLang 将近一半（47.6%）的静态显存切给了 Linear/Mamba 池，而实测中 Linear 池活跃峰值仅占 3.2%、含 Radix 缓存峰值仅占 22.5%，导致 **77.5%–86.3% 的 Linear 池显存（8 卡合计 53–59 GiB，占总缓存池约 38%–41%）全程搁浅闲置**。
2. **即便在未触发活跃 OOM 的轻载区间，静态分池也在静默压缩前缀缓存容量**：在多轮长上下文 Agent 负载中，Prefix Cache 命中率是决定吞吐的核心中介变量（vLLM 并发 20/24 实测已证明命中率从 90% 跌至 55% 会直接引发吞吐雪崩）。SGLang 将总缓存池腰斩给闲置的 Linear 池，直接把 `Full/QSA` 池可用于保留历史前缀的上限压低了一半，使系统在更低的并发度下就提前撞上 Radix 驱逐边界。
3. **补齐了双引擎两难困境的证据链**：vLLM 统一页路线通过强行统一物理块避免了池间搁浅，却付出了 14%–19% 的块内结构性浪费；SGLang 静态分池路线消除了块内 padding，却付出了 ~38%–41% 总缓存池级别的池间搁浅代价，且静态比例对并发度、上下文长度与是否开启 MTP 高度敏感，无法靠单一经验值一劳永逸配平。这直接支撑了后续**基于虚拟内存 API（VMM）或动态跨池重分配的零浪费异构显存管理方案**的研究动机。

## 五、实验说明、适用边界与后续计划

### 5.1 硬件兼容与环境适配边界

- **A800（SM80）FP8 算子限制**：实测确认 SGLang `0.5.23` 的 `Fp8MoEMethod`（MoE 专家层）及 QSA 稀疏注意力 `_compact_kv` 内核均依赖 `fp8e4nv`（SM89/SM90+），在 A800 上无法运行 `Qwen3.8-Flash-Next-FP8` 权重或 `--kv-cache-dtype fp8_e4m3`，故本实验采用 BF16 权重 + TP8/EP8 + BF16 KV。
- **宿主机共享内存约束与 `--no-ple-offload-embedding`**：`a800-2` 宿主机 377 GiB 内存中约 235 GiB 被其他容器的 `/dev/shm` 占用，默认 `--ple-offload-embedding`（CPU pinned）会在加载权重时触发宿主机 OOM；关闭 offload 将 PLE 权重留在 GPU 后稳定运行（单卡权重占 43.24 GB，总静态缓存池 17.81 GiB/卡）。该调整缩小了总缓存池绝对基数，但不改变两池静态切分比例失配的本质机制。
- **脚本与埋点修复**：本轮修正了 `/root/yk/sglang` 中 `hybrid_pool_logger.py` 对 `np.int64` 无法 JSON 序列化的缺陷，并将编排脚本的遥测停滞看门狗由 60 s 放宽至 600 s，避免长上下文首次 prefill 期间被误杀。
- **当前结论边界**：第 1 轮正式窗口仅跑了 `c = 8`、`120 s`（完成 5 条请求、`queue = 0`），**尚未在正式稳态窗口内将系统压入容量饱和区**，因此本报告仅就「静态容量与真实需求的结构性错配」及「Warmup 高压突发期的单池排队与搁浅显存」下结论，**暂不宣称已测得稳态端到端吞吐劣化百分比**。

### 5.2 下一步对照实验计划

| 实验阶段 | 目标配置 | 核心目的 |
|---|---|---|
| **小模型 1 分钟参数预检** | `Qwen3.8-Flash-Next-1.9B-A1.8B-small`（5.2 GiB，同 `Qwen4Exp` 架构） | 在上 336 GiB 机械盘大模型前，1 分钟内验证新启动参数（MTP3、新 `ratio`、日志口径）无报错 |
| **第 2 轮（对标 vLLM 高压配置）** | BF16 TP8 + **MTP3（`NEXTN` 3 步）** + **`c = 16 / 20`** + 长窗口（`300–1800 s`） | 在正式窗口内将 Full/QSA 池压入真饱和区，实测高并发 + 投机解码下的两池失衡与排队 |
| **第 3 轮（同总显存比例对照）** | 固定 `--mem-fraction-static 0.78`，对比 `ratio = 0.9` vs **`0.15 ~ 0.20`** | 在总显存一分不加的前提下把搁浅的 Linear 显存还给 Full/QSA 池，直接量化静态比例失配导致的**端到端吞吐与 TTFT 劣化** |
