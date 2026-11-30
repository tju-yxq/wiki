# SGLang 静态双池显存失衡实测（Qwen3.8-Flash-Next）

> 状态：2026-11-30 组会阶段性汇报（已完成第 1 轮完整实测：`status=completed`、`complete=True`、`2,305` 条逐 rank 采样、零解析错误；第 2 轮对标 vLLM 配置正在排队中）。

**一句话结论**：在 `Qwen3.8-Flash-Next` 上，SGLang 0.5.23 不支持 `--enable-unified-memory`，只能在初始化时按静态比例将 **Linear/Mamba 状态池**与 **Full-Attention/QSA token 池**切死、运行时无法互借。8×A800 + AgentX Weka 256K 长上下文实测（默认 `mamba-full-memory-ratio=0.9`、`concurrency=8`）表明：**Full/QSA 池在 84.8% 的时间内顶满 99.5%–100.0% 并引发调度排队（峰值排队 14 条），而同一时刻 Linear/Mamba 池有 79.7%–85.9%（单卡 6.76–7.28 GiB，8 卡合计 54.1–58.3 GiB）处于完全无法被借用的搁浅空闲状态。**

---

## 一、为什么做这个实验

以 `Qwen3.8-Flash-Next`（`Qwen4ExpForConditionalGeneration`）为代表的混合架构模型，同时存在两种增长规律截然不同的缓存状态：
- **Full-Attention / QSA 池**：按上下文 token 数线性增长；
- **Linear / Mamba / GDN / PLE 池**：按请求数 / 状态槽位固定大小分配，几乎不随上下文长度增长。

面对这种异构性，当前两大主流推理引擎走了两条相反的显存管理路线，而**两条路线都存在结构性显存浪费**：

| 引擎路线 | 管理机制 | 结构性显存浪费形态 |
|---|---|---|
| **vLLM 路线**（[前序实测](/notes/ai-infra/qwen38-kv-budget)） | **统一大池 + 统一物理块大小**：把不同 cache group 塞进同一种物理块，支持跨组动态共享 | **块内结构性浪费**（group gap + page padding，`c16` 实测驻留浪费占总池 **13.6%**、活跃峰值浪费 **7.55 GiB**） |
| **SGLang 路线**（本实验） | **物理分池 + 初始化静态按比例划分**：Linear 池与 Full/QSA 池物理隔离，初始化切死容量、运行时不可互借 | **池间静态切分失配（搁浅显存 / Stranded Memory）**：虽然没有块内 padding，但两池真实需求高度倾斜且随负载变化，导致一侧顶满阻塞排队、另一侧大片显存空转闲置 |

### SGLang 源码级依据
核查本实验 pin 的 SGLang `0.5.23` 源码确认：
1. `qwen4_exp.py:38` 硬性拒绝统一内存：`if cfg.enable_unified_memory: raise ValueError("Qwen4-Exp does not support --enable-unified-memory yet")`；
2. `kv_cache_configurator.py:3351-3390` 按静态比例切分剩余显存：
   $$\text{mamba\_budget} = \text{total\_rest\_memory} \times \frac{\text{mamba\_full\_memory\_ratio}}{1 + \text{mamba\_full\_memory\_ratio}}$$
   默认 `--mamba-full-memory-ratio 0.9` 时，Linear/Mamba 池直接分走 **47.4%**，Full/QSA 池分走 **52.6%**，启动后物理不可互借。

因此，本实验旨在补齐混合模型显存管理困境的另一半证据链：**实测并量化 SGLang 静态分池在真实长上下文 Agent 负载下的显存压力不一致程度及其对调度的直接冲击。**

---

## 二、做了什么（实验设置与量化方法）

### 2.1 环境与运行配置（第 1 轮：默认静态比例基线）

| 项目 | 实测配置 | 说明 |
|---|---|---|
| 硬件与驱动 | `NSL-A800-2`，**8 × A800-SXM4-80GB** | 驱动 `595.112.13` / CUDA `13.2`（`a800-1` 驱动 550 / CUDA 12.4 不满足 SGLang 0.5.23 `cu130` 要求） |
| 引擎与环境 | SGLang `0.5.23`（`torch 2.14.1+cu130`），AgentX `1.0.7` | 源码接入 `HybridPoolLogger`（`SGLANG_HYBRID_POOL_LOG_INTERVAL=1`） |
| 模型与并行 | `Qwen3.8-Flash-Next`（BF16，336 GiB），**TP8 / EP8** | SGLang 0.5.23 在 A800（SM80）上无 FP8 MoE 内核，故采用 BF16 权重 |
| 显存与静态比例 | `--mem-fraction-static 0.78`，`--mamba-full-memory-ratio 0.9` | `0.78` 为长上下文 prefill 留出 ~6 GiB/卡动态激活余量（`0.85` 会在 160k+ prefill 触发 CUDA OOM） |
| 关键适配 | `--no-ple-offload-embedding`，`--moe-runner-backend triton` | 宿主机共享内存被他任务占用 ~235 GiB，关闭 PLE CPU pinned offload 避免宿主机 OOM |
| 负载与压测 | AgentX `weka_trace`（393 条），**`concurrency=8`**，`duration=120s`，`seed=42` | RadixCache 开启、MTP 关闭、BF16 KV |

*（注：实测过程中同步修复了 `hybrid_pool_logger.py` 的 `np.int64` JSON 序列化报错，以及编排脚本 60s 遥测看门狗误杀首次长上下文 prefill 的问题。）*

### 2.2 为什么不用「首次一池满时另一池空闲」？——更严谨的量化口径
仅取“首次触顶瞬间”容易受单次毛刺干扰，且无法区分 RadixCache 缓存与真实运行阻塞。本实验采用**三层联动量化口径**：
1. **严格拆分占用类型**：利用 `HybridPoolLogger` 区分 `active`（运行中不可驱逐锁死）、`prefix_evictable`（Radix 可驱逐前缀缓存）和 `free`（连缓存都未用上的纯空闲）；
2. **瓶颈窗口时间加权搁浅显存（Stranded Memory）**：统计在三类瓶颈窗口内（Full 池总引用 `≥ 95%`、调度队列 `#queue-req > 0`、Full 池活跃 `≥ 50%`），Linear 池的**平均纯空闲容量（GiB/GPU 与 8 卡合计）**及占空比；
3. **调度与端到端联动**：将两池占用时间轴与调度日志的 `#queue-req`、`#running-req` 精确对齐，直接观测单池触顶引发排队阻塞的因果链。

---

## 三、实测结果（第 1 轮完整数据）

### 3.1 双池容量与占用总览（单卡 TP0 口径，8 卡完全一致）

| 维度（单卡） | Linear / Mamba 池 | Full-Attention / QSA 池 | 差距与含义 |
|---|---:|---:|---|
| 静态预分配容量（`mem=0.78, ratio=0.9`） | **8.481 GiB**（623 slots） | **9.333 GiB**（767,424 tokens） | 静态几乎对半切（47.6% vs 52.4%） |
| 峰值总引用（`referenced` = active + evictable） | 1.906 GiB（**22.5%**，140 slots） | **9.331 GiB（100.0% 打满）** | Full 池彻底顶满，Linear 仅用到两成 |
| **峰值活跃锁死（`active`）** | **0.272 GiB（仅 3.2%，20 slots）** | **7.136 GiB（76.5%，586,880 tokens）** | 真实活跃显存需求相差 **26 倍** |
| 全程最小纯空闲（`min_free`） | **6.575 GiB（77.5% 全程闲置）** | **0.002 GiB（彻底见底）** | 8 卡全程至少 **52.6 GiB** Linear 绝对闲置 |

### 3.2 三类瓶颈窗口的搁浅空闲显存量化

| 瓶颈窗口定义（共 283 个 profile 采样点，覆盖 312.1 s） | 占空比 | Full/QSA 均引用 / 均活跃 | 同期 Linear 平均纯空闲（搁浅显存） | 8 卡合计搁浅空闲 | 同期平均排队 |
|---|---:|---:|---:|---:|---:|
| **Full 池总引用 ≥ 95%**（触发 Radix 挤压/驱逐） | **84.8%**（240/283） | 99.5% / 12.1% | **6.759 GiB/卡**（占 Linear **79.7%** / 总池 **37.9%**） | **54.07 GiB** | 2.24 条 |
| **调度器出现排队（`#queue-req > 0`）** | **36.0%**（102/283） | 80.5% / 13.3% | **7.283 GiB/卡**（占 Linear **85.9%** / 总池 **40.9%**） | **58.26 GiB** | 5.95 条 |
| **Full 活跃峰值时刻（`active ≥ 50%`）** | 峰值点 | 99.9% / **76.5%** | **6.983 GiB/卡**（占 Linear **82.3%** / 总池 **39.2%**） | **55.87 GiB** | 6.00 条 |

### 3.3 双池占用与调度队列联动时序图

![SGLang 静态双池显存失衡与调度排队联动时序图](</img/sglang/fig_run1_pool_imbalance.png>)

从三面板对齐时间轴可以直观看到因果链：
- **上图（Full/QSA 池）**：运行仅 ~50 秒，Full/QSA 池便撞上 `9.33 GiB` 静态上限并在此后 **84.8% 的时间内持续贴顶 99.5%–100%**（峰值活跃锁死达 `7.14 GiB / 76.5%`）；
- **中图（Linear/Mamba 池）**：`8.48 GiB` 上限下方是一整片浅绿色的**搁浅纯空闲区（单卡 ~6.76 GiB，8 卡合计 54.1 GiB）**，真实活跃占用（深蓝）仅贴在底部 0.27 GiB 以内；
- **下图（调度队列）**：就在 **`t ≈ 53 s`** Full/QSA 池首次撞顶的同一秒，`#queue-req` 瞬间从 `0` 飙升至 **`14`** 并维持高位近 100 秒（全程 `queue > 0` 占 259/368 步，最大同时 running 仅 5 条）。

- **AgentX 端到端读数（120s 正式窗口）**：完成 5 条长上下文请求，`output_token_throughput = 13.36 tok/s`，`TTFT p50 = 698.6 ms / p95 = 813.8 ms`，`ITL p50 = 59.7 ms`。

---

## 四、核心结论与下一步

### 结论
1. **静态双池在真实长上下文 Agent 负载下存在严重显存压力错配**：默认 `mamba-full-memory-ratio=0.9` 下，Full/QSA 池长期顶满（84.8% 时间 ≥ 95%）且活跃峰值达 76.5%，而 Linear 池活跃峰值仅 **3.2%**，两池真实活跃需求相差 **26 倍**。
2. **显存搁浅直接转化为调度排队瓶颈**：由于两池物理隔离无法互借，在 Full 池顶满或出现等待队列的时段内，8 张卡上共有 **54.1–58.3 GiB**（占总缓存池 **37.9%–40.9%**）的 Linear 显存完全闲置搁浅，却眼看着请求排队积压（峰值排队 14 条）。
3. **补齐了“为什么需要动态零浪费异构显存管理”的双引擎证据链**：vLLM 的统一大块池带来**块内结构性浪费**，SGLang 的静态双池带来**池间搁浅失衡**；并且静态比例对负载（上下文长度、并发数、是否开启 MTP）高度敏感，无法靠单一固定比例一劳永逸解决。

### 下一步计划
1. **第 2 轮（对标 vLLM 生产配置，已在后台排队）**：保持 BF16 权重与 BF16 KV（实测确认 A800 SM80 不支持 QSA `fp8_e4m3` `_compact_kv`），开启 **MTP3（`NEXTN` 3 步，已验证 76s 加载完仅占 `0.73 GB/卡`）+ `concurrency=16` + `duration=300s`**，观测更高并发与投机解码下双池失衡的变化；
2. **第 3 轮（同总显存下的静态比例对照）**：固定 `--mem-fraction-static 0.78`，将 `--mamba-full-memory-ratio` 从 `0.9` 调降至 `0.15~0.20`（把搁浅的 ~6.5 GiB/卡还给 Full/QSA 池），直接量化出**“总显存一分不加、仅消除静态比例失配”带来的吞吐与 TTFT 提升幅度**。
