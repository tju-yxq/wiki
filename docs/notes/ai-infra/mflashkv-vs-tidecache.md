---
title: MFlashKV vs. TideCache Streamer：跨层传输与分层加载机制深度对比
description: 从模型与硬件底座（Base）差异出发，厘清 MoE / 块稀疏 / 混合模型、L2 与 L3 搬运动机、SSD 带宽对账、CPU 与 GPU 发起的底层控制流以及 CUDA Graph 兼容机制，系统拆解 TideCache Streamer 与 MFlashKV 两条跨层 KV 传输路线，含 7 个内嵌交互图解。
---

# MFlashKV vs. TideCache Streamer：跨层传输与分层加载机制深度对比

多轮 Agent 推理场景下，单个会话的 KV Cache 动辄膨胀到数十 GiB，并发暂停的会话累积起来甚至高达数十 TB，GPU HBM 早已装不下全部历史状态。2026 年底几乎同期出现的两篇代表作，分别是 MIT HAN Lab 等提出的 **TideCache**（[arXiv:2611.26619](https://arxiv.org/abs/2611.26619)）与 MiniMax 等提出的 **MFlashKV**（[arXiv:2612.09588](https://arxiv.org/abs/2612.09588)），它们不约而同地将目光投向了 **Decode 阶段的逐层异步加载（layer-wise offloading / streaming）**：在生成每个 token 时，一边算前面的层，一边把后续层需要的 KV 提前搬进 GPU。

但只要拆开底层实现就会发现，两套系统长得完全不一样。这不是“在同一个底座上谁比谁高级”，而是**两者的 Base（模型前提、硬件底座与能否改模型）从一开始就不一样**，后面所有的工程差异都是顺着各自的 Base 逐级倒逼出来的。

本文按这条因果主线做系统拆解，每个核心环节均配有内嵌动态交互图解（共 7 个），可直接点击切换步骤或拖动参数验证。

---

## 一、先定底座（Base）：为什么两条路线从一开始就不一样？

### 1.1 两篇论文的 Base 对照

| Base 维度 | TideCache Cache Streamer | MFlashKV |
| :--- | :--- | :--- |
| **模型 Base** | **混合模型**（少量全局稠密层 + 大量 Mamba / 线性 / SWA 层），**黑盒不改模型** | **全层块稀疏注意力模型**（MiniMax-M4，3T 级 68 层），**白盒可改架构重训** |
| **存储与硬件 Base** | 单机超级芯片（GH200 / GB300），**HBM + Host DRAM（L1–L2）**，手握 ~200 GB/s NVLink-C2C | 多节点 PD 分离集群 + 400G RoCEv2 + 32 盘分离式 NVMe SSD 池，**跳过 DRAM 直接做 HBM + SSD（L1–L3）** |
| **要解决的规模** | 单机 HBM 塞不下并发长前缀，用 L2 DRAM 把有效全局 KV 容量扩到 ~1.7× | 多轮暂停会话达 10–20+ TB，连单机 4 TB DRAM 都装不下，必须下沉到 PB 级 L3 SSD |

### 1.2 先厘清三个容易混淆的概念：MoE、块稀疏、混合模型

口语里经常把“稀疏模型 / 稠密模型”混为一谈，其实 **MoE、块稀疏注意力、混合模型** 改的是 Transformer 里完全不同的位置：

- **MoE（混合专家）**：稀疏的是每层下半部分的 **FFN 权重**（如 256 个专家选 8 个），省的是参数计算量，和历史 KV Cache 无关。事实上，TideCache 测试的 Ring-2.6-1T、GPT-OSS-120B 与 MFlashKV 测试的 MiniMax-M4，在 FFN 侧全都是 MoE 模型。
- **块稀疏注意力（Block Sparse Attention）**：稀疏的是每层 **Attention 读取的历史 KV**。历史 token 按固定长度打包成块（如 16 token 一块），每层先用索引器打分，只读 Top-k 块；**但全量历史 KV 必须保留不能删**（因为下一轮可能翻到很早之前的块），只是可以存到便宜的 SSD 里按需读。
- **混合模型（Hybrid Model）**：改的是**跨层排布**。大部分层直接换成固定状态的 Mamba / 线性注意力 / 滑动窗口（SWA），只留少数几层做全局稠密注意力。两个全局层之间天然夹着多层便宜层。

点击下方交互图顶部的按钮，可以单独高亮或并排对比三种改动位置：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/00-model-base.html" style="width:100%;height:470px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

### 1.3 一条因果链串起全部分歧

确定了模型 Base，后面四步设计全部顺理成章：
1. **搬什么不同**：TideCache 的全局层是稠密注意力，每层要搬**整段连续历史前缀**；MFlashKV 每层只搬 Top-128 中未命中的**零散 4 KiB 小块**。
2. **何时知址 → 谁发起 I/O**：TideCache 步前就知道全部前缀地址，可以由 **CPU 在 CUDA Graph 外面发拷贝**；MFlashKV 要算到第 $\ell-2$ 层才由 GPU 动态算出未命中列表，必须 **全 GPU 自己发起单边 RDMA** 才能保住 CUDA Graph。
3. **重叠窗口从哪来**：TideCache **白嫖混合模型自带的 BSL 间隔**，零改模型；MFlashKV 层间没有免费间隔，只能靠**继续训练 2 层前瞻**硬造 1.5 层窗口。
4. **GPU 显存怎么放 → 决定瓶颈**：TideCache 用 VMM 别名映射到 2 个无状态物理槽，**每步全量重搬**，瓶颈在 **CPU–GPU 带宽**；MFlashKV 用全局精确 LRU 留住热块（稳态命中 **91.5%**），只搬 ~8.5% 未命中块，瓶颈转为 **最差层小随机读延迟与 IOPS**。

---

## 二、为什么要搬运数据？SSD 带宽真的跟得上吗？

GPU 计算核心做 Attention 时，KV 必须在 HBM 里，而多轮 Agent 的历史 KV 不能丢（丢了下一轮就得重新 Prefill）。在这个共同前提下，两篇论文的搬运动机与带宽账本完全不同。

### 2.1 TideCache：用空闲的 NVLink-C2C 带宽，换取更高的 HBM 并发度

- **传统 HiCache 为什么会卡死并发？**
  HiCache 是 SGLang 内置的多级前缀缓存（L1 HBM → L2 Host DRAM → L3 外部存储）。多轮 Agent 对话中，历史轮次的 KV 本来就已经由 HiCache 备份在主机 DRAM 里。传统做法是请求到达时，**一次性把全部 $L$ 层历史前缀从 Host DRAM 恢复到 HBM 里常驻**，直到本轮生成结束才释放。当上下文拉长到 64K，全局 KV 池很快被占满，新请求即使有界状态池还有空位也被卡在队列外（论文图 3 中 Ring-2.6-1T 在 64K 下并发被锁死在 17 个）。
- **为什么说 Decode 期间外部通道是闲着的？**
  Decode 每步只生成 1 个新 token，算力需求很小，但必须把全部激活权重和 KV 从**卡内 HBM** 搬进计算核心算一遍，属于典型的 **HBM 访存受限**。以万亿级模型 Ring-2.6-1T 为例，单步 Decode 耗时高达 **57 ms**。在这 57 ms 里，GPU 外部连接 Host DRAM 的 **NVLink-C2C（Chip-to-Chip，芯片到芯片直连）** 几乎完全空闲。按 GB300 实测 ~200 GB/s 算，这 57 ms 内白白可以悄悄搬进约 **11.4 GB** 的 KV，完全不拖慢卡内计算。
- **TideCache 的取舍**：不再让流式请求的 $L$ 层前缀常驻 HBM，只在 GPU 上留 $M=2$ 个物理槽（显存占用降到 $2/L$），每步利用空闲的 C2C 带宽把 Host DRAM 里的前缀按层流式搬进来、算完即覆写。

### 2.2 MFlashKV：砍掉 DRAM 层，直接对账 SSD 带宽

- **为什么不用 Host DRAM 当 KV 缓存层？**
  论文第 2 节实测 DeepSWE 编程 Agent 轨迹：单个中位会话占 **5.48 GB** KV，而因工具调用暂停的会话也必须保留 KV。按利特尔法则，一个两节点服务单元需要承载 1,700–4,000 个会话，总 KV 高达 **9.4–21.9 TB**，是单台服务器最大 4 TB DRAM 的 **2.4–5.5 倍**；而且 DRAM 单位字节成本约为 NVMe SSD 的 **22 倍**。因此 MFlashKV 直接砍掉 L2 DRAM 缓存层，只做 **HBM + 分离式 SSD 池** 两级（存储节点的 DRAM 只开极小的有界 NVMe 队列暂存槽，队列深度 256 仅占约 1 MiB，与历史长度无关）。
- **直接读 SSD，带宽真的跟得上吗？算一笔真实账本：**
  - **需求侧（论文第 6.1 节，单卡 64 并发长上下文）**：每个请求 8 个投机解码 token，去重后每层约选 300 个不同块。经过全局精确 LRU（稳态平均命中 **91.5%**，最繁忙层 **89.3%**）过滤后，**最繁忙层**平均每步只需从 SSD 读 **3.1K 个块**（P99 为 4.3K）。每块正好 **4 KiB**（16 token × 256 B FP8），所以最繁忙层每步总读取量只有 **$3.1\text{K} \times 4\text{ KiB} \approx 12.4\text{ MB}$**（P99 约 **17.2 MB**）。摊到单步 Decode 时间里，单卡实际需要的持续读带宽只有 **十几到二十几 GB/s**。
  - **供给侧（论文第 3 节与表 1）**：每张 GPU 配 400G RoCEv2 网卡（单向理论 **50 GB/s**）；后端是 4 个存储节点共 **32 块 NVMe SSD** 按 4 KiB 条带化。实测 GPU 直发 4 KiB 随机读时，**每 8 块 SSD 就能跑到 28.2 MIOPS（约 110 GB/s）**，32 块盘聚合随机读带宽超 **400 GB/s**。最繁忙层的 3.1K 个块条带化打散到 32 盘上，每块盘单层读不到 100 个页；批量读 64 个块仅需 **137 µs**，而 MiniMax-M4 单层解码本身要算 **~800 µs**，因此能轻松藏进第 $\ell-1$ 层窗口（实测读停顿仅占解码总时间的 **1.7%**）。

MFlashKV 带宽能跟上，靠的是**四层瘦身**（块稀疏砍掉 99.8% 历史 + FP8 4 KiB 页对齐消除读放大 + 全局 LRU 再砍掉 90%+ 读取 + 32 盘条带化批量直读）；而 TideCache 每步全量重搬没有前两层瘦身，所以只能待在高带宽 L2，下不到 L3。

---

## 三、全景对照与开源边界（截至 2026-12-17 核实）

点击下方交互图顶部的 4 个维度按钮，可以同步高亮两边对应的核心模块：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/01-overview.html" style="width:100%;height:425px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

| 对比维度 | TideCache Cache Streamer（L1–L2） | MFlashKV 跨层传输（L1–L3，跳过 DRAM） |
| :--- | :--- | :--- |
| **目标模型** | 混合模型（全局稠密层 + Mamba / 线性 / SWA） | 块稀疏注意力模型（MiniMax-M4，3T 级 68 层，前 4 层稠密） |
| **模型改动** | **零改动模型**（黑盒透明） | **深度协同设计**（2 层前瞻继续训练 + 4× Softmax Pool FP4 索引 + 16-token 4 KiB 页对齐） |
| **跨层传什么** | 被选中流式请求的**整段历史前缀**（连续大块） | 索引器选出的 Top-128 块中 **HBM 未命中的块**（4 KiB 离散小块） |
| **地址何时确定** | **解码步开始前完全确定**（Host 调度器已知地址） | **解码步运行中动态确定**（GPU 算到第 $\ell-2$ 层 MoE 前才产出未命中列表） |
| **重叠窗口来源** | **模型固有结构**：相邻全局层之间夹着的多层 BSL + 上一全局层 | **改模型硬造 1.5 层窗口**：$A_\ell = T^{\text{MoE}}_{\ell-2} + T^{\text{layer}}_{\ell-1}$ |
| **GPU 显存形态** | **无状态双槽 + VMM 别名映射**：$L$ 层映射到 $M=2$ 槽，**用完即覆写** | **有状态全局精确 LRU 池**：单卡跨层跨请求共享 4 KiB 槽，**稳态命中 91.5%** |
| **传输发起方** | **CPU 发起**：Host 合并区间，图外调 `cudaMemcpyBatchAsync` | **全 GPU 发起（两端零 CPU 介入数据路径）**：`issue` 敲门铃退出，`finish` 合并收页 |
| **CUDA Graph 兼容** | **图外动态拷贝 + 图内固定 1-warp Flag 握手**（`Free` / `Ready`） | **I/O 内核直接捕获进图内**（块表、LBA、槽号全在设备内存） |
| **物理链路与瓶颈** | **带宽受限**：GH200/GB300 NVLink-C2C（单卡 ~211 GB/s，4 卡 ~182–192 GB/s） | **最差层延迟 & IOPS 受限**：400G RoCEv2 + 32 盘条带化（单页 40 µs，批均摊 2.1 µs） |
| **开源核实** | 截至 2026-12-17 尚未开源 | [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)（MIT）：开源了底层 GPU/NPU 直读 SSD 的 I/O 引擎、内核模块 `mflashkv_target.ko` 及独立 **CUDA PureLRU 库（`lru/cuda/`，12.13 新增）**，12.15 已合入 Ampere/A800 与 Ada 本地 NVMe 支持及昇腾 950 AIV 支持；**2 层前瞻索引器、Softmax Pool 与 vLLM/SGLang 集成仍未开源** |

---

## 四、为什么一个用 CPU 发起，一个必须全 GPU 发起？

发起一次跨设备数据搬运，控制面必须提供搬运描述符 `(src, dst, bytes)` 并提交给 DMA / 网卡 / NVMe 控制器。两者的分水岭在于**控制面数据依赖方向**。

### 4.1 TideCache：纯粹的 `CPU → GPU` 单向控制流
- 流式请求的前缀存在 Host DRAM 的哪些页，在 `cudaGraphLaunch` 之前就已经在 Host 内存里全部确定，不依赖本步 GPU 算出的任何激活值。
- Host 线程先在图外 H2D 流提交第 1、2 层拷贝，调一次 `cudaGraphLaunch` 启动整张解码图，再顺次在图外入队第 $3\dots L$ 层的动态拷贝；图内只捕获固定地址的 `Free` / `Ready` 标志位轮询核（1 warp）。
- 全程 CPU 不需要从 GPU 读回任何数据，零 `D2H` 同步，每层只有少量合并后的大块连续传输，CPU 开销可忽略。

### 4.2 MFlashKV：若改由 CPU 发起，会在三个地方同时卡死
MFlashKV 的未命中列表 `miss_list[0..M-1]`（含 `{ssd_id, lba, dst_hbm_slot}`）是 GPU 算到第 $\ell-2$ 层跑完 Indexer 和 Planner 后，才在**设备显存**里动态算出来的。如果让 CPU 来发起 SSD 读请求：
1. **CUDA Graph 碎成 66 段**：CPU 必须每层等 Planner 跑完，做一次 `cudaMemcpy(D2H)` + `cudaStreamSynchronize` 把 `miss_list` 拷回主机，再发射下一段子图，同步与发射气泡直接吃光 1.5 层窗口。
2. **异步 CPU 调度失效**：现代引擎靠 CPU 领先 GPU 一步准备下一 batch；一旦 CPU 每层被拉回当前步的关键路径等 `miss_list`，异步调度彻底失效。
3. **4 KiB 小随机读打满 CPU 核**：论文图 3(b) 实测，主机 CPU 驱动 8 块本地 SSD 做 4 KiB 随机读，到 20.6 MIOPS 就吃满了 **42.4 个等效 CPU 核**；跨节点再叠加远端 CPU 代理中转，两端 CPU 会直接饱和。

因此 MFlashKV 把控制面完全留在 GPU 设备内存里，`Planner → issue → ... → finish → SparseAttn` 经固定设备内存缓冲区传参，全部捕获进同一张 CUDA Graph。需要注意的是，这并不意味着机器里“完全不用 CPU”：**CPU 只是从逐次 I/O 数据路径里被彻底摘出去了**，初始化、队列与 RDMA 注册、故障恢复以及引擎外层的异步 batch 调度依然由 CPU 完成。

点击下方标签对比三种方案（含“稀疏场景硬用 CPU 发起”的反面教材）：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/05-cuda-graph.html" style="width:100%;height:325px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

---

## 五、逐层微观拆解与重叠窗口

### 5.1 TideCache：CUDA VMM 别名映射双槽覆写

TideCache 在启动期用 `cuMemMap` 把流式区 $L$ 个全局层的虚拟地址按 $(\ell-1) \bmod 2$ 固定别名映射到仅 2 个物理槽（槽 A、槽 B），物理显存占 $2/L$，同时完整保留 SGLang 原有的逐层张量接口。但槽位无状态，每步跑完后前层已被覆盖，下一解码步必须从头重搬：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/02-vmm-aliasing.html" style="width:100%;height:520px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

### 5.2 MFlashKV：全 GPU 单边 RDMA 敲远端 NVMe 门铃

存储侧 `mflashkv_target.ko` 接管 NVMe 控制器后，将 SQ、CQ、暂存槽以及 4 字节 SQ 尾门铃 / CQ 头门铃直接注册暴露给 RDMA。解码侧拆成两个独立 GPU 内核：
- **`issue` 内核**：拼出 64 字节 NVMe Read SQE，经 DOCA GPUNetIO 发一条 3 步单边 RDMA 链（写远端 SQ → 8 字节回读保序 → 带栅栏写 4 字节 SQ 尾门铃直达 SSD 控制器），随后立刻退出释放 SM。
- **`finish` 内核**：消费前提交第二条融合单边 RDMA 链，同时读回 CQ 条目并带栅栏把 4 KiB 页从远端暂存槽直接拉进预留的 HBM 槽（省一次 RTT），校验后写 CQ 头门铃回收。

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/03-gpu-nvme-rdma.html" style="width:100%;height:535px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

### 5.3 重叠窗口：白嫖 BSL 间隔 vs. 硬造 1.5 层前瞻窗口

TideCache 直接利用混合模型相邻全局层间的 BSL 计算间隔；MFlashKV 通过继续训练将第 $\ell$ 层索引器抽取点前移至第 $\ell-2$ 层 MoE 前（`2-M`），打开 $A_\ell = T^{\text{MoE}}_{\ell-2} + T^{\text{layer}}_{\ell-1}$ 的 1.5 层窗口，前半段填满专家并行 MoE 的 all-to-all 通信空闲期，后半段用完整第 $\ell-1$ 层掩盖远端 SSD 读取：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/04-timeline.html" style="width:100%;height:370px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

---

## 六、带宽、命中率与有效容量上界：现场算账

两套方案分别对应两类容量扩展上界：

1. **TideCache（总带宽受限上界）**：设全局层数为 $L$、每层每行字节数为 $b$、单步解码耗时为 $T$、持续带宽为 $\mathrm{BW}$、安全余量系数 $\eta < 1$，则单步最多可隐藏的流式总行数 $C$ 与相对有效容量增益 $r$ 为：
   $$C = \frac{\eta\,\mathrm{BW}\,T}{L\,b}, \qquad r = \frac{C\,(1 - M/L)}{D}$$
2. **MFlashKV（最差层延迟 / IOPS 受限上界）**：要求每层的选择与拉取分别落在各自窗口内，瓶颈由**最繁忙层**的批量未命中读延迟决定：
   $$T^{\text{sel}}_\ell \le T^{\text{MoE}}_{\ell-2}, \qquad T^{\text{fetch}}_\ell \le T^{\text{layer}}_{\ell-1}$$

点击下方预设按钮（如对比 **A800 PCIe 4.0** 与 **GB300 C2C**）或拖动滑块，可以实时观察硬件带宽与 LRU 命中率对两套方案的影响：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/06-simulator.html" style="width:100%;height:420px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

---

## 七、延伸思考：混合模型 + L3 SSD 的空白交集

把两篇论文放在「模型类型 × 存储层级」的坐标系里，可以直观看到一个尚未被充分覆盖的交集：

| | L2 Host DRAM（高带宽、低容量） | L3 SSD 池（低成本、大容量） |
| :--- | :--- | :--- |
| **混合模型（自带 BSL 间隔）** | **TideCache**：零改模型、借 BSL 间隔掩盖 L2 密集流式；但每步全量重搬，强依赖超级芯片 C2C | **空白机会区**：复用混合模型固有跨层间隔（免重训模型）+ 引入跨步全局 LRU / 稀疏按需拉取（压低 L3 流量，摆脱 C2C 依赖） |
| **纯稀疏模型（无免费间隔）** | **HiSparse / ECHO**：HBM 放热块、DRAM 放全量；DRAM 贵 ~22× 且单机 ≤4 TB 扩不动 | **MFlashKV**：重训 2 层前瞻 + GPU 直发 RDMA 读 SSD 池；门槛高（需模型训练协同） |

对于面向混合架构的三级缓存（HBM → DRAM → SSD）系统设计，这两篇论文恰好提供了**联合建模 L3 实际有效容量**的两条硬约束：

1. **总带宽约束（来自 TideCache）**：单步跨层未命中搬运总字节受限于 $L \cdot A_{\text{miss}} \cdot b \le \eta\,\mathrm{BW}_{L3}\,T_{\text{step}}$；
2. **最差层延迟与 IOPS 约束（来自 MFlashKV）**：并发与驱逐不均时，最繁忙层的批量 SSD 拉取耗时 $T^{\text{fetch}}_\ell(\max_\ell \text{miss}_\ell, \text{IOPS}_{L3})$ 必须落在相邻全局层的有界状态层计算间隔 $T^{\text{gap}}_\ell$ 内。

只有同时满足这两条约束，L3 的物理存储容量才能真正转化为不拖慢 TPOT 的**实际生效容量**。
