---
title: MFlashKV vs. TideCache Streamer：跨层传输与分层加载机制深度对比
description: 从架构、VMM 别名双槽、GPU 直发 NVMe-over-RDMA、逐层重叠窗口、CUDA Graph 兼容到带宽/延迟上界，系统拆解 MFlashKV（L3 稀疏按需）与 TideCache Cache Streamer（L2 密集流式）两条跨层 KV 传输路线，含 6 个内嵌交互图解。
---

# MFlashKV vs. TideCache Streamer：跨层传输与分层加载机制深度对比

多轮 Agent 推理场景下，单个会话的 KV Cache 动辄膨胀到数十至数百 GiB，GPU HBM 早已装不下全部历史状态。2026 年底几乎同期出现的两篇代表作，分别是 MIT HAN Lab 等提出的 **TideCache**（[arXiv:2611.26619](https://arxiv.org/abs/2611.26619)）与 MiniMax 等提出的 **MFlashKV**（[arXiv:2612.09588](https://arxiv.org/abs/2612.09588)），它们不约而同地将目光投向了 **Decode 阶段的逐层异步加载（layer-wise offloading / streaming）**：利用前面层的计算时间，把后续层需要的 KV 提前搬进 GPU。

表面上看两者的思路高度相似，但只要拆开底层数据路径就会发现，它们实际上代表了**两条截然不同的工程路线**：

- **TideCache Cache Streamer**：面向**混合架构模型**的 **L2（主机 DRAM → GPU）密集流式管道**。地址在解码步开始前就完全确定，靠 **CUDA VMM 别名映射双槽位 + CPU 图外发起 + 持久化 Flag 握手**兼容 CUDA Graph，核心瓶颈是 **CPU–GPU 带宽**。
- **MFlashKV 跨层传输**：面向**块稀疏注意力模型**的 **L3（跨节点分离式 SSD 池 → GPU）按需稀疏预取**。地址在解码步中途才由 GPU 动态算出，靠 **继续训练的 2 层前瞻 + 全局精确 LRU 池 + 全 GPU 发起单边 RDMA（`issue`/`finish` 分离内核）**把整条 I/O 链路直接捕获进 CUDA Graph，核心瓶颈是**小随机读延迟与 IOPS**。

本文围绕这两套跨层传输机制做系统拆解，每个核心环节均配有内嵌交互图解，可直接点击切换步骤或拖动参数验证。

---

## 一、一条因果链看懂：为什么两条路线会分道扬镳？

两篇论文面对的其实是**同一个痛点**：长上下文 + 高并发下，GPU HBM 装不下全部 KV Cache，必须把冷 KV 放到 GPU 外面（主机 DRAM 或 SSD），在 Decode 每生成一个 token 时**一边算前面的层，一边把后面层需要的 KV 提前搬进 GPU**。

但两套系统最后长得完全不一样，根源只有一个：**服务的模型类型不同，决定了“每层搬什么”，后面所有的工程设计都是被这一步逐级倒逼出来的**：

1. **起点：模型不同 $\rightarrow$ 搬的数据形态不同**
   - **TideCache**面向**混合模型**（少量全局注意力层 + 大量 Mamba/SWA 层）。全局层每次都要看**整段历史前缀**，所以搬的是**大块连续的全量 KV**。
   - **MFlashKV**面向**块稀疏模型**（如 MiniMax-M4）。每层只看最相关的 Top-128 块，所以搬的是**几十上百个零散的 4 KiB 小块**。
2. **第一级倒逼：地址何时确定 $\rightarrow$ 谁发起 I/O $\rightarrow$ 怎么保住 CUDA Graph**
   - **TideCache 步前知址**：要搬整段前缀，Decode 步还没开始 CPU 就 100% 知道地址，所以 **CPU 直接在 CUDA Graph 外面发异步拷贝**，图内只留极轻量的 `Free`/`Ready` 标志位握手，无需切图。
   - **MFlashKV 步中知址**：要读哪 128 块取决于当前步算出的隐状态，步前 CPU 根本不知道。如果让 CPU 发起读盘，每层都得把未命中列表拷回 CPU 并同步，68 层直接把 CUDA Graph 切碎。因此它**必须全 GPU 自己发起单边 RDMA**，把整条 I/O 链路直接关进同一张 CUDA Graph 里。
3. **第二级倒逼：重叠窗口从哪来 $\rightarrow$ 改不改模型**
   - **TideCache 白嫖模型结构**：混合模型的全局层之间天然夹着多层 Mamba/SWA，间隔本来就宽，**零改动模型**就能藏住 L2 传输。
   - **MFlashKV 改模型硬造窗口**：纯稀疏模型几乎每层都要读 KV，没有免费间隔，只能靠继续训练把第 $\ell$ 层索引器挪到第 $\ell-2$ 层 MoE 前，强行挤出 1.5 层窗口。
4. **第三级倒逼：GPU 显存怎么放 $\rightarrow$ 决定流量与最终瓶颈**
   - **TideCache 无状态双槽（每步重搬）**：用 CUDA VMM 把 $L$ 层虚拟地址别名映射到 2 个物理槽，用完即覆盖。优点是不改算子接口；代价是**不留热块、每步整段前缀重搬一遍**，因此极度吃**带宽**，强绑 GH200/GB300 的 NVLink-C2C（~200 GB/s）。
   - **MFlashKV 有状态全局 LRU（只搬未命中）**：相邻生成步选中的块约 2/3 重合，全局精确 LRU 稳态命中率达 **91.5%**，每步只需跨节点读 **~8.5%** 的未命中块，流量降了一个数量级；瓶颈转为**小随机读延迟与 IOPS**，因此配 32 盘条带化 + 16-token 对齐 4 KiB 页 + 批量提交。

一句话记住两者的核心局限：**TideCache 的死穴是强依赖超级芯片带宽且每步重搬接不了 SSD；MFlashKV 的死穴是必须重训模型改前瞻（且仅开源了底层 I/O 层）**。

---

## 二、全景架构与开源边界

先从全局看两条数据路径的对应关系。点击下方交互图顶部的 4 个维度按钮，可以同步高亮两边对应的核心模块：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/01-overview.html" style="width:100%;height:425px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

### 核心参数逐项对照

| 对比维度 | TideCache Cache Streamer（L2 DRAM → GPU） | MFlashKV 跨层传输（L3 远端 SSD 池 → GPU） |
| :--- | :--- | :--- |
| **目标模型** | 混合模型（全局注意力 + Mamba / 线性 / SWA 有界状态层） | 块稀疏注意力模型（MiniMax-M4，3T 级 68 层，前 4 层为稠密层） |
| **模型改动** | **零改动模型**（黑盒透明） | **深度协同设计**（2 层前瞻继续训练 + 4× Softmax Pool FP4 索引 + 16-token 4 KiB 页对齐） |
| **跨层传什么** | 被选中流式请求的**整段历史前缀**（该全局层全量 KV，大块连续） | 索引器选出的 Top-128 块中 **HBM 未命中的块**（4 KiB 离散小块） |
| **目标地址何时确定** | **解码步开始前完全确定**（Host 调度器已知流式请求及其主机地址） | **解码步运行中动态确定**（GPU 算到第 $\ell-2$ 层 MoE 前才产出未命中列表） |
| **重叠窗口来源** | **模型固有结构**：相邻全局层之间夹着的多层有界状态层 + 上一全局层计算 | **改模型硬造的 1.5 层窗口**：$A_\ell = T^{\text{MoE}}_{\ell-2} + T^{\text{layer}}_{\ell-1}$ |
| **GPU 显存落脚点** | **无状态双槽位 + VMM 别名映射**：$L$ 层映射至 $M=2$ 物理槽，显存占 $M/L$，**用完即覆盖** | **有状态全局精确 LRU 池**：单卡所有层与请求共享 4 KiB 槽位，**稳态命中率 91.5%** |
| **传输发起方** | **CPU 发起**：Host 合并相邻行，在 H2D 流调 `cudaMemcpyBatchAsync` | **全 GPU 发起（CPU-bypass）**：`issue` 写 SQ + 敲门铃后退出；`finish` 合并收 CQ + 搬页 |
| **CUDA Graph 兼容** | **图外动态发拷贝 + 图内固定 Flag 握手**（`Free` / `Ready`，1-warp 辅助核） | **I/O 内核直接捕获进图内**（块表、LBA、目标槽全在设备内存，零逐层 Host 同步） |
| **物理链路与瓶颈** | **带宽受限**：GH200/GB300 NVLink-C2C（实测单卡 ~211 GB/s，4 卡并发 ~182–192 GB/s） | **小随机读延迟 & IOPS 受限**：400G RoCEv2 + 32 块 NVMe SSD 条带化（单页 40 µs，64 块批均摊 2.1 µs/块） |
| **开源现状** | 截至 2026 年 12 月尚未开源 | [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)（MIT，约 4.8k 行，支持 Hopper+ 与昇腾 950 AIV）**仅开源底层 I/O 引擎与 `mflashkv_target.ko` 内核模块**；索引器、Softmax Pool、LRU 规划器与引擎集成未开源 |

---

## 三、微观拆解 1：TideCache 的 VMM 别名映射双槽覆写

TideCache 的一个核心卖点是**不改 SGLang 原有的逐层张量接口与注意力算子**，同时把流式请求在 GPU 上的全局 KV 显存降到原来的 $M/L$（论文取 $M=2$）。

它的实现方式非常干净：
1. **启动期固定别名映射**：利用 CUDA VMM（`cuMemMap`），把流式区 $L$ 个全局层的虚拟地址范围按 $(\ell-1) \bmod 2$ 固定映射到 **2 个物理槽位（槽 A、槽 B）**。上层算子依然按原来的逐层张量去索引，对底层共享物理页完全无感知。
2. **双缓冲交替覆写**：单条 H2D 流向空闲槽灌入后两层的 KV，同时主计算流读取另一个槽。槽位的释放与就绪由两个持久化标志位（`Free` / `Ready`）协调。

点击下方动画的「下一步」，可以直观看到 6 个全局层如何在仅有的 2 个物理槽上交替覆写，以及为什么它是一个**无状态管道（每步都必须全量重搬）**：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/02-vmm-aliasing.html" style="width:100%;height:520px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

---

## 四、微观拆解 2：MFlashKV 的全 GPU 发起单边 RDMA 敲远端门铃

在生产环境的多轮 Agent 集群中，KV 历史往往需要存放在**跨节点的分离式 SSD 池**（以支持 PD 分离、请求漂移恢复与全局前缀去重）。如果走传统的远端 CPU 代理读盘再转发 RDMA，不仅软件开销大，在大量 4 KiB 小随机读下主机 CPU 很快就会饱和（论文实测 8 块本地 SSD 仅 20.6 MIOPS 就吃掉 42.4 个 CPU 核）。

MFlashKV 的做法是**把两端 CPU 彻底踢出数据路径**：
- 存储侧内核模块 `mflashkv_target.ko` 独占接管 NVMe 控制器，为每张 GPU 创建专属队列对，并将 **SQ、CQ、有界暂存槽以及 4 字节 SQ 尾门铃 / CQ 头门铃**直接注册暴露为 RDMA 区域。
- 解码侧将一次异步读取拆成两个独立 GPU 内核：
  - **`issue` 内核**：读取设备内存中的未命中列表，构造 64 字节 NVMe 读命令，经 DOCA GPUNetIO 发一条单边 RDMA 链（写远端 SQ → 8 字节回读保序 → 带栅栏写 SQ 尾门铃），随后**立刻返回退出**，不占用 GPU 计算单元做轮询。
  - **`finish` 内核**：在消费层前提交第二条融合 RDMA 链，**同时读回 CQ 条目并带栅栏把 4 KiB 页从暂存槽搬入预留的 HBM LRU 槽**，省掉一次网络往返，校验完成后写 CQ 头门铃回收。

点击下方动画逐步查看 6 个微观步骤：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/03-gpu-nvme-rdma.html" style="width:100%;height:535px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

---

## 五、重叠窗口来源：白嫖混合架构 vs. 改模型硬造 1.5 层

跨层传输能否真正“零暴露延迟”，取决于**重叠计算窗口有多宽**：

1. **TideCache：白嫖混合模型的固有结构**
   混合模型（如 Ring-2.6-1T、GPT-OSS-120B、Qwen3.8-Flash-Next）中，两个全局注意力层之间天然夹着多层 Mamba / 线性注意力 / SWA 有界状态层。因此 TideCache **完全不需要改模型**，直接拿中间的有界状态层计算 + 上一个全局层计算来掩盖 H2D 拷贝。
2. **MFlashKV：改模型硬造 1.5 层窗口**
   纯块稀疏注意力模型几乎每层都要读 KV，相邻层之间没有免费间隔；而且块稀疏注意力默认要等第 $\ell$ 层输入就绪才知道读哪些块。如果像 Janus 那样用第 $\ell-1$ 层状态做免训练推测预取，既要跑两遍索引器，猜错的块还得在关键路径上做纠正读。
   MFlashKV 通过继续训练，把第 $\ell$ 层索引器的输入直接定为**第 $\ell-2$ 层的 MoE 前状态（`2-M` 抽取点）**，从而彻底消灭第二遍索引和纠正读，并打开一个 **1.5 层**的时间预算：
   $$A_\ell = T^{\text{MoE}}_{\ell-2} + T^{\text{layer}}_{\ell-1}$$
   - **前半段（$\le T^{\text{MoE}}_{\ell-2}$）**：旁路流恰好填满专家并行（EP）MoE 的 **all-to-all 通信空闲期**，跑完 FP4 + 4× Softmax Pool 索引扫描、全局 LRU 规划与 `issue`。
   - **后半段（$\le T^{\text{layer}}_{\ell-1}$）**：GPU 满速算完整的第 $\ell-1$ 层，后台 32 块远端 SSD 并行把未命中页读进暂存槽。

下方交互时间线可以切换两套系统的流水线并逐步播放：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/04-timeline.html" style="width:100%;height:370px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

---

## 六、CUDA Graph 兼容：为什么一个用 CPU+Flag，一个必须全 GPU？

现代 LLM 推理引擎高度依赖 **CUDA Graph** 消除逐层内核启动开销，同时依赖 **异步 CPU 调度**提前准备下一步批次。两篇论文都把“不切碎解码图”当成硬约束，但解法完全不同，根源就在于**传输地址何时确定**：

- **TideCache（步前知址）**：Decode 步还没启动，CPU 就已经知道本步流式请求的所有 Host 地址和长度。因此 CPU 可以把可变的 DMA 拷贝放在图外用 `cudaMemcpyBatchAsync` 异步提交，解码图内部只保留固定地址的 `Free` / `Ready` 标志位轮询核（1 warp），做到零切图 + 动态地址。
- **MFlashKV（步中知址）**：每层的未命中块是在 GPU 跑到第 $\ell-2$ 层时才动态算出来的。如果由 CPU 发起 I/O，每层都必须把未命中列表从 GPU 拷回主机并做一次同步，整张解码图会碎成 68 段，异步 CPU 调度也随之失效。因此 MFlashKV 把未命中列表、LBA、目标槽全留在设备内存，让 `issue` 和 `finish` 直接作为图内节点运行，每步未命中数量变化仍可重放同一张图。

点击下方标签对比三种方案（含“稀疏场景硬用 CPU 发起”的反面教材）：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/05-cuda-graph.html" style="width:100%;height:325px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

---

## 七、带宽、命中率与有效容量上界：现场算账

两种路线对应着两种截然不同的容量扩展数学模型：

1. **TideCache（总带宽受限上界）**
   设全局注意力层数为 $L$、每层每行字节数为 $b$、单步解码耗时为 $T$、持续链路带宽为 $\mathrm{BW}$、安全余量系数为 $\eta < 1$，则单步最多可隐藏的流式总行数 $C$ 与相对有效容量增益 $r$ 为：
   $$C = \frac{\eta\,\mathrm{BW}\,T}{L\,b}, \qquad r = \frac{C\,(1 - M/L)}{D}$$
   因为槽位无状态、每步全量重搬，$C$ 与 $\mathrm{BW}$ 严格线性成正比。

2. **MFlashKV（最差层延迟 / IOPS 受限上界）**
   相邻解码步选中的块有约 2/3 重合，加上跨层跨请求全局精确 LRU（将最繁忙层读取量比隔离分区压低 30%）以及 Prefill 512-token 尾部预热，稳态命中率可达 **91.5%**。实际瓶颈不在总带宽，而在**最繁忙层的批量未命中读延迟**是否落在单层计算窗口内：
   $$T^{\text{sel}}_\ell \le T^{\text{MoE}}_{\ell-2}, \qquad T^{\text{fetch}}_\ell \le T^{\text{layer}}_{\ell-1}$$

点击下方预设按钮（如 **A800 PCIe 4.0** vs **GB300 C2C**）或拖动滑块，可以直接观察硬件带宽与命中率变化时两套方案的临界表现：

<iframe src="/wiki/lectures/mflashkv-vs-tidecache/06-simulator.html" style="width:100%;height:420px;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:16px 0;" loading="lazy"></iframe>

---

## 八、延伸思考：混合模型 + 三级缓存（L3 SSD）的空白交集

把两篇论文放在「模型类型 × 存储层级」的坐标系里，可以清晰看到一个尚未被充分覆盖的交集：

| | L2 Host DRAM（高带宽、低容量） | L3 SSD 池（低成本、大容量） |
| :--- | :--- | :--- |
| **混合模型（自带 BSL 间隔）** | **TideCache**：零改模型、借 BSL 间隔掩盖 L2 密集流式；但每步全量重搬，强依赖超级芯片 C2C | **空白机会区**：复用混合模型固有跨层间隔（免重训模型）+ 引入跨步全局 LRU / 稀疏按需拉取（压低 L3 流量） |
| **纯稀疏模型（无免费间隔）** | **HiSparse / ECHO**：HBM 放热块、DRAM 放全量；DRAM 贵 ~22× 且单机 ≤4 TB 扩不动 | **MFlashKV**：重训 2 层前瞻 + GPU 直发 RDMA 读 SSD 池；门槛高（需模型训练协同） |

对于面向混合架构的三级缓存（HBM → DRAM → SSD）系统设计，这两篇论文恰好提供了**联合建模 L3 实际有效容量**的两条硬约束：

1. **总带宽约束（来自 TideCache）**：单步跨层未命中搬运总字节受限于 $L \cdot A_{\text{miss}} \cdot b \le \eta\,\mathrm{BW}_{L3}\,T_{\text{step}}$；
2. **最差层延迟与 IOPS 约束（来自 MFlashKV）**：并发与驱逐不均时，最繁忙层的批量 SSD 拉取耗时 $T^{\text{fetch}}_\ell(\max_\ell \text{miss}_\ell, \text{IOPS}_{L3})$ 必须落在相邻全局层的有界状态层计算间隔 $T^{\text{gap}}_\ell$ 内。

只有同时满足这两条约束，L3 的物理存储容量才能真正转化为不拖慢 TPOT 的**实际生效容量**。
