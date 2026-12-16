# AI Infra

模型之外的所有基础设施：怎么把训练和推理跑满 GPU、怎么部署、怎么在有限显存下把吞吐和延迟做到能接受。

## 已有笔记

- [长上下文注意力：存与读的两本账](/notes/ai-infra/long-context-attention)：DSA / QSA / MSA / CSA / HCA 五种机制的独立图解讲义，含交互实验与预算计算器
- [block_size 对混合注意力推理的影响](/notes/ai-infra/block-size-hybrid)：vLLM HMA 下块大小由状态页推导且用户不可直接下调的代价，包含 kernel、KV 传输、前缀复用与显存尾块四个维度的实测与 12 张实验图
- [块大小能否修改、改了有什么影响](/notes/ai-infra/block-size-modifiable)：从源码、上游 RFC/issue、论文与其他引擎四条线索核对：`--block-size` 只能往大改，匹配粒度可用 `--prefix-match-unit` 单独下探，以及各自对显存与命中的影响
- [block size 实测进展](/notes/ai-infra/block-size-weekly)：Qwen3.5-2B/9B 上块大小推导、显存容量曲线（块翻倍容量降 32.7%）、吞吐性能、块内复用与 TP 对照实测
- [SWA/Full 模型 block size 实测进展（Gemma 4）](/notes/ai-infra/block-size-gemma4)：纯注意力（25 滑窗 + 5 全局）模型上块大小的端到端与注意力 kernel 实测（TTFT +16.6%、TPOT 持平、容量 −34.3%；受控重测确认块大小对 prefill/decode 计算内核耗时无影响）
- [Qwen3.8 KV 预算与吞吐实测](/notes/ai-infra/qwen38-kv-budget)：AgentX 长上下文负载下每卡 KV 预算 1.0B0–1.3B0 的跨并发实测（全量输出口径：并发 16 未饱和 +13.3%、并发 18 临界峰值 +15.2% 达 537.4 tok/s、并发 20 超线性收益 +37.0% 达 559.7 tok/s、并发 24 过载跌至 144.8 tok/s，饱和拐点位于 18–20 之间）
- [SGLang 静态双池显存浪费实测（Qwen3.8-Flash-Next）](/notes/ai-infra/sglang-hybrid-pool)：8×A800 + AgentX Weka 256K 实测 SGLang 静态切分 Linear/Mamba 池与 Full/QSA 池造成的显存浪费（严格区分 Warmup 与正式窗口、active 与 Radix 可驱逐缓存：默认 ratio=0.9 下全程至少 36.9% 总缓存（77.5% Linear 池 / 8 卡 52.6 GiB）搁浅空闲，分阶段均值 37.3%–41.1%（53.2–58.6 GiB），活跃需求比达 12.5×–26.2×）
- [SGLang 静态双池最优配比寻优与运行时波动实测](/notes/ai-infra/sglang-ratio-sweep)：在 AgentX Weka 256K 超长上下文下完成固定总池 5 档静态 ratio 扫参（0.05–2.00）与逐秒埋点检测，打出双向搁浅浪费 V 型图（26.2% Full 搁浅 ↔ ≤2.2% 甜点 ↔ 40.4% Linear 搁浅）、真实前缀命中率倒 U 曲线（81.2% → 91.2% → 86.2%）、TTFT P99 U 型拐点（1,837 ms → 873–977 ms → 1,320 ms），并量化 Runtime 实时最优配比 r*(t) 的 3.3×–9.6× 动态漂移
- [TideCache 论文精读与组内路线对齐分析](/notes/ai-infra/tidecache-reading)：拆解 MIT HAN Lab 2026 年 11 月发表的 TideCache（CUDA VMM 2 MiB 物理页跨子池借页 + GH200/GB300 逐层流式传输），逐项对照 Project Hybrid（显存管理 + Cache 管理）与 TideCache/HiState 的重合边界，并给出组会待拍板的三条下一步路线
- [MFlashKV vs. TideCache Streamer：跨层传输与分层加载机制深度对比](/notes/ai-infra/mflashkv-vs-tidecache)：系统拆解 MFlashKV（L3 远端 SSD 池稀疏按需 + GPU 直发 RDMA 敲门铃）与 TideCache Cache Streamer（L2 DRAM 密集流式 + VMM 别名双槽 + Flag 握手）两条跨层传输路线，含 6 个内嵌动态交互图解与带宽/命中率算账模拟器

## 计划中的笔记

- [ ] 推理引擎横评：vLLM / SGLang / TensorRT-LLM 在同一张卡上的实际吞吐
- [ ] PagedAttention 到底省了什么：KV cache 碎片与显存占用实测
- [ ] 连续批处理（continuous batching）的调度行为与尾延迟
- [ ] 单机多卡到 K8s 集群的部署路径：从裸机 script 到 operator
- [ ] 量化上线前的验收清单：精度回归、显存占用与吞吐测试
- [ ] GPU 利用率排查：nvidia-smi 显示 100% 但吞吐上不去的常见原因

## 待办

- [ ] 建一份「显存估算速查表」（参数 / 优化器状态 / KV cache / 激活值）
