# RecIS 源码精读指南（方案 A+：算法专家的系统架构进阶版）

> **适用对象**：具备 Python 算法开发经验，希望系统建立**工业级大规模推荐训练框架架构视野**的算法专家 / 算法工程师。
> **阅读深度（方案 A+）**：Python 编排层全量精读 + C++ 系统架构与核心数据结构精读 + CUDA 核函数提炼并行算法思想（不陷于底层汇编细节）。
> **代码基线**：`alibaba/RecIS` `v1.2.18`（commit `bbac913`）。

---

## 一、 精读文档目录与时间进度表

按**业余每天 1.5–2 小时**计，总计约 **18–20 天（3 周）**；若**全职集中精读**，约 **5–6 天**可全部吃透。

| 阶段 | 文档链接 | 建议时间 | 核心主题 | 权重 | 打卡 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **准备阶段** | [00_preparation_architecture_and_bindings.md](./00_preparation_architecture_and_bindings.md) | Day 0 (1天) | 仓库全景、双 `.so` 构建、`TORCH_LIBRARY` 有状态对象 vs 无状态算子 | 基础 | [ ] |
| **阶段一** | [01_stage1_entry_and_trainer.md](./01_stage1_entry_and_trainer.md) | Day 1–2 (2天) | `DeepFM`/`Seq2Seq` 入口、`Trainer` 单步时序、DDP 隔离、双优化器梯度累积与 Hooks | ★★★ | [ ] |
| **阶段二** | [02_stage2_io_ragged_and_feature_engine.md](./02_stage2_io_ragged_and_feature_engine.md) | Day 3–5 (3天) | `ColumnIO` 零拷贝管道、`RaggedTensor`、`FeatureEngine` 深度对齐融合与向量化 CUDA 思路 | ★★★★ | [ ] |
| **阶段三（🔥核心）** | [03_stage3_embedding_hashtable_and_all2all.md](./03_stage3_embedding_hashtable_and_all2all.md) | Day 6–12 (6–7天) | 两级多表合并与 12-bit 编码、分布式 All-to-All 前反向、C++ `IdMap`+`SlotGroup`+`IdAllocator`、准入与淘汰 | ★★★★★ | [ ] |
| **阶段四** | [04_stage4_sparse_optim_and_pipeline.md](./04_stage4_sparse_optim_and_pipeline.md) | Day 13–15 (2.5–3天) | 7 种稀疏优化器共置状态设计、两代 CUDA 更新核演进、`Multistage Pipelining` 跨流并发与显存租约 | ★★★★ | [ ] |
| **阶段五** | [05_stage5_saver_checkpoint_and_serving.md](./05_stage5_saver_checkpoint_and_serving.md) | Day 16–17 (2天) | `SafeTensors` 分布式落盘与反合并、$M \to N$ Resharding、`ModelBank`、文件系统 ABI 隔离、Offline Server / GPU 负采样 / FG | ★★★ | [ ] |
| **阶段六** | [06_stage6_global_review_and_comparison.md](./06_stage6_global_review_and_comparison.md) | Day 18–20 (2–3天) | 全链路生命期总图、论文 vs 真实代码核实、RecIS vs TorchRec/DeepRec/Monolith/XDL 对照、算软协同实战与终极自检 | 总结 | [ ] |

---

## 二、 推荐的实操阅读姿势

1. **先读对应阶段的笔记（20 分钟）** → 建立该模块的架构图、数据结构与关键问题；
2. **顺着笔记里的文件与行号链接跳进真实源码对照精读（60–90 分钟）** → 亲眼印证关键类、核心循环与 C++ 边界；
3. **合上源码回答每篇末尾的「阶段自检题」（15 分钟）** → 答不上来的地方回到对应源码行再看一遍，确保真正内化；
4. **切忌陷入两类陷阱**：
   * 不要在第一遍就去逐行推导 `csrc/ops/*_kernel.cu` 里的 CUDA 线程偏移公式，先抓住并行粒度与带宽优化思想；
   * 遇到某个特别感兴趣的模块（如 `GpuIdMap` 的 `cuCollections` 或 `gpu_shard_sampler`），可以在完成一轮 A+ 后按需升级到 B 级深挖。
