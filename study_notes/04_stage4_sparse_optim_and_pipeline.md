# 阶段四（Day 13–15）：稀疏优化器机制与多级流水线（`Multistage Pipelining`）

> **对应方案**：方案 A+（Python 编排 + C++ 状态机与 Stream/Event 同步机制 + CUDA 核函数演进对比）
> **建议耗时**：2.5–3 天（约 4–5 小时）
> **核心目标**：① 看透 RecIS 7 种稀疏优化器如何寄生在 `Hashtable` 的 `SlotGroup` 中实现同生共死；② 彻底搞懂 Side-Stream 多级流水线如何重叠计算、如何杜绝 `HashTable` 读写竞态与跨流显存踩踏。

---

## 1. 稀疏优化器架构：状态寄生在 `Hashtable::SlotGroup` 中

核心源码：[recis/optim/sparse_optim.py](../recis/optim/sparse_optim.py)、[csrc/embedding/optim.h](../csrc/embedding/optim.h)、[csrc/embedding/optim_util.h](../csrc/embedding/optim_util.h)。

### 1.1 为什么不把优化器状态存在 PyTorch `Optimizer.state` 里？

在原生 PyTorch 中，优化器为每个 `nn.Parameter` 维护一份独立同形状的 `exp_avg`/`exp_avg_sq` 张量。但在动态稀疏场景下，ID 会持续插入、扩块、淘汰回收，如果优化器自己维护张量，几乎无法与 `HashTable` 同步扩容和淘汰。

RecIS 给出的优雅解法是**状态共置（Co-located State）**：
1. Python 层 [SparseOptimizer](../recis/optim/sparse_optim.py#L6-L181) 继承 `torch.optim.Optimizer`，但仅初始化一个空的哑参数组 `[{"lr": lr, "params": []}]`（纯粹为了让 PyTorch 的 `LR Scheduler` 能修改 `param_groups[0]["lr"]`）；真实逻辑全部委托给有状态 C++ 对象 `self._imp`。
2. 注册 `Hashtable` 参数时，C++ 优化器（如 [adamw.cc](../csrc/embedding/adamw.cc#L142-L170) / [row_wise_adagrad.cc](../csrc/embedding/row_wise_adagrad.cc#L48-L110)）不自己分配内存，而是直接调用 **`param->SlotGroup()->AppendSlot(...)`**，把一阶/二阶矩作为兄弟 `Slot` 挂进 `Hashtable` 内部！
3. **三大架构红利**：
   * **同扩**：`ReserveBlocksForIds` 触发 `IncrementBlock()` 时，Embedding 与全部优化器状态同步追加新块，永远保持 1:1 `(block_idx, row_idx)` 对齐；
   * **同删**：特征淘汰调用 `Hashtable::Delete` 时，Embedding 与优化器动量一起原地清零复位；
   * **同存**：持久化时 `Saver` 随 `Hashtable` 一起保存所有优化器向量槽位，优化器自身的 `state_dict()` 只需暴露极小的标量状态（`step`、`beta1`、`beta2`）。

### 1.2 全部 7 种稀疏优化器家族与变体设计缘由

| 优化器 | 挂载的 `SlotGroup` 槽位 | 标量状态与设备 | 设计目的与适用场景 |
| :--- | :--- | :--- | :--- |
| **`SparseAdamW`** | `exp_avg`, `exp_avg_sq` (`[B, D]`) | `step`(int64), `beta1/2`(fp32) @ emb dev | 解耦权重衰减 $w = 1 - \text{lr}\cdot\lambda$（PyTorch 语义） |
| **`SparseAdamWTF`** | `exp_avg`, `exp_avg_sq` (`[B, D]`) | `step`, `beta1/2`(fp32) @ emb dev | **TF 对齐版**：$w = 1 - \lambda$（不乘 `lr`），便于从 TF/DeepRec/EasyRec 无损迁移数值精度 |
| **`SparseAdam`** | `exp_avg`, `exp_avg_sq` (`[B, D]`) | `step`, `beta1/2`(**fp64**) @ emb dev | 标准 Adam（无权重衰减 $w=1.0$） |
| **`SparseAdagrad`** | `sparse_adagrad_state_sum` (`[B, D]`) | `step` @ emb dev | 标准 Adagrad；支持按步采更新诊断快照 `get_step_update_info` |
| **`SparseAdagradSum`** | `sparse_adagrad_state_sum`（故意同名，支持继承旧 ckpt！） | `step` @ emb dev | **多卡语义对齐版**：消费 `GradSq`（各卡/各组梯度平方和 $\sum g_k^2$），避免按卡求均值再平方导致随卡数变化而歪曲步长 |
| **`SparseRowWiseAdagrad`** | `..._state_sum` (**`[B, 1]` 每行 1 标量!**) | `step` (**CPU-only**!) | **显存减半**：用整行梯度平方均值维护 1 个标量累加器，大幅压缩大维度表显存 |
| **`SparseRowWiseAdagradSum`** | `..._state_sum` (**`[B, 1]`**) | `step` (**CPU-only**!) | 结合 `RowWise` 省显存 + `Sum` 精确梯度平方和语义 |

> **🔍 源码中值得留意的两处工程细节（A+ 避坑）**：
> 1. **`SparseAdam*` 的 C++ `load_state_dict` 目前为空实现**（见 [adamw.cc](../csrc/embedding/adamw.cc#L193-L195) / [adam.cc](../csrc/embedding/adam.cc#L189-L191) / [adamw_tf.cc](../csrc/embedding/adamw_tf.cc#L192-L194)）：虽然向量槽位会随 `Hashtable` 正确保存和加载，但标量 `step`/`beta1`/`beta2` 断点续训加载尚未接通；而 `SparseAdagrad*` 与 `SparseRowWiseAdagrad*` 已实现完整的 `step` 读写校验。
> 2. **配套稠密工具**：[named_optimizer.py](../recis/optim/named_optimizer.py#L14-L290) 把稠密优化器状态键从整数索引改为参数名（支撑 `ModelBank` 部分加载与重命名）；[grad_norm.py](../recis/optim/grad_norm.py#L5-L95) 实现稠密参数与稀疏 `HashTable` 的全局联合梯度裁剪。

### 1.3 两代 CUDA Block 更新核函数的演进对比（A+ 并行视角）

对比仓库里早期和最新加入的两代稀疏优化器 Kernel，能直观看到 AI Infra 的演进轨迹：

* **老一代（[block_apply_adamw_op_kernel.cu](../csrc/ops/block_apply_adamw_op_kernel.cu#L24-L175)、[block_apply_adagrad_op_kernel.cu](../csrc/ops/block_apply_adagrad_op_kernel.cu#L21-L401)）**：
  * 2D 线程块 `dim3(emb_thread_size, id_tile_size)`，按 `cal_pack_sizes` 做最高 128-bit 向量化更新；
  * **缺点**：用 `CudaVecParam` 传块指针数组，核函数后带 `cudaStreamSynchronize`，且 `block_apply_adagrad` 读取 GPU 上的 `step.item()` 会触发一次 D2H 同步。
* **新一代（[block_apply_row_wise_adagrad_op_kernel.cu](../csrc/ops/block_apply_row_wise_adagrad_op_kernel.cu#L15-L266)）**：
  * **1 Block(256 线程) 独占 1 个活跃行**，两遍扫描：Pass 1 以 FP32 累加器算整行平方和并用 `cub::BlockReduce::Sum` 归约出共享分母 `sqrt(new_state) + eps` → `__syncthreads()` → Pass 2 写回更新全部列；
  * **完全零同步异步发射**：`step` 刻意放在 CPU 避免 D2H；块指针数组走 Pinned 缓冲 + `cudaMemcpyAsync`，生命周期交由 `CachingHostAllocator_recordEvent` 与 `CUDACachingAllocator::recordStream` 托管，**彻底干掉 `cudaStreamSynchronize`**！

---

## 2. 多级流水线与 Side-Stream 预取架构（`Multistage Pipelining`）

核心源码：[recis/framework/pipeline_utils.py](../recis/framework/pipeline_utils.py#L24-L268)、[recis/io/cuda_prefetch_dataset.py](../recis/io/cuda_prefetch_dataset.py#L23-L675)、[recis/nn/modules/models.py](../recis/nn/modules/models.py#L317-L381)。

### 2.1 最关键的架构问题：Step $N+1$ 提前跑，为什么不会和 Step $N$ 在 `HashTable` 上发生读写竞态？

这是理解 RecIS 流水线设计边界的**核心答案**——看 [RecISModel.prefetch_step](../recis/nn/modules/models.py#L317-L341) 与 [EmbeddingEngine.prefetch_group_features](../recis/nn/modules/embedding_engine.py#L818-L829)：

```text
Step N+1 的 Side-Stream 预取边界（只做纯无状态前处理，严禁碰 HashTable 和 NCCL！）:
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. copy_data_to_device (异步 H2D)                                    │
  │ 2. self.feature_engine(samples)     (Hash/Mod/Bucketize/Cutoff 融合) │
  │ 3. embedding_engine.prefetch_group_features(samples)                │
  │     └─ group_features() + run_fea.coalesce() (ids_encode/offsets)   │
  │ 4. 存入 samples["_precomputed_group_features"]                       │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  │ ◀═══ 严格安全切分线（零状态读写、零 NCCL 通信）
                                  ▼
Step N+1 回到 Main-Stream（必须等 Step N 的 sparse_optimizer.step() 之后）:
  ┌─────────────────────────────────────────────────────────────────────┐
  │ RecISModel.forward() 弹出 _precomputed_group_features，跳过特征工程， │
  │ 直接执行: group_exchange_ids (All2All) → HashTable Lookup →          │
  │          group_exchange_embs (All2All) → Reduce → Dense Forward     │
  └─────────────────────────────────────────────────────────────────────┘
```

**通过结构性切分**，Step $N+1$ 的 Side-Stream 永远不会读到 Step $N$ 正在更新的半成品 Embedding，也永远不会和主循环的 NCCL 集合通信发生流序死锁！

### 2.2 4 个可配置的 `notify_prefetch` 触发点与流水线重叠图

在训练模式中，`Trainer` 开启 `lazy_start=True`（门控模式）：Step $N+1$ 的预取任务不会无脑乱跑抢占 GPU SM，而是等主线程在以下 **4 个可选触发点**之一调用 `notify_prefetch()` 后才放行（见 [pipeline_utils.py](../recis/framework/pipeline_utils.py#L33-L42) & [trainer.py](../recis/framework/trainer.py#L325-L357)）：

```text
Main Stream (Step N):
  [Sparse Fwd (All2All+Lookup)]──▶[Dense Fwd]──▶[Backward + DDP]──▶[Dense/Sparse Optim Step]──▶[Step N+1 Sparse Fwd]
  ▲                               ▲             ▲                  ▲
  │ (1) before_forward            │ (2) after_  │ (3) before_      │ (4) before_optim_step
  │     (最早触发, 重叠最长)        │ sparse_fwd  │ backward (默认)  │ (最保守, 不抢前反向算力)
  │                               │ (避开稀疏    │ (与反向/优化器    │
  │                               │  All2All)   │  完全重叠)        │
  ▼                               ▼             ▼                  ▼
Side Stream (Step N+1, 优先级可配 LOW/DEFAULT/HIGH):
                                                [H2D → FeatureEngine → Coalesce]──▶ done_event ─┘
```

*(注：`after_sparse_forward` 通过在 DDP 包装前的原始稀疏子模块上挂 `register_forward_hook` 实现，仅在 `module.training` 时触发。)*

### 2.3 两种执行模式与跨流显存安全机制（[cuda_prefetch_dataset.py](../recis/io/cuda_prefetch_dataset.py#L53-L591)）

1. **两种模式解决 GIL 竞争**：
   * **多线程模式（`_CudaPrefetchIterator`, `enable_thread=True` 默认）**：后台守护线程在 `with torch.cuda.stream(self._stream):` 中跑变换；默认 `fetch_in_thread=False`（原始数据拉取留给主线程，避免 Python IO/DLPack 与模型前向争抢 GIL），配 5 秒门控防死锁兜底超时（`_GATE_FALLBACK_TIMEOUT = 5.0`）。
   * **内联模式（`_InlinePrefetchIterator`, `enable_thread=False`）**：零后台线程、彻底无 GIL 争抢；`notify()` 时直接在主线程里把 GPU 核函数异步排进 `self._stream` 后立刻返回，由 GPU 硬件并发重叠。
2. **双 Event 跨流精确同步**：
   * 上游产数流 → Side Stream：`side_stream.wait_event(ready_event)`；
   * Side Stream → 主训练流：`main_stream.wait_event(done_event)`。
3. **批次级张量租约（取代昂贵的逐 Tensor `record_stream`）**：
   * **潜在陷阱**：`RecISModel.forward` 在执行中途就会 `pop` 掉 `_precomputed_group_features` 并调用 `clear_ids()` 释放 Python 引用；如果主训练流上还在跑消费这些张量的核函数，而引用计数归零把显存还给了 Side Stream 的 `CUDACachingAllocator`，Step $N+1$ 立刻复写这块显存就会导致静默数据损坏！
   * **RecIS 解法**（[_collect_holdables](../recis/io/cuda_prefetch_dataset.py#L53-L132)）：按批次收集所有底层 `torch.Tensor`（优先走对象自定义的 `holdable_tensors()` 协议，如 [RuntimeGroupFeature.holdable_tensors](../recis/nn/modules/embedding_engine.py#L377-L394)），放入 `_raw_inflight` 与 `_out_inflight` 两个 FIFO 租约队列绑定消费完成 Event；在每次 `notify()` 和 `__next__()` 时非阻塞轮询 `event.query()` 立即回收已完成的批次显存——**以极低的“每批次 1 个 Event”开销换取了 100% 跨流显存安全**。

---

## 3. 阶段四自检题

1. 为什么在多卡分布式训练中，标准的 `SparseAdagrad` 换卡数后效果可能波动，而 `SparseAdagradSum` + `grad_reduce_by="worker_sum"` 能保持与参数服务器（PS）一致的数学等价性？
2. 为什么 RecIS 默认把流水线预取的触发点设在 `before_backward`，而不是最早的 `before_forward`？（提示：思考稀疏前向时显存峰值、SM 争抢与 GIL 竞争。）
3. 为什么 `CudaPrefetchDataset` 需要 `_out_inflight` 租约队列把上一批已经 `pop` 掉的 Tensor 强行“攥在手里”直到 `event.query()` 返回 True？如果不这么做会出什么现象？
