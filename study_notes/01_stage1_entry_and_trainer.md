# 阶段一（Day 1–2）：入口主链路与训练编排（Examples + `Trainer` + `Hooks`）

> **对应方案**：方案 A+（Python 编排层全量精读）
> **建议耗时**：2 天（约 3–4 小时）
> **核心目标**：打通单个 Training Step 的完整函数调用链，搞清楚 RecIS 如何复用 PyTorch DDP 处理稠密参数、同时无侵入地隔离并管理稀疏参数、梯度累积、窗口化训练与生命周期 Hooks。

---

## 1. 从两个端到端示例看懂模型与训练入口

在直接读 `Trainer` 之前，先对比仓库中两个最具代表性的示例：**经典 CTR 模型 `DeepFM`** 与 **现代序列/Transformer 模型 `Seq2Seq`**。

### 1.1 `examples/deepfm`：标准稀疏 + 稠密双塔范式

* **启动方式**（[examples/deepfm/run.sh](../examples/deepfm/run.sh#L1-L14)）：标准 PyTorch `torchrun` 多卡启动，无需独立 PS 进程或中心 Scheduler。
* **训练入口 6 步走**（[examples/deepfm/runner.py](../examples/deepfm/runner.py#L38-L76)）：
  1. 实例化模型 `model = DeepFM()`（`L39`）；
  2. 构建分片数据集 `dataset = get_dataset(args.dataset)`（`L43`），由 `OrcDataset(..., worker_idx=RANK, worker_num=WORLD_SIZE, device="cuda")` 按卡分片并直接产出 GPU Tensor（[examples/deepfm/dataset.py](../examples/deepfm/dataset.py#L36-L60)）；
  3. **稀疏/稠密参数分离**：`sparse_params = filter_out_sparse_param(model)`（`L46`）；
  4. **双优化器并行配置**：
     * 稀疏参数交由 `SparseAdamW(sparse_params, lr=...)`（`L49`）；
     * 稠密参数交由原生 `torch.optim.AdamW(params=model.parameters(), lr=...)`（`L51`）；
  5. 模型迁至 CUDA 并组装 `Trainer(model, args, train_dataset, dense_optimizers=(opt, None), sparse_optimizer=sparse_optim)`（`L53-L62`）；
  6. Rank 0 挂载 `ProfilerHook`，执行 `trainer.train()`（`L64-L76`）。
* **模型分层约定**（[examples/deepfm/deepfm_model.py](../examples/deepfm/deepfm_model.py#L16-L126)）：
  * `SparseModel`（`L16-L26`）：串联 `FeatureEngine` → `EmbeddingEngine`；
  * `DenseModel`（`L29-L105`）：接收查表后的稠密向量，做 FM 一阶/二阶交互 + MLP；
  * `DeepFM`（`L108-L126`）：调用 `BCELoss` 与分布式 `AUROC`，用 `add_metric("auc", auc)` 注册日志指标，返回标量 `loss`。

### 1.2 `examples/seq2seq`：拥抱 Transformer 与长序列的差异点

对照 [examples/seq2seq/seq2seq_model.py](../examples/seq2seq/seq2seq_model.py#L17-L91) 与 [examples/seq2seq/transformer.py](../examples/seq2seq/transformer.py#L8-L88)，能直观看到 RecIS 为推荐大模型带来的灵活性：

| 对比点 | `examples/deepfm` | `examples/seq2seq` |
| :--- | :--- | :--- |
| **特征配置** | 13 数值 + 26 离散特征，`SelectField` 提取 | 4 个长用户行为序列（`SEQ_LEN=1024`），在 IO 阶段做在线 Hash/分桶，Feature 链串联 `SelectField` + `SequenceTruncate`（[dataset.py](../examples/seq2seq/dataset.py#L44-L66)） |
| **稠密主干** | 传统 FM + 2 层 MLP | 8 层 Pre-LN 因果 Transformer，直接调用 PyTorch 原生 SDPA `F.scaled_dot_product_attention(..., is_causal=True)`（[transformer.py](../examples/seq2seq/transformer.py#L36-L38)） |
| **混合精度边界** | 默认精度 | **稀疏查表在高精度下完成，稠密 Transformer 显式包裹 `torch.amp.autocast(dtype=torch.bfloat16)`**（[seq2seq_model.py](../examples/seq2seq/seq2seq_model.py#L87-L91)） |
| **训练目标** | 有监督 `BCELoss` | 自监督 Next-Item 批内对比学习（`preds @ items.t()` + `CrossEntropyLoss`），且 `self.training` 控制训练/评估分支（[seq2seq_model.py](../examples/seq2seq/seq2seq_model.py#L36-L63)） |

---

## 2. 单个 Training Step 的完整调用时序图

核心代码位于 [recis/framework/trainer.py](../recis/framework/trainer.py#L492-L894)。从 `Trainer.train()` 进入后，一个完整的 Step 执行路径如下：

```text
Trainer.train()                                                     [trainer.py:492]
 ├── hook.start(is_train=True)                                      [L499-500]
 │    └── CheckpointLoadHook.start() → saver.restore()              [checkpoint_hooks.py:103]
 ├── 检测是否 Window IO: hasattr(train_dataset, "_window_paths")     [L501]
 │    ├── True  → _train_loop_by_window + hook.window_mode()        [L502-504]
 │    └── False → _train_loop                                       [L506]
 └── while self._epoch < self.args.train_epoch:                     [L507]
      ├── hook.before_epoch(is_train=True)                          [L508-509]
      ├── _train_loop(max_steps, epoch)                             [L750-766]
      │    ├── iterator = iter(train_dataset)                       [L752]
      │    │    (DatasetBase 自动包一层 WrapEndDataset, 返回 (stop_flag, data))
      │    ├── iterator = wrap_with_prefetch(iterator, ...)         [L754-762]
      │    └── _train_loop_internal(iterator, max_steps, epoch)     [L819-854]
      │         └── while True (lstep = 0, 1, ...):
      │              1. hook.before_step(is_train=True)             [L826-827]
      │              2. stop_flag, data = next(data_iter)           [L828]
      │              3. sync_exit_flag(stop_flag)                   [L829 -> L599-602]
      │                 (跨卡 all_reduce MAX; 任一卡耗尽则全体同步退出防死锁)
      │                 └─ 若退出: hook.out_off_data(); break       [L830-833]
      │              4. 可选 H2D 拷贝 copy_data_to_device            [L834-835]
      │                 (若开启流水线 prefetch，H2D 已在后台线程提前完成)
      │              5. hook.after_data(is_train=True, data=data)   [L836-837]
      │              6. with self.accelerator.accumulate(self.model): [L838]
      │                   _train_step(data, epoch)                  [L863-894]
      │                   ├─ (可选) notify_prefetch @ before_forward [L866-867]
      │                   ├─ with accelerator.autocast():           [L868]
      │                   │    loss = self.model(data)              [L869]
      │                   │    (若在 after_sparse_forward 触发，由稀疏模块 forward hook 通知)
      │                   ├─ (默认) notify_prefetch @ before_backward [L873-874]
      │                   ├─ add_metric("epoch", epoch)             [L876]
      │                   ├─ accelerator.backward(loss)             [L878]
      │                   ├─ hook.after_backward(is_train=True)     [L879-880]
      │                   ├─ (可选) notify_prefetch @ before_optim_step [L882-883]
      │                   ├─ dense_optimizer.step()                 [L885]
      │                   ├─ sparse_optimizer.step()                [L886-887]
      │                   ├─ dense_lr_scheduler.step()              [L888-889]
      │                   ├─ dense_optimizer.zero_grad()            [L890]
      │                   ├─ sparse_optimizer.zero_grad()           [L891-892]
      │                   └─ add_metric("loss", loss.item())        [L894]
      │                      (刻意延迟到优化器之后，避免过早触发 CUDA 同步阻塞 DDP 通信)
      │              7. hook.after_step(metrics=get_log_metrics(), global_step=...) [L840-845]
      ├── train_dataset.reset()                                     [L514]
      └── hook.after_epoch(is_train=True)                           [L515-516]
           └── CheckpointSaveHook.after_epoch() 原地执行 self._epoch += 1!
 └── hook.end(is_train=True)                                        [L517-518]
```

> **架构细节亮点（读源码很容易踩坑的 2 处精妙设计）**：
> 1. **`_global_step` 与 `_epoch` 并不是 `Trainer` 自己递增的！**
>    `Trainer.__init__` 创建了两个 0 维 CPU `int64` 张量 `self._global_step` 和 `self._epoch`（[trainer.py](../recis/framework/trainer.py#L319-L320)），并把引用同时注册给了 `Saver` 和 `CheckpointSaveHook`。真正执行递增的是 [checkpoint_hooks.py](../recis/hooks/checkpoint_hooks.py#L47)（`self.step += 1`）和 `L71`（`self.epoch += 1`）的**原地张量加法**。这样断点续训恢复张量时，`Trainer` 主循环的步数与 Epoch 自动无缝衔接。
> 2. **跨卡数据分片不均匀的防死锁机制**：
>    分布式读数据时各卡分片行数未必完全相等。`DatasetBase` 外层自动套了 [wrap_end_dataset.py](../recis/io/wrap_end_dataset.py#L11-L99) 返回 `(stop_flag, data)`，每步由 `sync_exit_flag()`（[trainer.py](../recis/framework/trainer.py#L599-L602)）做一次全卡 `all_reduce(MAX)`：只要任意一张卡数据耗尽，所有卡在进入 forward/All-to-All 之前同步退出，彻底避免 NCCL 卡死。

---

## 3. 核心架构设计：Dense DDP 与 Sparse HashTable 如何“和平共处”？

这是算法专家最值得看透的工程机制：**为什么把整个模型扔进 HuggingFace `Accelerator`（底层是 PyTorch `DistributedDataParallel`），DDP 不会把超大稀疏表也拿去 AllReduce？**

### 3.1 `Accelerator` 的包装边界（[trainer.py](../recis/framework/trainer.py#L286-L324)）

1. `Trainer.__init__` 构造 `DistributedDataParallelKwargs`（暴露 `find_unused_parameters`、`broadcast_buffers`、`gradient_as_bucket_view`、`bucket_cap_mb`、`static_graph` 5 个关键 DDP 调优开关）和 `Accelerator`。
   * *注意源码注释里的性能提示*（`L220-L231`）：稀疏图极大时，开启 `find_unused_parameters=True` 遍历整张 autograd 图代价极高，且稀疏过滤步数等 buffer 也不需要跨卡 `broadcast_buffers`。
2. 调用 `self.accelerator.prepare(self.model, self.dense_optimizer, self.dense_lr_scheduler)`（`L307-L313`）：
   * **`sparse_optimizer` 刻意不传给 `accelerator.prepare()`**；
   * `Saver`（`L321`）和稀疏前向钩子 `_setup_sparse_forward_notify`（`L325-L357`）绑定的都是 **DDP 包装前的原始 `model`**。

### 3.2 `HashTable` 对 DDP “隐身”但对 `state_dict` “可见”的精巧实现

看 [recis/nn/modules/hashtable.py](../recis/nn/modules/hashtable.py#L270-L292) 和 `L921-L1003`：

1. **对 `model.parameters()` 与 DDP 隐身**：
   * 稀疏参数实际存放在 C++ 有状态对象 `self._hashtable_impl` 中，**不是 `nn.Parameter`**；
   * 用来钩住 PyTorch 反向图的哑张量 `self._backward_holder = torch.tensor([0.0], requires_grad=True)`（`L284`）也只是普通属性，**不是 `nn.Parameter`**；
   * 因此 `model.parameters()` **永远不会返回任何稀疏参数**——原生 `AdamW` 和 `DDP` 自动只接管稠密参数！
2. **对 `state_dict()` 与 `filter_out_sparse_param()` 可见**：
   * `HashTable.__init__` 注册了一个 PyTorch 原生钩子（`L287-L292`）：
     ```python
     def state_dict_hook(self, state_dict, prefix, local_metadata):
         state_dict[self._name] = self._hashtable_impl
     self._register_state_dict_hook(state_dict_hook)
     ```
   * `filter_out_sparse_param(model)`（`L972-L1003`）调用 `model.state_dict()`，通过 `is_hashtable(v)`（检测 `hashtable_tag` 属性）把稀疏 C++ 对象和稠密 Tensor 一分为二；`Saver` 保存 Checkpoint 时复用的也是同一套 `split_sparse_dense_state_dict` 逻辑。
3. **反向传播分道扬镳**：
   * 反向传播执行到 `HashTableLookupHelpFunction.backward`（[hashtable.py](../recis/nn/modules/hashtable.py#L689-L717)）时，直接调 `hashtable.accept_grad(index, grad_output_emb)` 把梯度塞进 C++ `Hashtable::grad_` 缓冲队列，然后向 `_backward_holder` 返回 `None`，整个稀疏梯度流完全绕过 DDP Bucket。

---

## 4. 稠密与稀疏双路径的梯度累积（Gradient Accumulation）协同

假设配置 `--gradient_accumulation_steps = K`：

* **稠密侧（由 `Accelerator` 托管）**：
  * `with self.accelerator.accumulate(self.model):`（[trainer.py](../recis/framework/trainer.py#L838)）在前 $K-1$ 个 micro-step 自动开启 `DDP.no_sync()`（跳过跨卡 AllReduce），`accelerator.backward(loss)` 将 loss 自动除以 $K$ 后反向传播；`AcceleratedOptimizer.step()` / `zero_grad()` 在前 $K-1$ 步变为空操作，第 $K$ 步才触发 AllReduce 与参数更新。
* **稀疏侧（由 `SparseOptimizer` + C++ `Hashtable` 托管）**：
  * `Trainer.__init__` 调用 `sparse_optimizer.set_grad_accum_steps(K)`（[trainer.py](../recis/framework/trainer.py#L317-L318)）。
  * 前 $K-1$ 步：进入 `HashTable` 的梯度已经被 `accelerator.backward` 缩放了 $1/K$，C++ 侧 `Hashtable::AcceptGrad()`（[csrc/embedding/hashtable.cc](../csrc/embedding/hashtable.cc#L149-L155)）将每步的 `(index, grad)` **追加存入** vector 队列；
  * `SparseOptimizer.step()`（[recis/optim/sparse_optim.py](../recis/optim/sparse_optim.py#L90-L109)）每步递增 `self._local_step += 1`，仅当 `_local_step % K == 0` 时调用 C++ 更新——C++ `Hashtable::Grad()`（[hashtable.cc](../csrc/embedding/hashtable.cc#L157-L198)）把 $K$ 步累积的碎片梯度拼接、按 ID 去重并 `index_add_` 合并成紧凑稀疏张量再做融合更新。
  * **⚠️ 强顺序约束**（[trainer.py](../recis/framework/trainer.py#L884-L892)）：必须**先 `step()` 再 `zero_grad()`**，因为 `step()` 负责递增 `_local_step`，而 `SparseOptimizer.zero_grad()`（[sparse_optim.py](../recis/optim/sparse_optim.py#L111-L127)）直接判断同一个 `_local_step % K == 0` 决定是否清空 C++ 梯度队列。

---

## 5. 多阶段编排：交错训评（`train_and_evaluate`）与窗口化训练（Window IO）

工业界推荐训练常按时间窗口（如按小时/天分区表）连续滚动训练并交错评估，`Trainer` 原生支持 4 种入口：
* `train()`（`L492`）、`evaluate()`（`L520`）、`train_and_evaluate()`（`L544`）、`server()`（`L604`）。
* **窗口化交错训评**（`_train_eval_loop_by_window`，[trainer.py](../recis/framework/trainer.py#L689-L748)）：
  * 通过检测 `hasattr(dataset, "_window_paths")` 自动切换至 Window 模式（工厂位于 [recis/io/window_io.py](../recis/io/window_io.py#L290)）；
  * 在单循环内交替执行：**拉取训练窗口 $i$ → 训练完该窗口 → 拉取评估窗口 $i$ → 评估完该窗口**，每窗口边界通过 `sync_exit_flag` 对齐；
  * 窗口模式下 `hook.window_mode()` 会自动关闭按步保存，改为严格按窗口边界落盘，并把窗口读偏移 `_read_offset` 通过 `ExtraFields` 写入 Checkpoint 实现精确续读。

---

## 6. Hook 生命周期体系与分布式指标汇总

### 6.1 `Hook` 基类的 14 个真实回调点（[recis/hooks/hook.py](../recis/hooks/hook.py#L1-L82)）

按执行顺序排列：
`start` → (`window_mode`) → `before_epoch` → `before_window` → `before_step` → (`out_off_data`) → `after_data` → `after_backward` → `after_step` → `after_train`/`after_eval` → `after_window` → `after_epoch` → `end`。

### 6.2 `Trainer` 自动挂载 vs. 用户按需挂载的 Hooks

* **自动挂载**（[trainer.py](../recis/framework/trainer.py#L401-L466)）：
  1. `LoggerHook`（日志打印 QPS 与全局指标）；
  2. `CheckpointSaveHook`（管理 `_global_step`/`_epoch` 递增与定时落盘）；
  3. `CheckpointLoadHook`（启动 `restore()`，并支持训练中按步/窗口动态热加载 `ModelBank`）；
  4. `_InitialProfilerHook`（第 7–9 步自动采一次轻量化 FLOPS/MFU 供监控上报，第 10 步前释放 Kineto 防冲突）；
  5. `_LocalTimelineProfilerHook`（环境变量开启时自动导 trace）；
  6. `MetricReportHook`（周期上报 QPS、MFU 以及每张 `HashTable` 的活跃 ID 数与显存占用）。
* **常用可扩展 Hooks**（[recis/hooks/__init__.py](../recis/hooks/__init__.py#L1-L52)）：
  * [HashTableFilterHook](../recis/hooks/filter_hook.py#L8-L121)：每步更新各表 step 计数，按 `filter_interval` 周期性触发特征淘汰；
  * [ClipGradNormHook](../recis/hooks/clip_grad_norm_hook.py#L5-L29)：在 `after_backward` 对**稠密参数 + 稀疏 HashTable** 联合做全局梯度裁剪；
  * [MemoryAccessHook](../recis/hooks/memory_access_hook.py#L9-L153)：在第 13 步动态拦截自定义算子，打印单算子读写字节数与真实带宽（GB/s，直接对应论文中的 **MBU 分析**）；
  * [ModuleFlopsHook](../recis/hooks/module_flops_hook.py#L49-L210) / [ProfilerHook](../recis/hooks/profiler_hook.py#L46-L212) / [NvtxProfileHook](../recis/hooks/nvtx_profile_hook.py#L30-L139)：多粒度性能剖析工具。

### 6.3 指标注册与分布式同步

* **轻量全局注册表**（[recis/framework/metrics.py](../recis/framework/metrics.py#L8-L38)）：模型前向内随时调用 `add_metric(name, val)`，`Trainer` 在 `after_step` 统一取出传给 `LoggerHook`。
* **分布式 `AUROC`**（[recis/metrics/auroc.py](../recis/metrics/auroc.py#L236-L271)）：维护 200 分桶混淆矩阵计数，使用**异步 `dist.all_reduce(..., async_op=True)`** 将通信延迟隐藏到后续计算中。
* **分布式 `Gauc`**（[recis/metrics/gauc.py](../recis/metrics/gauc.py#L132-L215)）：先调用 C++ 算子 `torch.ops.recis.gauc_calc` 算本卡各 Group 的 `(auc, count)`，再将加权和与总计数移回 GPU 做 `dist.all_reduce` 汇总。

---

## 7. 阶段一自检题

1. 如果你在 `Trainer` 外部把 `CheckpointSaveHook` 删掉，直接调用 `trainer.train()` 会发生什么现象？（提示：看 `_epoch` 的更新位置。）
2. 为什么 `loss.item()` 要刻意放在 [trainer.py](../recis/framework/trainer.py#L894) 整个 `_train_step` 的最后一行，而不是算完 `loss = self.model(data)` 后立刻打印？
3. 假设你想在自己的推荐模型里同时用 `DeepSpeed ZeRO` 或 `FSDP` 替代 `Accelerate DDP`，基于阶段一看到的解耦方式，需要改动哪些边界？（提示：`filter_out_sparse_param`、梯度累积缩放与 `Saver` 仍可完全复用，核心只需调整 `Accelerator` 包装层。）
