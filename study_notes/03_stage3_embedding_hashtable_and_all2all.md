# 阶段三（Day 6–12，🔥 全书最核心）：动态 Embedding 引擎、两级存储与分布式 All-to-All

> **对应方案**：方案 A+（Python 编排与通信全量精读 + C++ 存储引擎逐模块精读 + CUDA 并行算法思想）
> **建议耗时**：6–7 天（约 10–14 小时）
> **核心目标**：吃透 RecIS 最硬核的三大机制——① **多表合并与 12-bit ID 编码**；② **两级动态存储（`IdMap` + `SlotGroup` + `IdAllocator`）与准入淘汰**；③ **分布式前反向 All-to-All 通信与防冲突归约**。

---

## 1. 两级多表合并机制（`EmbeddingEngine` → `HashTable` → `ChildrenInfo`）

工业推荐模型动辄有几百上千张逻辑 Embedding 表，如果逐表查表和通信，会造成海量碎小 All-to-All 与 Kernel Launch。RecIS 在 [embedding_engine.py](../recis/nn/modules/embedding_engine.py#L27-L559) 中设计了**存储级 + 运行时级**两层合并：

### Level A：存储级合并（`HashTableCoalescedGroup`）
* **合并依据**：[EmbeddingOption.coalesced_info()](../recis/nn/modules/embedding.py#L299-L315) 将 `{dim, dtype, device, initializer, grad_reduce_by, sparse_grad_group_*, filter_hook}` 序列化为 JSON 并取 SHA-256。
* **物理表生成**：[EmbeddingEngine.__init__](../recis/nn/modules/embedding_engine.py#L686-L722) 把签名完全一致的逻辑子表（按 `shared_name` 去重）合并为**同一张物理 `HashTable`**（命名为 `CoalescedHashtable_<sha256>`，冻结表追加 `_Frozen`）。
* **子表编号**：每个逻辑子表分配一个单调递增的整数 `encode_id = 0, 1, 2, ...`。

### Level B：运行时批次合并（`RuntimeGroupFeature`）与 12-bit ID 编码
* **二次分组**：同一张物理表内，不同特征可能有不同的 `combiner`（`sum`/`mean`/`tile`）、`use_weight`、`trainable`、`admit_hook` 或 `fp16_enabled`。`EmbeddingEngine.group_features()`（[embedding_engine.py](../recis/nn/modules/embedding_engine.py#L780-L816)）再按 [runtime_info()](../recis/nn/modules/embedding.py#L317-L330) 分成若干 `RuntimeGroupFeature`（`no_reduce=True` 的特征独占一组）。
* **核心编码技巧 — 64-bit ID 高位打包（`ids_encode`）**：
  多个逻辑子表的原始 ID 可能撞号（例如 `user_id=100` 和 `item_id=100`）。为了把它们无冲突地塞进同一张物理 `HashTable`，[ChildrenInfo](../csrc/embedding/children_info.h#L12-L37) 与 [ids_encode_kernel.cu](../csrc/ops/ids_encode_kernel.cu#L16-L59) 采用经典的**位打包（Bit-Packing）**：
  ```text
  64-bit Coalesced ID 内存布局:
  ┌─────────────────────────┬───────────────────────────────────────────────────┐
  │  高 12 位 [63 .. 52]     │              低 52 位 [51 .. 0]                   │
  │  child_index (0..4094)  │         raw_id & ((1ULL << 52) - 1)               │
  └─────────────────────────┴───────────────────────────────────────────────────┘
  ```
  * 单张合并物理表最多容纳 **4095 张逻辑子表**（`(1 << 12) - 1`）；
  * `RuntimeGroupFeature.coalesce()`（[embedding_engine.py](../recis/nn/modules/embedding_engine.py#L531-L558)）用一个融合 CUDA Kernel `torch.ops.recis.ids_encode` 一次性完成多表编码拼接，并用 `torch.ops.recis.merge_offsets` 合并多表 CSR 偏移量。
  * **幂等性设计**：`coalesce()` 是幂等的，使得阶段四的 Side-Stream 预取可以在 `forward()` 之前安全提前执行。

---

## 2. 分布式前向查找全链路（5 步走 + 通信真相核实）

> **🔍 源码级真相核实（比论文更重要）**：
> RecIS 论文里讨论了分层通信思想，但在当前开源 `v1.2.18` 源码中（经逐文件排查 `recis/` 与 `csrc/`），**Embedding 引擎实际采用的是扁平的 `torch.distributed.all_to_all_single`（未实现机内 NVLink → 跨机 RDMA 两级分层路由）**。它减少通信与计算开销的真实工程手段是：**① 发送端与接收端双重去重 + ② 跨 Group 异步通信流水线（Inter-Group Async Pipelining）**。

### 2.1 跨组异步编排（[EmbeddingEngine.forward](../recis/nn/modules/embedding_engine.py#L727-L754)）

`EmbeddingEngine.forward` 不逐组串行等待，而是把所有 `(ht_name, runtime_info)` 分组排成 **4 轮横扫流水**：
1. `group_features()`：按组归拢（或直接消费预取结果）；
2. `group_exchange_ids()`（`L831-L849`）：一次性为**所有组**并发挂起异步 ID `all_to_all_single`；
3. `group_exchange_embs()`（`L851-L869`）：逐组等待 ID 到达 → 查本地 `HashTable` → 并发挂起异步 Embedding 回传 `all_to_all_single`；
4. `group_reduce()` + `split_group_embs()`（`L871-L950`）：等待 Embedding 到达 → 分段归约 → 按子表切分还原形状并合并直出特征。

### 2.2 单组完整 5 步前向流水线

```text
输入: 合并后的 coalesced_ids [N_raw], offsets, weights
  │
  ▼ [Step 1] 发送端去重 + 按目标卡分桶: torch.ops.recis.ids_partition
  │   ├─ 虚拟分片环固定 65536 桶 (slice_size = 65536, 与 gen_slice 一致)
  │   └─ CUDA 妙招 (ids_partition_kernel.cu):
  │      双射位旋转 (u << 48) | (u >> 16) 把低 16 位(桶号)转到最高 16 位
  │      → 仅需 1 次 thrust::sort_by_key 同时完成「按目标卡分桶」+「组内去重」！
  │      输出: unique_ids (按目标卡排好序), segment_size[W], reverse_indices
  │
  ▼ [Step 2] 两阶段 ID 交换: DynamicEmbedding.exchange_ids [embedding.py:599-664]
  │   ├─ 同步 all_to_all_single 交换各卡发送条数 segment_size
  │   └─ 异步 all_to_all_single (async_op=True) 发送 unique_ids 到对应属主卡
  │
  ▼ [Step 3] 属主卡本地二次去重 + 查表: HashTable.forward [hashtable.py:311-392]
  │   ├─ 二次去重: ids, index = recv_ids.unique(return_inverse=True)
  │   │   (把不同卡发来的相同 ID 合并成 1 次本地查表！)
  │   ├─ HashTableLookupHelpFunction.apply(ids, _hashtable_impl, _backward_holder, admit_hook)
  │   │   └─ C++ Hashtable::EmbeddingLookup(ids, readonly) → 返回 (emb_idx, embedding)
  │   ├─ 用 Grad*Function 包裹 torch.ops.recis.gather(index, embedding) 还原为发件人顺序
  │   └─ 调用 _filter_hook_impl(emb_idx) 刷新该批活跃 ID 的最后访问步数
  │
  ▼ [Step 4] 反向 All-to-All 回传 Embedding: EmbeddingExchange [embedding.py:33-90]
  │   └─ 异步 all_to_all_single 按 block_size=prod(emb_shape) 缩放分片大小，回传向量
  │
  ▼ [Step 5] 还原并做分段归约 (Pooling): ragged_embedding_segment_reduce [embedding_ops.py:409-430]
      ├─ 若 no_reduce=True → 直接包装为 NoReduceEmbedding 返回 (供 Attention/序列模型自取)
      ├─ 自适应双路径分发:
      │   ├─ 短多值 (平均袋长 <= 5 且非 tile) → Sparse COO 路径 (segment_sum 向量化 atomicAdd)
      │   └─ 长序列 (平均袋长 > 5 或 tile)    → Ragged CSR 路径:
      │       • sum/mean: 1 个 CUDA Block(256线程) 独占 1 个 Segment，零跨块写冲突，
      │                   mean 权重和用 cub::BlockReduce 在共享内存归约
      │       • tile: 3D Grid 核函数 ragged_tile 批量按不同序列长度拷贝/补零
      └─ 切分还原各逻辑特征原始形状
```

> **细节提示**：CPU 与 CUDA 路径的 `ids_partition` 存在一处细微差异——CPU 用 `abs(fmod(id, 65536))`（[ids_partition.cc](../csrc/ops/ids_partition.cc#L6-L38)），CUDA 用无符号掩码 `id & 65535`（[ids_partition_kernel.cu](../csrc/ops/ids_partition_kernel.cu#L35-L165)）；对于负 `int64` ID 两者映射桶不同，生产分布式集群应统一在 GPU 端运行。

---

## 3. 分布式反向传播与 4 种稀疏梯度聚合模式

反向传播沿原路严格对称回传，关键在解决**“如何钩住 PyTorch 自动求导图”**和**“多卡并发命中同一 ID 时梯度怎么聚”**两个架构难题：

```text
Loss.backward()
  ├─ [1] Segment Reduce Backward (ragged_embedding_segment_reduce 反向)
  │       将样本梯度 scatter/index_add 回本地去重后的 [N_unique_local, D]
  ├─ [2] EmbeddingExchange.backward [embedding.py:92-127]
  │       反转 input/output split sizes，执行同步 dist.all_to_all_single，把梯度发回属主卡
  ├─ [3] 接收端按 grad_reduce_by 聚合多卡梯度 [hashtable.py:359-385, 720-919]
  │       ├─ "worker" (默认): GradWorkerMeanFunction  → grad / WORLD_SIZE 后按 index 累加
  │       ├─ "id"           : GradIDMeanFunction      → 按命中同一 ID 的卡数求均值
  │       ├─ "worker_sum"   : GradWorkerSumFunction   → 同时算 sum(g_w) 与 sum(g_w^2)
  │       │                   直接调用 accept_grad + accept_grad_sq，并标记 _grad_already_handled=True
  │       └─ "group_sum"    : GradGroupSumFunction [sparse_grad_group_ops.py:239-335]
  │                           按 worker 分组先组内归约再跨组算和与平方和（支持 dense / compact /
  │                           chunk_compact 三种显存优化实现，防大组数 OOM）
  ├─ [4] HashTableLookupHelpFunction.backward [hashtable.py:689-717]
  │       由哑张量 self._backward_holder (requires_grad=True) 触发！
  │       若尚未被处理，调用 hashtable.accept_grad(index, grad)；最后返回全 None
  └─ [5] C++ 梯度缓冲与延迟合并 [csrc/embedding/hashtable.cc:149-260]
          AcceptGrad / AcceptGradSq 将 (index, grad) 追加到 std::vector 缓冲，
          等稀疏优化器 step() 时调用 Hashtable::Grad() 一次性 unique + index_add_ 聚合成 sparse_coo_tensor
```

---

## 4. C++ 两级动态存储架构（`Hashtable` = `IdMap` + `SlotGroup`）

这是 RecIS 最具借鉴价值的 C++ 系统设计，源码集中在 `csrc/embedding/`。核心思想是**将“逻辑 ID 检索”与“物理连续内存块管理”彻底解耦**：

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  C++ Hashtable [csrc/embedding/hashtable.h:31-230]                      │
│                                                                         │
│  [一级存储: IdMap]  64-bit Encoded ID  ──▶  稠密物理行号 Offset (0,1,2..)│
│   ├── CPU 模式: CpuIdMap  (ska::flat_hash_map + mutex + parallel_for)   │
│   ├── GPU 模式: GpuIdMap  (cuco::flat_hash_map, 0.60负载因子自动Rehash,  │
│   │                        CUDA 4线程 Cooperative Group 合并探测)       │
│   └── 配合 IdAllocator (分块 LIFO 空闲行号栈, block=10240, 淘汰行号秒回收)│
│                                      │                                  │
│                     block_idx = offset / block_size                     │
│                     row_idx   = offset % block_size                     │
│                                      ▼                                  │
│  [二级存储: SlotGroup]  多个按相同 Block 对齐的连续分片槽位 [slot_group.h] │
│   ├── Slot "embedding"        : [Block_0, Block_1, ...] (每个[B, D])    │
│   ├── Slot "exp_avg" / "sum"  : [Block_0, Block_1, ...] (优化器状态)     │
│   ├── Slot "exp_avg_sq"       : [Block_0, Block_1, ...] (优化器状态)     │
│   └── Slot "step_filter"      : [Block_0, Block_1, ...] (过滤步数 int64) │
│   (每次增量扩容 ReserveBlocksForIds 时，所有 Slot 同步追加新 Block！)     │
└─────────────────────────────────────────────────────────────────────────┘
```

### 4.1 一级存储：`IdMap` 与 `IdAllocator` 精要
1. **`CpuIdMap`**（[cpu_id_map.cc](../csrc/embedding/cpu_id_map.cc#L8-L186)）：底层用 `ska::flat_hash_map<int64_t, int64_t>`；`Lookup` 先 `torch::parallel_for` 并行探测收集未命中 ID，再批量向 `IdAllocator` 申请行号并写回；`LookupReadOnly` 无锁并行探测，未命中写 `kNullIndex (-1)`。
2. **`GpuIdMap`**（[gpu_id_map.cu](../csrc/embedding/gpu_id_map.cu#L11-L135)）：
   * 底层使用 NVIDIA `cuCollections` 的**动态可扩展** **`cuco::flat_hash_map`**（不是固定容量 `static_map`！），初始容量 64 万（~10MB），设定 `EmptyKey=-1`、`ErasedKey=-2`；
   * 探测/插入/删除均采用 `cg::tiled_partition<4>`（4 线程协作组做合并访存线性探测）；当 `num_keys + size >= 0.60 * capacity` 时自动翻倍 Rehash 并清理墓碑（`ErasedKey`）；
   * `Lookup` 流程：`find_and_mask` → `cumsum` 统计新增数（1 次 D2H）→ `IdAllocator::GenIds` 分配行号 → `mask_key_index_op` / `scatter_ids_with_mask_op` 压缩回填 → 批量 `insert`。
3. **`IdAllocator` 分块 LIFO 行号回收器**（[id_allocator.cc](../csrc/embedding/id_allocator.cc#L8-L64)）：
   * 维护水位线 `cur_size_`、空闲数 `free_size_` 和分块空闲栈 `free_blocks_`（每块存 10240 个已淘汰的行号）；
   * 分配新 ID 时（`generate_ids_op`）优先从空闲栈弹出旧行号复用，栈空才递增水位线，**从根源消除特征淘汰后的内存空洞**。

### 4.2 二级存储：`SlotGroup`、动态扩块与 CPU Pinned 异构优化
* **`SlotGroup` 协同托管**（[slot_group.cc](../csrc/embedding/slot_group.cc#L139-L225)）：
  * 每个 `Slot` 持有一组定长 Tensor 块（`block_size` 默认 10240），行号 `idx` 直接寻址到 `values[idx / block_size][idx % block_size]`；
  * 当 `IdMap` 分配出行号使总量逼近容量时，[Hashtable::ReserveBlocksForIds](../csrc/embedding/hashtable.cc#L381-L388) 触发 `slot_group_->IncrementBlock()`，**同步为 Embedding、所有优化器状态、过滤槽位各自追加 1 个初始化好的连续块**，保证所有槽位 1:1 严格对齐。
* **CPU 存储 + Pinned Memory 异步 DMA**（[hashtable.cc](../csrc/embedding/hashtable.cc#L121-L147)）：
  * 当表大到放不下显存而将 `device="cpu"` 且开启 `use_pinned_memory=True` 时，`CreateOutput` 直接在锁页内存分配 `index` 和 `out_embedding`，使 Python 层的 `.to("cuda", non_blocking=True)` 走真正的异步 DMA 传输。
* **分块读写算子 `block_ops`**（[block_ops.cc](../csrc/ops/block_ops.cc#L8-L448) & [kernel](../csrc/ops/block_ops_kernel.cu#L18-L404)）：
  * `block_gather` / `block_insert` / `block_insert_with_mask` / `block_filter` 在 GPU 上用 2D 向量化（最高 16B `float4`）并发读写非连续块数组；其中 `block_insert` 专门针对 `num_emb == 1` 做了广播特化（用于每步更新 `step_filter` 槽位）。

---

## 5. 特征准入（`AdmitHook`）与淘汰回收（`FilterHook`）

核心源码：[hashtable_hook.py](../recis/nn/hashtable_hook.py)、[hashtable_hook_impl.py](../recis/nn/modules/hashtable_hook_impl.py)、[filter_hook.py](../recis/hooks/filter_hook.py)。

1. **准入控制（`AdmitHook`）**：
   * 属于 `runtime_info`，允许同一张合并表内同时服务“只读特征”和“读写特征”。
   * 当前开源版支持 `AdmitHook("ReadOnly")`：调用 `EmbeddingLookup(ids, readonly=True)`，未命中 ID 写 `-1`，`block_gather` 对 `-1` 填零，`block_insert` 自动忽略 `-1`，做到完全不污染表状态。
2. **基于步数的过期淘汰与行号回收（`GlobalStepFilterHookImpl`）**：
   * **建槽**：初始化时在 `SlotGroup` 中挂一个 `[block_size, 1]` 的 `int64` 步数槽位；
   * **每步打标**：每次训练前向完成 `HashTable.forward`（[hashtable.py](../recis/nn/modules/hashtable.py#L386)），用广播模式 `block_insert` 把当前 `_global_step` 写入命中行号的过滤槽；
   * **定期淘汰**：`HashTableFilterHook.after_step`（[filter_hook.py](../recis/hooks/filter_hook.py#L82-L121)）每步递增计数，每隔 `filter_interval` 步执行：
     1. `id_map_->SnapShot()`（GPU 上用 `cub::DeviceSelect::If`）拉出全部活跃 `(id, offset)`；
     2. `torch.ops.recis.block_filter` 标出 `last_step < current_step - filter_step` 的过期项；
     3. 调用 [Hashtable::Delete(ids, index, preserve_slot)](../csrc/embedding/hashtable.cc#L405-L418)：
        * 从 `IdMap` 擦除 Key，并把行号压回 `IdAllocator` 空闲栈；
        * **遍历 `SlotGroup` 除 `preserve_slot` 外的全部槽位（包括 Embedding 和所有优化器动量！）**，用各自的初始化器原地重置为初始值——确保被复用的行号是干净的新状态！
3. **逻辑清理 `Clear(child)` vs. 物理重置 `Reset()`**：
   * `Clear(child)` 通过右移 52 位筛出单个逻辑子表的全部条目并 `Delete`，**仅回收行号、保留已分配块内存**（用于 ModelBank 热重载单表）；
   * `Reset()` 直接重建 `IdMap` 与 `SlotGroup`，**彻底释放全部显存/内存**。

---

## 6. 阶段三自检题

1. 为什么 `HashTable` 前向既要在发送端做一次去重（`ids_partition`），又要在属主卡接收端做第二次去重（`recv_ids.unique()`）？这两次去重各自省掉了什么开销？
2. `Hashtable::Delete` 淘汰过期特征时，如果只从 `IdMap` 删除 Key 并把行号放回 `IdAllocator`，而忘了调用 `SlotGroup::ResetSlotByIndex` 重置优化器状态槽，训练会出现什么隐蔽 Bug？
3. 假设一个物理合并 `HashTable` 同时合并了 10 张特征表，现在想给其中 1 张表设成“评估/只读”、另 9 张正常训练，RecIS 是通过哪两级分组（`coalesced_info` vs `runtime_info`）实现这一点的？
