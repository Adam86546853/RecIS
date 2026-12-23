# 阶段二（Day 3–5）：数据流（`ColumnIO`）、`RaggedTensor` 与特征工程融合（`FeatureEngine`）

> **对应方案**：方案 A+（Python 编排 + C++ 调度架构 + CUDA 并行设计思想）
> **建议耗时**：3 天（约 4–6 小时）
> **核心目标**：掌握 RecIS 如何消除推荐系统前端的“IO 墙”与“碎算子 Launch 墙”——从 `column_io` 零拷贝组装 `RaggedTensor`，到 `FeatureEngine` 跨特征水平融合为向量化 CUDA Kernel。

---

## 1. 端到端数据管道架构（`ColumnIO` → `DatasetBase` → `Prefetch`）

所有数据后端（[OrcDataset](../recis/io/orc_dataset.py#L33-L244)、[OdpsDataset](../recis/io/odps_dataset.py#L93-L333)、[OdpsComboDataset](../recis/io/odps_combo_dataset.py#L27-L420)、[LakeStreamDataset](../recis/io/lake_dataset.py#L89-L299)）都继承自 [DatasetBase](../recis/io/dataset_base.py#L179-L736)，只需实现 `_shard_path()` 与 `make_dataset_fn()` 两个钩子，即可复用同一套 9 级 C++/Python 混合流水线（见 [DatasetBase._build_dataset](../recis/io/dataset_base.py#L659-L733)）：

```text
[1] 路径分片 (_shard_path): 将 worker_idx × DataLoader sub_id 折算为全局分片号
        │
[2] C++ 并发交错读 (.parallel, cycle_length=read_threads_num, sloppy=True)
        │
[3] 可选 C++ 打包前变换 (_map_funcs_internal, 适合字符串/行级预处理)
        │
[4] C++ 列式打包 (.pack, parallel=pack_threads_num)
    ├─ 直接输出到 CPU / Pinned Host (device="pin") / GPU (device="cuda")
    └─ 若 compress=True，生成 `_indicator` 支持样本组公共特征压缩
        │
[5] C++ 预取队列 (.prefetch) ── 与 Python 消费异步解耦
        │
[6] StateDataset (断点续读: serialize / deserialize IO 迭代器状态)
        │
[7] MapDataset:
    ├─ _convert_raw_to_ragged: 零拷贝 torch.from_dlpack → Tensor / RaggedTensor
    └─ 用户自定义 transform / map / filter
        │
[8] 可选 Python 后台线程预取 (PrefetchDataset, 有界 Queue)
        │
[9] WrapEndDataset: 包装输出为 (is_end: bool, data) 配合多卡同步退出
        │
[10] (Trainer 层) CudaPrefetchDataset: 独立 CUDA Side-Stream 预取 H2D + FeatureEngine
```

### 1.1 关键设计细节

1. **零拷贝 DLPack + 延迟形状求值**（[_convert_raw_to_ragged](../recis/io/dataset_base.py#L92-L176)）：
   * `column_io` 返回原始列缓冲区后，RecIS 直接调用 `torch.from_dlpack(...)` 零拷贝封装为 PyTorch Tensor。
   * 对变长列，注意 `column_io` 输出的 splits 顺序是**从内到外**，而 `RaggedTensor` 要求**从外到内**，因此会反转：`row_splits = [torch.from_dlpack(d) for d in data[1:][::-1]]`。
   * 构造 `RaggedTensor` 时，`dense_shape` 仅填外层维度 `(batch_size, -1, ...)`，**刻意不计算内层 max length**，避免在 IO 阶段触发昂贵的 GPU→CPU 同步（D2H Sync）。
2. **`trans_int8=True` 把 Hash 下推到 GPU**（[varlen_feature](../recis/io/dataset_base.py#L315-L376)）：
   * 若在 IO 注册特征时设置 `trans_int8=True`，`column_io` 跳过 CPU Hash，直接输出原始 `int8` 字节流 + 字节级偏移，交由后续 GPU 上的 `FusedHashOP` 批量并行 Hash，大幅减轻 CPU 压力。
3. **Windowed IO 工厂**（[window_io.py](../recis/io/window_io.py#L290-L1159)）：
   * 支持将超长 ODPS/Lake 表按行数或时间步（`step_mins`）切分为多个窗口，支持多表按比例混排（`_parse_proportion`），并在窗口级别持久化 `_read_offset`。

---

## 2. `RaggedTensor`：为什么 PyTorch 原生不够用？

核心源码：[recis/ragged/tensor.py](../recis/ragged/tensor.py#L9-L1017)。

### 2.1 数据结构（5 个字段）

```text
RaggedTensor (逻辑维度 K + 1)
 ├── _values      : 1D 连续张量，存放所有叶子元素（字符串存平坦 int8 字节流）
 ├── _offsets     : List[Tensor]（长度 K，CSR 前缀和，顺序：从外层到内层）
 │    ├── 2D Ragged (len=1): (Batch, var_len)       如多值离散特征 / 行为序列
 │    └── 3D Ragged (len=2): (Batch, var_seq, var_m) 如“行为序列里每个商品带多个类目”
 │                            或 2D 变长字符串（offsets[0]=样本→串，offsets[1]=串→字节）
 ├── _weight      : Optional[1D Tensor]，与 _values 1:1 对齐的权重（加权多热特征）
 ├── _dense_shape : tuple，支持惰性 -1；仅在显式调用 real_shape()/get_shape() 时求值
 └── _pad_info    : Optional[RaggedPadInfo]（记录 2D 截断/填充的 drop_nums & pad_nums）
```

### 2.2 核心算子与设计理由

* **为什么不用 PyTorch 原生方案？**
  1. **Dense Padding**：推荐场景序列长度呈极端幂律倾斜（最大 1000、均值 5），Padding 会浪费数十倍显存与 HBM 带宽；
  2. **`sparse_coo_tensor`**：需要存储 `rank × nnz` 的 `int64` 坐标数组（比 CSR `offsets` 体积大得多），且缺乏 GPU 原生截断/交叉算子；
  3. **PyTorch `NestedTensor` (NJT)**：仅支持**单层**变长维度，不支持推荐里高频出现的 **3D 嵌套变长（序列套多值 / 变长字符串字节流）**，也没有一等公民 `_weight`、零拷贝 DLPack 构造与 RecSys 融合 CUDA 算子。
* **核心转换与切片**：
  * `to_dense()`（[tensor.py](../recis/ragged/tensor.py#L231-L249) → [ragged_to_dense_kernel.cu](../csrc/ops/ragged_to_dense_kernel.cu#L31-L144)）：采用源自 FBGEMM 的寄存器展开树遍历 `walk_down_tensor_storage_tree_`（[ragged_common.cuh](../csrc/ops/ragged_common.cuh#L36-L64)，最多支持 5 层嵌套），配合共享内存偏移缓存加速。
  * `from_dense()`（[tensor.py](../recis/ragged/tensor.py#L275-L300) → [dense_to_ragged_kernel.cu](../csrc/ops/dense_to_ragged_kernel.cu#L42-L83)）：支持剔除 `invalid_value` 尾缀后做 Thrust 前缀和紧缩。
  * `to_sparse()`（[ragged_to_sparse.cc](../csrc/ops/ragged_to_sparse.cc#L43-L89)）：注意**仅支持 CPU**，CUDA 上会抛 `NotImplemented`。
  * `__getitem__`（[tensor.py](../recis/ragged/tensor.py#L630-L1017)）：外层连续切片为 $O(1)$ 零拷贝偏移切片；跨步/内层切片通过 `repeat_interleave + cumsum` 在设备上向量化构造 gather 索引。

---

## 3. `FeatureEngine`：声明式特征链与自适应水平融合

核心源码：[feature.py](../recis/features/feature.py)、[op.py](../recis/features/op.py)、[feature_engine.py](../recis/features/feature_engine.py)、[fused_op_impl.py](../recis/features/fused_op_impl.py)。

### 3.1 编译与深度对齐融合机制（`FeatureEngine._compile`）

每个 `Feature` 内部是一条有序算子链（必须以 `SelectField` 或 `SelectFields` 开头，后接 `Hash` / `Mod` / `Bucketize` / `SequenceTruncate` / `Mask` / `IDMultiHash` / `StringMultiHash` / `FeatureCross` 等）。

[FeatureEngine._compile](../recis/features/feature_engine.py#L242-L261) 的融合调度非常直观——**按“算子链深度（Step）”纵向分层、按“算子类型”横向合并**：

```text
特征 A:  SelectField  ──▶  Hash(farm)  ──▶  Mod(10000)  ──▶  SequenceTruncate(2D)
特征 B:  SelectField  ──▶  Hash(farm)  ──▶  Mod(50000)  ──▶  SequenceTruncate(2D)
特征 C:  SelectField  ──▶  Bucketize   ──▶  FeatureCross
             │                 │                 │                    │
             ▼                 ▼                 ▼                    ▼
         [Step 0]          [Step 1]          [Step 2]             [Step 3]
        NonFuseGroup     ├─ FusedHashOP    ├─ FusedModOP        └─ FusedCutoffOP
        (逐个选列)        │  (A, B 合1次    │  (A, B 合1次          (A, B 合1次
                         │   CUDA Launch)  │   128-bit 向量化)       3阶段融合)
                         └─ FusedBoundary  └─ NonFuseGroup
                            (C 独立桶化)       (FeatureCross 未注册融合)
```

* **纵向依赖保证**：`ExecutionStep` 按深度 `step_idx = 0, 1, 2, ...` 严格顺序执行，天然满足单特征内部的数据依赖（不跨深度做 DAG 提升）。
* **横向二次细分组**：同一深度内，先按 `type(op).__name__` 分进 `FuseExecutionGroup`，再在具体 `_FusedOP` 内部按异构参数二次切分：

| 基础算子 (`op.py`) | 融合实现 (`fused_op_impl.py`) | 二次细分组维度 | 底层 C++/CUDA 算子 |
| :--- | :--- | :--- | :--- |
| `Bucketize` | `FusedBoundaryOP` (`L131`) | 无（初始化即预传边界到 CUDA） | `fused_bucketized` |
| `Mod` | `FusedModOP` (`L181`) | 无 | `fused_uint64_mod` |
| `Hash` | `FusedHashOP` (`L225`) | 按 `hash_type`（`farm`/`ev_farm`/`murmur`）；消费最内层字节 offset 使 3D 变 2D | `fused_hash` |
| `SequenceTruncate` | `FusedCutoffOP` (`L294`) | 按 `(dtype, n_dims)`（2D / 3D），并更新 `dense_shape[1]` | `fused_ragged_cutoff_2D/3D` |
| `IDMultiHash` | `FusedMultiHashOP` (`L436`) | 展平 `特征数 × Hash 次数` 一次发射 | `fused_multi_hash` |
| `StringMultiHash` | `FusedStringMultiHashOP` (`L534`) | 两段：`int64→string` 批量转换 → 按 `hash_type` 分组 Hash → `Mod` | `fused_int64_to_string_int8` → `fused_hash` → `fused_uint64_mod` |
| `Mask` | `FusedMaskOP` (`L697`) | 按 `dtype` 拆分字符串掩码（`int8`）与数值掩码 | `fused_string_mask` / `fused_number_mask` |

### 3.2 什么时候会退化（Fallback）？

读懂退化条件，算法同学在写特征配置时就能直接写出**高融合率**的 Pipeline：
1. **未注册融合的算子**：`SelectField`、`FeatureCross` 及用户自定义 `_OP` 均进入 `NonFuseExecutionGroup` 顺序执行；
2. **深度错位**：两个特征都有 `Mod`，但特征 A 在第 1 步、特征 B 在第 2 步，它们落入不同 `ExecutionStep`，**无法融合**；
3. **参数异构**：同一深度内混用多种 `hash_type` 或不同 `n_dims`，会拆成多次 Kernel 启动；
4. **CPU 限制**：`fused_hash`、`fused_ragged_cutoff_2D/3D`、`fused_*_mask` 均为 **CUDA-only**，且 `FusedBoundaryOP` 硬编码 `.cuda()`，整个 `FeatureEngine` 融合设计面向 GPU 执行。

---

## 4. C++ 调度层与 CUDA 并行设计思想（A+ 视角：抓算法与带宽优化）

传统逐特征循环发 Kernel 的致命问题是：**数百个小特征触发数百次 Kernel Launch，且单次小张量吃不满 GPU SM 与显存带宽（MBU 极低）**。RecIS 在 `csrc/cuda/` 与 `csrc/ops/` 中用 4 个经典并行设计破解了这一瓶颈：

### 4.1 统一 2D Grid-Stride 水平融合（[element_wise_kernel.cuh](../csrc/cuda/element_wise_kernel.cuh#L12-L93)）
* 把 $N$ 个不同长度的特征张量指针表通过 `CudaVecParam`（[cuda_param.cuh](../csrc/cuda/cuda_param.cuh#L13-L91)，基于 Pinned Host 缓冲异步拷贝）传到 GPU；
* 仅发射**一次 2D Grid**：`dim3 grid(min(sm_count * 8, ceil(max_size / 256)), N)`：
  * **`blockIdx.y`** 决定当前块处理第几个特征（`vec_id`）；
  * **`blockIdx.x` + Grid-Stride 循环**按元素粒度并行扫过该特征的全部元素。
* 效果：把 $N$ 次 Kernel Launch 压成 **1 次**，所有 SM 并发吞吐不同特征。

### 4.2 128-bit 向量化访存打包（[packer.cuh](../csrc/cuda/packer.cuh#L7-L57)）
* 通过 `select_pack_size<A, C>` 自动选择 16 字节对齐的向量类型（如 `float4`、`int4`、`longlong2`）；
* 例如 [fused_uint64_mod_kernel.cu](../csrc/ops/fused_uint64_mod_kernel.cu#L35-L38) 开启 `with_pack=true`，用 `longlong2` 每次访存读写 2 个 `int64`，直接拉满 HBM 带宽利用率（MBU）。

### 4.3 自适应共享内存分派（[ragged_common.cuh](../csrc/ops/ragged_common.cuh#L89-L115)）
* 宏 `LAUNCH_KERNEL_SHMEM_DISPATCH` 在每次启动前动态查询硬件 `sharedMemPerBlock` 与静态共享内存占用：如果 `offsets` 偏移表放得进 Shared Memory，就走 `use_shared_mem=true` 模板把偏移表缓存在片上做极速二分查找；放不下则无痛回退全局内存，兼顾极致性能与超大 Batch 安全性。

### 4.4 两个最具代表性的复杂融合算子思路
1. **3 阶段融合序列截断（[fused_ragged_cutoff.cc](../csrc/ops/fused_ragged_cutoff.cc#L26-L316) & [kernel](../csrc/ops/fused_ragged_cutoff_kernel.cu#L44-L795)）**：
   * *单次大内存分配 + 零拷贝 Split*：把所有特征合并申请一块大输出缓冲区，最后用 `at::split_with_sizes` 零拷贝切分返回，大幅减少显存碎片与 `cudaMalloc`；
   * *三阶段*：① 2D Grid 算所有特征每行截断后长度；② 用 CUB 解耦回看分段前缀和（`cub::ScanTileState` + `BlockScan`）一次算出全部输出 `offsets`；③ **零丢弃快速路径**——若全部特征都未发生截断（`drop_nums == 0`），直接 `at::cat` 跳过拷贝核函数；否则按特征长度**中位数 `get_median(val_nums)`** 确定 `grid_x`（防止单个极长特征拖垮其他特征的空转块），配合共享内存偏移表完成并发拷贝。
2. **Ragged 特征交叉（[feature_cross_ragged.cc](../csrc/ops/feature_cross_ragged.cc#L16-L112) & [kernel](../csrc/ops/feature_cross_ragged_kernel.cu#L34-L421)）**：
   * *单值快速路径*：如果两侧特征每行长度全为 1（`is_diff_one`），直接 $O(B)$ 单遍完成 MurmurHash 交叉与权重相乘；
   * *通用多值路径*：先按行做 `cub::DeviceSegmentedRadixSort` + 共享内存块内去重，再做 `inclusive_scan` 算出每行笛卡尔积偏移，最后单核二分定位行号、整除/取模分解 `(i, j)` 并行哈希。

> **⚠️ 源码中的一处工程隐患（也是论文提到 MBU 仍有提升空间的原因之一）**：
> 在 [cuda_param.cuh](../csrc/cuda/cuda_param.cuh#L23-L28)（`~CudaVecParam()`）与 [element_wise_kernel.cuh](../csrc/cuda/element_wise_kernel.cuh#L91) 中，为了保证临时的设备指针表在核函数执行完前不被释放，源码调用了 **`cudaStreamSynchronize(stream)`**。当特征融合拆成多组小 Launch 时，频繁的流同步会打断 CPU 异步发射流水线（这也是阶段四里新一代算子改用 `CachingHostAllocator_recordEvent` 消除同步的原因）。

---

## 5. 阶段二自检题

1. 如果你在构造模型特征配置时，把 100 个特征的 `Mod` 算子有的放第 1 步、有的放第 2 步，会对 GPU 训练吞吐造成什么影响？应该怎么调整？
2. `RaggedTensor` 构造时把 `dense_shape` 的内层维度填成 `-1`，这项“懒求值”设计在分布式 GPU 训练中具体避免了哪类性能杀手？
3. 在 `fused_ragged_cutoff` 中，为什么 `grid_x` 选择按特征长度的**中位数（`get_median`）**而不是**最大值（`max`）**来设置？
