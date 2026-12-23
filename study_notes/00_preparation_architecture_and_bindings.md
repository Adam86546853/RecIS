# 准备阶段（Day 0）：仓库全景、构建体系与 Python ↔ C++ 边界机制

> **对应方案**：方案 A+（Python 编排 + C++ 系统架构层精读 + CUDA 并行算法思路）
> **建议耗时**：1 天（约 1.5–2 小时）
> **代码基线**：`alibaba/RecIS` `v1.2.18`（commit `bbac913`）

---

## 1. 本阶段核心目标

1. 建立 RecIS 仓库的**全局目录心智地图**，知道每一块功能在 Python 和 C++ 分别落盘在哪里。
2. 彻底打通 **Python 如何构建、加载并调用 C++/CUDA 扩展**（`setup.py` → `recis.so` → `TORCH_LIBRARY`），掌握读代码时的“跨层定位钥匙”。
3. 理解 **有状态 C++ 对象（`torch.classes.recis.*`）** 与 **无状态自定义算子（`torch.ops.recis.*`）** 的设计分工。

---

## 2. 仓库体量与目录全景

相比 TensorFlow / DeepRec 动辄数百万行的庞大体量，RecIS 的代码结构非常克制、边界极清晰：

| 层级 | 目录 | 规模统计 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **Python 编排层** | `recis/` | 14 个子包，约 128 个 `.py` 文件 | 模型抽象、训练编排、数据管道、特征配置、分布式通信调度、Hooks 与持久化管理 |
| **C++/CUDA 内核层** | `csrc/` | 11 个目录，约 182 个 C++/H + 28 个 `.cu` | 动态 HashTable、两级存储块、稀疏优化器、自适应特征融合算子、分布式序列化与负采样 |
| **第三方基建** | `third_party/` | 5 个目录 | `cuCollections`（NVIDIA GPU HashMap）、`cccl`（CUB/Thrust/libcudacxx）、`column-io`、`nlohmann` |
| **端到端示例** | `examples/` | 3 个渐进式示例 | `deepctr` → `deepfm`（经典稀疏+稠密） → `seq2seq`（带因果 Transformer 的序列模型） |
| **最佳实践文档** | `docs/` | API + `best_practice/` | 特征、Embedding、Checkpoint、WindowIO、RTP 线上对齐说明 |

### 2.1 Python ↔ C++ 模块全景映射图

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  训练编排、观测与外围扩展                                                     │
│  recis/framework/ (trainer, pipeline_utils, checkpoint_manager, server)    │
│  recis/hooks/     (checkpoint, filter, profiler, memory_access, flops...)  │
│  recis/metrics/   (gauc, auroc, mean)  |  recis/monitor/ ↔ csrc/monitor/   │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ 编排数据流 / CUDA Stream 流水线 / DDP (Accelerate)
        ┌───────────────────────────┼───────────────────────────┐
        ▼                           ▼                           ▼
┌───────────────────┐     ┌───────────────────────┐   ┌───────────────────────┐
│ 数据输入 & 负采样   │     │ 变长张量 & 特征工程     │   │ 动态 Embedding & 优化器 │
│ recis/io/         │ ──▶ │ recis/ragged/         │─▶ │ recis/nn/modules/     │
│  (orc/odps/lake/  │     │ recis/features/       │   │  (embedding_engine,   │
│   prefetch/window)│     │ recis/fg/ (FG/MC解析) │   │   hashtable, hooks)   │
│ recis/data/       │     │          ↕            │   │ recis/optim/ (7种稀疏) │
│  (gpu_shard_      │     │ csrc/ops/ (fused_*,   │   │          ↕            │
│   sampler等)      │     │  ragged_*, bucketize) │   │ csrc/embedding/       │
│        ↕          │     └───────────────────────┘   │  (hashtable, id_map,  │
│ third_party/      │                                 │   slot_group, optim)  │
│  column-io        │                                 │ csrc/ops/ (ids_*,     │
│ csrc/data/        │                                 │   block_*, segment_*) │
│ csrc/gpu_shard_   │                                 └───────────┬───────────┘
│  sampler/         │                                             ▼
└───────────────────┘                                 ┌───────────────────────┐
                                                      │ 持久化 & 文件系统抽象   │
                                                      │ recis/serialize/      │
                                                      │          ↕            │
                                                      │ csrc/serialize/       │
                                                      │  (saver/loader/reader)│
                                                      │ csrc/platform/ (posix)│
                                                      └───────────────────────┘
```

---

## 3. 构建体系与双 `.so` 扩展架构

精读 [setup.py](../setup.py#L92-L205) 可直接看清 RecIS 的全部编译产物：

1. **主引擎扩展 `recis/lib/recis.so`**（[setup.py](../setup.py#L92-L185)）：
   * **入口绑定文件**：[csrc/bind.cc](../csrc/bind.cc)
   * **编译目录**：`embedding`、`monitor`、`platform`、`distributed`、`ops`、`serialize`、`utils`、`data`
   * **核心编译依赖**：
     * `third_party/cuCollections/include`：GPU 端 `GpuIdMap` 的底层并发哈希表；
     * `third_party/cccl/{cub,thrust,libcudacxx}`：CUDA 并行排序/归约/扫描基元；
     * `-fopenmp` + `-lomp`：CPU 端 `CpuIdMap` 与序列化多线程并行；
     * 平台条件编译：自动识别 NVIDIA（`-DNV_PLATFORM=1`）或 AMD ROCm（`-DAMD_PLATFORM=1`）；
     * 内部版本开关 `INTERNAL_VERSION`（[setup.py](../setup.py#L120-L125)）：开源版默认关闭并排除 `platform/fslib`，仅使用标准 POSIX 文件系统抽象。
2. **GPU 分片负采样扩展 `recis/lib/gpu_shard_kernels.so`**（[setup.py](../setup.py#L188-L204)）：
   * 独立编译 `csrc/gpu_shard_sampler/`，供 `recis.data.gpu_shard_sampler` 直接导入。

### 运行时动态加载流程

在用户执行 `import recis` 时，[recis/__init__.py](../recis/__init__.py#L10-L16) 会执行：

```python
lib_path = os.path.join(pkg_path, "lib", "recis.so")
torch.classes.load_library(lib_path)
```

这一行调用会触发 [csrc/bind.cc](../csrc/bind.cc#L56) 中的宏 **`TORCH_LIBRARY(recis, m)`**，将全部 C++ 类与算子一次性注入 PyTorch 全局分发器（Dispatcher）。

---

## 4. Python ↔ C++ 双通道机制（读源码的万能定位钥匙）

通读 [csrc/bind.cc](../csrc/bind.cc#L56-L503) 会发现，Python 与 C++ 之间只通过**两种标准通道**交互：

### 通道 A：有状态 C++ 对象（`m.class_<T>` → `torch.classes.recis.*`）

* **定位**：对应 PyTorch 的 `nn.Module` / `Optimizer` 实例，在 C++ 内存/显存中**跨 Step 长期存活并维护状态**（由 `c10::intrusive_ptr<T>` 引用计数管理）。
* **为什么必须存在**：PyTorch 原生 `Tensor` 是静态固定形状的连续内存，无法表达“训练中不断动态插入/删除 Key、按块扩容的稀疏 HashTable”。
* **RecIS 中注册的全部有状态 C++ 类**（见 [csrc/bind.cc](../csrc/bind.cc#L57-L499)）：
  1. **动态 Embedding 存储簇**（`L57-L160`）：`HashtableImpl`（工厂函数 `torch.ops.recis.make_hashtable`）、`SlotGroup`、`Slot`、`ChildrenInfo`、`Generator`。
  2. **稀疏优化器簇**（`L163-L392`，共 7 种）：`SparseAdagrad`、`SparseAdagradSum`、`SparseRowWiseAdagrad`、`SparseRowWiseAdagradSum`、`SparseAdamW`、`SparseAdam`、`SparseAdamWTF`。
  3. **持久化读写簇**（`L396-L423`）：`Saver`、`Loader`、`CheckpointReader`、`WriteBlock`、`LoadSummary`。
  4. **采样与监控簇**（`L425-L499`）：`LocalDataResource`、`MonitorClient`、`MonitorFactory`。

### 通道 B：无状态自定义算子（`m.def` → `torch.ops.recis.*`）

* **定位**：对应 `torch.nn.functional` 中的纯函数，输入 Tensor → 高性能 C++/CUDA 计算 → 输出 Tensor，**执行完不保存任何内部记忆**。
* **RecIS 中注册的 5 大算子族**（见 [csrc/bind.cc](../csrc/bind.cc#L432-L502)）：
  1. **Ragged 变长张量族**：`ragged_to_dense`、`dense_to_ragged`、`ragged_to_sparse`、`ragged_tile`、`ragged_tile_back`、`gather_ragged_by_padded_index`、`compute_real_length`。
  2. **特征工程融合族**：`fused_hash`、`fused_multi_hash`、`fused_uint64_mod`、`fused_bucketized`、`fused_ragged_cutoff_2D/3D`、`feature_cross_ragged`、`fused_string_mask`、`fused_number_mask`、`fused_int64_to_string_int8`。
  3. **Embedding 分块与分布式路由族**：`ids_encode`、`merge_offsets`、`ids_partition`、`block_insert`、`block_insert_with_mask`、`block_gather`、`block_filter`、`block_apply_adamw`、`segment_reduce_forward/backward`、`gen_segment_indices_by_offset`、`generate_ids`、`free_ids`、`mask_key_index`、`scatter_ids_with_mask`。
  4. **稠密/指标算子族**：`adam_tf_apply`、`fused_adamw_tf_apply`、`gauc_calc`、`segment_mean/sum`。
  5. **采样与解析辅助族**：`tile_with_sample_counts`、`combine_vector_with_sample_counts`、`parse_sample_id`。

### 两种通道的核心差异速查

| 维度 | 无状态自定义算子 (`torch.ops.recis.*`) | 有状态 C++ 对象 (`torch.classes.recis.*`) |
| :--- | :--- | :--- |
| **职责分工** | 高并发纯数据变换与 CUDA 计算加速 | 复杂系统状态机（动态表、内存块、优化器状态、IO 句柄） |
| **Autograd 接入** | 在 Python 侧包一层 `torch.autograd.Function` | PyTorch 无法感知内部参数，需通过哑 Tensor 桥接梯度（阶段三详解） |
| **跨对象协作** | 通过 Tensor 传参 | `SparseOptimizer` 和 `Saver` 直接持有 `HashtableImpl` C++ 指针，零 Python 循环开销 |

---

## 5. 准备阶段自检题

1. 如果你在 Python 代码里看到 `torch.ops.recis.ids_partition(...)`，如何最快定位到它的 C++ 实现？
   *(提示：搜 [csrc/bind.cc](../csrc/bind.cc#L461) → 跳转到 `csrc/ops/ids_partition.cc` 与 `ids_partition_kernel.cu`。)*
2. 为什么 RecIS 不把动态稀疏表做成普通的 `nn.Parameter`，而要做成继承自 `torch::CustomClassHolder` 的 C++ `Hashtable` 对象？
3. 在 [setup.py](../setup.py#L92-L204) 中，为什么 `gpu_shard_kernels` 被拆成独立的 `.so`，而不是合进 `recis.so`？
