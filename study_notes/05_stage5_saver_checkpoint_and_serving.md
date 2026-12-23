# 阶段五（Day 16–17）：分布式持久化（`SafeTensors`）、Resharding、离线服务与特色扩展模块

> **对应方案**：方案 A+（持久化协议、Resharding 算法、Filesystem 隔离与扩展模块架构精读）
> **建议耗时**：2 天（约 3–4 小时）
> **核心目标**：搞清超大规模动态稀疏表如何在多机多卡下高并发落盘为标准 `SafeTensors`、如何做到 **$M$ 卡存 → $N$ 卡无损 Resharding 加载**、`ModelBank` 怎么支撑迁移学习与热重载，以及看清 `server.py`、`gpu_shard_sampler`、`fg` 的真实定位。

---

## 1. 分布式 Checkpoint 磁盘布局与 `SafeTensors` 协议

核心源码：[checkpoint_manager.py](../recis/framework/checkpoint_manager.py)、[csrc/serialize/saver.cc](../csrc/serialize/saver.cc)、[csrc/serialize/save_bundle.cc](../csrc/serialize/save_bundle.cc)、[csrc/serialize/table_writer.cc](../csrc/serialize/table_writer.cc)。

### 1.1 四层磁盘文件布局（`<output_dir>/<ckpt_id>/`）

```text
<output_dir>/
 ├── checkpoint                                          # [Rank 0] 已提交版本号列表 (按 max_keep 淘汰旧目录)
 └── ckpt_<step>/
      ├── model-000000-of-000016.safetensors  (× M×P个)  # [全卡并发] 稀疏 ID + Embedding/优化器/过滤槽 + 稀疏优化器标量
      ├── index                                          # [Rank 0 汇总] block_key → safetensors 文件编号映射
      ├── tensorkey.json                                 # [Rank 0 汇总] 外部 SafeTensors 键 ↔ 内部 SliceInfo 键映射
      ├── torch_rank_weights_embs_table_multi_shard.json # [Rank 0 汇总] 面向推理引擎的稀疏/稠密参数元目录
      ├── model.pt                                       # [Rank 0] 稠密 nn.Module state_dict (过滤步数转为稳定子表名)
      ├── extra.pt                                       # [Rank 0] 稠密优化器、global_step、train_epoch、window_io offset
      └── io_state_{rank}.pt + io_state_count            # [全卡各自写] 数据集读取断点（⚠️严格要求卡数一致，不支持 reshard）
```

### 1.2 标准 `SafeTensors` 二进制格式与键名解耦设计

1. **标准二进制帧**（[table_writer.cc](../csrc/serialize/table_writer.cc#L62-L91)）：
   `[uint64_t meta_size (8B LE)] [JSON Header (右侧空格补齐 8 字节对齐)] [连续原始张量字节流]`。
2. **存盘自动“反合并（De-multiplexing）”**（[write_block.cc](../csrc/serialize/write_block.cc#L33-L74)）：
   * 落盘前，`WriteBlock::MakeHTWriteBlock` 从合并 `Hashtable` 拉出快照后，按高 12 位 `child_index` 把各逻辑子表的 `(raw_id, row_index)` **拆分回独立逻辑表**，再分别生成 `<child>@id`、`<child>@embedding`、`<child>@exp_avg` 等写块；
   * **架构收益**：磁盘上的 Checkpoint **完全独立于训练时的表合并方案**！下次训练改变特征维度组合或增删子表导致 SHA-256 物理表名变化，依然能 100% 精确加载旧权重。
3. **外部友好名 ↔ 内部带分片键双向映射**（[save_bundle.cc](../csrc/serialize/save_bundle.cc#L79-L107)）：
   * 写进 `.safetensors` 文件头的键名是推理友好的 `<child>.<slot>/part_<rank>_<M>`（如 `item_id.embedding/part_0_4`）；
   * `tensorkey.json` 记录它与内部键 `<child>@<slot>^00000@16384@65536` 的对应关系，加载时由 `TableReader::LoadMeta` 自动还原。
4. **分块流式防 OOM**：
   * 写盘时，[HTSlotWriteBlock::WriteData](../csrc/serialize/write_block.cc#L167-L179) 按 `RECIS_BLOCK_WRITE_SIZE`（默认 $2^{20} \approx 100$ 万行）分块从 GPU 拉到 CPU 并经 8 MiB `FileOutputBuffer` 顺序刷盘，不会把整张超大稀疏表一次性拷爆主机内存。
   * 读盘时，[HTSlotsEmptyInitializerContext](../csrc/serialize/load_internal.cc#L22-L73) RAII 守卫会临时将初始化器置空，避免扩容时对即将覆盖的块做无用随机初始化，退出作用域时仅对最后一块的尾部空闲行补做初始化！

---

## 2. $M \to N$ 分布式无缝 Resharding 机制

在工业界经常出现“昨天用 32 卡训练落盘，今天扩到 64 卡或缩到 16 卡续训”。RecIS 借助 **65536 虚拟分片环（`SliceInfo`）** 实现了无需离线转换工具的在线 $M \to N$ 重分片：

```text
假设 M=4 存盘 → N=3 加载 (总虚拟桶数 slice_size = 65536):
  存盘切片 (M=4): [0, 16384), [16384, 32768), [32768, 49152), [49152, 65536)
  加载切片 (N=3): Rank 0 负责 [0, 21846)

Rank 0 的两级精确加载流程 [load_internal.cc:143-159, ht_read_collection.cc:67-210]:
  ├─ [阶段 1: 元数据粗筛 (区间求交)]
  │    检查 IsEqualRange(slice_size 必须同为 65536) && IsIntersect(区间重叠)
  │    → Rank 0 仅打开存盘的分片 0 和分片 1；完全跳过分片 2 和分片 3（零多余磁盘 IO）！
  └─ [阶段 2: 分块读入 + 逐 Key 细筛 (8 MiB/chunk)]
       对读出的每个 raw_id (注意在重新 bit-pack 编码之前！) 执行无符号取模 [read_block.cc:77-90]:
         accept = ((uint64_t)raw_id % 65536) in [0, 21846)
       → 仅将 accept=True 的 ID 重编码写入当前表的 IdMap，
         随后各 Slot 槽位按同一块掩码 (block_insert_with_mask) 精准写入有效行！
```

> **并发细节**：加载线程使用 `at::PTThreadPool(parallel=16)`；但对于 **CUDA HashTable**，[ht_read_collection.cc](../csrc/serialize/ht_read_collection.cc#L168-L192) 刻意设为 `sync_on_loader_thread = true`（在加载主线程同步跑分块），防止线程池子线程操作 CUDA/PPU 上下文触发异常；CPU HashTable 则全并发跑。

---

## 3. `ModelBank`：热启、迁移学习与训练中动态重载

核心源码：[recis/framework/model_bank.py](../recis/framework/model_bank.py#L31-L820)。

`ModelBank` 让算法同学只用一份 JSON/Dict 配置即可完成多源模型拼接、跨结构改名迁移、甚至训练中热重载：
1. **核心配置能力（`ModelBankEntry`）**：
   * `load` / `exclude`：通配符筛选稠密与稀疏变量；
   * `oname`：参数重命名规则——稠密走正则捕获组替换（如 `{"encoder.*": "old_encoder.*"}`），稀疏自动展开 `{"table_a": "table_b"}` → `{"table_a@*": "table_b@*"}` 并下推给 C++ `Loader`；
   * `hashtable_clear`：默认 `True`（先逻辑清空再加载）；设为 `False` 可实现向现有表**增量合并**；
   * `is_dynamic`：开启后由 `CheckpointLoadHook` 在训练中途按步或按窗口周期性触发 `saver.update_load()` 热重载外部特征表！
2. **优先级裁决算法（逆序覆盖）**：
   * [ModelBankParser._complete_model_bank](../recis/framework/model_bank.py#L807-L820) 会自动把当前任务的 `output_dir` 最新 Checkpoint **追加到列表末尾**；
   * 然后从后往前逆序遍历（[_travel_model_bank_reversely](../recis/framework/model_bank.py#L671-L737)）：**后面的配置优先级最高**（断点续训自动压过外部热启源），每个变量一旦被高优源认领即从待加载集合移除，保证绝不重复加载；
   * 同时自动联动 `NamedOptimizer` 只加载被实际载入的稠密参数对应的优化器状态。

---

## 4. 并发落盘与文件系统 ABI 隔离架构（`csrc/platform/`）

1. **无 MPI/NCCL 的 C++ 多卡原子落盘协调**（[save_bundle.cc](../csrc/serialize/save_bundle.cc#L117-L389)）：
   * 每张卡开 `parallel` 个线程写 `.data.tmp` / `.json.tmp` → `TransactionRenameFile` 原子重命名提交 → Rank 0 通过轮询各卡已落盘的 `ckpt-{rank}.index` / `{rank}tensorkey.json` 文件汇总全局 `index` 与 `tensorkey.json`。
2. **文件系统抽象与阿里 `fslib` C-API 隔离设计**（[csrc/platform/env.h](../csrc/platform/env.h)、[csrc/c_api/fslib/c_api.cc](../csrc/c_api/fslib/c_api.cc)）：
   * 采用类似 TensorFlow 的 `Env` + `FileSystem` + `REGISTER_FILE_SYSTEM(scheme, ...)` URI 路由注册机制：开源版使用 `PosixFileSystem`（`pread` 无锁并发读、`mmap`、`sendfile`）；内部版在 `INTERNAL_VERSION=1` 时编译 `dfs://`（盘古 `fslib`，带 4 MiB 预读缓存）。
   * **极具启发性的工程隔离技巧**：不把阿里内部 `libfslib` 直接链进 `recis.so`，而是封装一层纯 `extern "C"` 的独立 `libfslib_c_api.so`，同时一举解决了 **C++11 ABI 冲突**（老内部库 `ABI=0` vs PyTorch `ABI=1`）和内部日志库 `alog` 的符号污染！

---

## 5. `Offline Server` 与两大特色扩展模块速览

### 5.1 `recis/framework/server.py` 的真实定位（别被名字误导！）
* [server.py](../recis/framework/server.py#L1-L367) **并不是生产级高并发在线推理引擎**，而是一个**分布式离线调试与线上/线下一致性 Diff 服务**！
* 工作流：Rank 0 起一个 Python 标准库 `HTTPServer`（队列容量 `maxsize=1`，严格单并发）→ 收到 JSON 请求后经 `dist.broadcast` 同步广播到所有持有分片表的卡 → 每张卡把请求写成 1 行临时 ORC 文件（`write_single_sample_orc`）再喂给原封不动的离线 `Dataset` + `FeatureEngine` + `model.eval()` → 通过 `FeatureExtractor` 注册的 PyTorch forward hooks 抓出任意中间层张量/Embedding 并 JSON 返回，专门用来查线上线下特征与打分对齐。
* 顺带看 [exporter.py](../recis/framework/exporter.py#L142-L308)：稀疏表导出已完整开源（支持是否剥离优化器槽位），但稠密图导出 `export_dense()` 依赖的 `fx_tool` 在开源版中已被剥离（直接抛 `RuntimeError`）。

### 5.2 特色扩展 1：GPU 分片负样本采样器（`recis/data/gpu_shard_sampler/` + `csrc/gpu_shard_sampler/`）
* 为替代传统 CPU RPC 负采样服务（[sampler.py](../recis/data/gpu_shard_sampler/sampler.py)）而设计的全 GPU 驻留负采样器：
  * 每张卡按 `unit_id` 排序持有 $1/W$ 候选物品表，把所有稠密/变长/权重特征压成统一的扁平字节布局（[shard.py](../recis/data/gpu_shard_sampler/shard.py#L12-L141)）；
  * 后台线程无锁 `prepare_reload` + 主线程原子 `commit_reload`（通过 `all_gather` 共享轻量级全卡 `sorted_ids` 路由索引）；
  * 采样时走 **4 轮 `all_to_all_single` + 6 个释放 GIL 的融合 CUDA 核函数**（`fused_route_ids` 并行二分路由 → 交换查询 ID → `unified_batched_gather` 本地单核聚合 → `fused_serialize` 打平字节包 → 交换载荷 → 两段式 `fused_deserialize` 零拷贝 `.view(dtype)` 还原 Tensor/`RaggedTensor`）。

### 5.3 特色扩展 2：阿里 FG / MC 声明式配置桥（`recis/fg/`）
* [feature_generator.py](../recis/fg/feature_generator.py)、[fg_parser.py](../recis/fg/fg_parser.py)、[mc_parser.py](../recis/fg/mc_parser.py)、[shape_manager.py](../recis/fg/shape_manager.py) 构成工业配置编译器：
  * 一份 `fg.json` + `mc.json` 自动编译出三套配置：**`Dataset` 的 IO 列配置**、**`FeatureEngine` 的算子链**、**`EmbeddingEngine` 的 `EmbeddingOption` 与 `BlockBuilder` 静态拼接维度**，并直接由 `RecISModel.from_fg(fg)` 组装成完整稀疏塔，保证训练配置与阿里线上特征引擎（FG/RTP）语义对齐。

---

## 6. 阶段五自检题

1. 为什么 `Saver` 在存盘时要把合并后的物理 `HashTable` 按 `child_index` 拆回独立子表再写进 `.safetensors`，而不是直接原样把整张合并表 dump 下去？
2. $M$ 卡存盘 → $N$ 卡加载 Resharding 时，为什么 `MarkIdAcceptable` 的取模过滤必须在 `CoalesceHTIDReadBlock::EncodeIds` **之前**执行？如果颠倒顺序会发生什么错误？
3. 为什么 Checkpoint 中的稀疏参数支持任意 $M \to N$ 重分片，但 `io_state_{rank}.pt` 却严格禁止跨卡数恢复？
