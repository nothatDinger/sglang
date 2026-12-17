# HiSparse Index Offload & Staging (`indexstage` 分支)

本分支在 SGLang 的 HiSparse 分级稀疏注意力框架上实现了**稀疏索引键（Index Keys & Scales）主机卸载、请求级 Prefill 设备暂存与双缓冲 GPU / AVX-512 CPU 解码流水线**，消除长上下文高并发场景下稀疏索引全量常驻 HBM 的显存瓶颈，并通过**零停顿稀疏 DMA（Copy Engine）预取、跨步尾层预热与 Attention-TP 分片**隐藏 PCIe H2D 传输开销，面向 **DeepSeek-V4-Flash**（C4 压缩稀疏注意力 `c4_indexer`）以及 **GLM-5.3 / GLM-5.3-Flash**（DSA `index_k`）。

---

## 1. 方案背景与核心设计

在长上下文推理中，传统 HiSparse 将主注意力 KV（如 DeepSeek-V4-Flash 的 C4 压缩 KV 或 DSA 模型的 MLA KV）卸载至主机锁页内存（Pinned Host DRAM），在 GPU 上仅保留小容量热缓存（`device_buffer_size`）按需换入 Top-$k$ 行，但仍存在两个核心瓶颈：
1. **稀疏索引全量常驻 HBM 限制并发上限**：传统路径将每一层稀疏注意力的完整历史 Index Key 与 Scale（以 DeepSeek-V4-Flash 为例，每个 C4 压缩 token 在每层 CSA 占 FP8 `132B` 或 FP4 `68B`）按完整逻辑容量常驻在 GPU HBM 中。当 `host_to_device_ratio` 增大或层数较多（如 21 层 CSA）时，HBM 索引开销反超注意力热缓存，提前耗尽显存。
2. **朴素主机卸载引发 PCIe 带宽争用与同步停顿**：若直接在解码关键路径上按层同步搬运索引页，或在跨越页边界、请求加入/退出、穿插 Prefill 时依赖阻塞式 GPU 页收集回读与全局传输栅栏，H2D 传输延迟与流同步停顿会直接拖慢 TPOT 与 TTFT。

本分支围绕四部分设计解决上述问题：

### 1.1 主机常驻索引与按阶段有界显存预算（Host-Backed Index Storage & Stage-Scoped Budgeting）
- **持久化索引全量下沉至映射主机内存**：所有稀疏层的完整历史索引键与缩放因子均分配在 **Pinned & Accelerator-Mapped Host DRAM**（`alloc_mapped_host_buffer`）中，逻辑槽位的每层持久化 HBM 索引成本降为 $0$（`indexer_bytes_per_token = 0`）。
- **DeepSeek-V4-Flash 双槽位有界暂存预算**：对于压缩比 $m=4$ 的 C4 索引（每页 $P_{\mathrm{C4}} = P / 4 = 64$ 条压缩行，FP8 每页 `8,448B`，FP4 每页 `4,352B`），每个流水线阶段（PP stage）最多仅需预算 $\min(2, L_{\mathrm{CSA}})$ 个完整逻辑容量的 **Decode Staging Slots**（`NUM_INDEX_STAGING_SLOTS = 2`）及轻量页表元数据：
  $$B_{\mathrm{stage/page}} = \min(2, L_{\mathrm{CSA}}) \cdot \frac{P}{4} \cdot d_{\mathrm{idx}} + 13\ \text{B}$$
  从而将 $L_{\mathrm{CSA}}$ 层（如 21 层）的 HBM 索引占用压缩至固定 2 个复用槽位，同时由 `host_to_device_ratio` 独立收缩 GPU 侧的 C4 注意力 KV 池容量。
- **GLM-5.3 / GLM-5.3-Flash 零常驻 HBM 索引预算**：通过 `GLMIndexKeyCache`（支持 `index_kpool` $\in \{1, 4\}$）将持久化 DSA 索引全部保存在映射主机内存中，自动 GPU KV 容量规划完全剔除索引历史占用，仅在请求处于 Prefill 阶段时按需分配临时设备页。

### 1.2 请求级 Prefill 设备暂存与双层滚动预取（Request-Owned Prefill Staging & Rolling Host Restore）
- **紧凑设备页打分与异步主机镜像**：在分块 Prefill（Chunked Prefill）期间，`PrefillIndexCache` / `PrefillIndexBatch`（及 `GLMPrefillIndexBatch`）为每个在途 Prefill 请求维护独立的紧凑（compact）GPU 索引页。跨 chunk 的 GPU MQA 打分全程以 HBM 带宽读取本地设备副本，同时独立备份流将新生成的压缩索引行与 scale 异步写回 canonical Pinned Host 槽位。
- **双层滚动窗口前缀恢复**：当新请求命中已有的 Host 缓存前缀时，通过高优先级 H2D 传输流按 **2 层滚动窗口**（`PREFILL_PREFETCH_WINDOW = 2`）异步将匹配的 Host 前缀页恢复至该请求的设备暂存页，避免跨层串行等待。
- **物理槽位转换与生命周期即时回收**：稀疏 Prefill 注意力在每个 chunk 内通过压缩器设备池执行一次逻辑到物理槽位转换（同时支持 BF16 与 Q8KV8 分片页读取），而 Top-$k$ 重映射、注意力计算与 PD 传输保持 canonical 地址不变；请求完成最后一个 Prefill chunk 后，其设备索引页在当步前向边界立即释放（`request_index_caches` / `request_retirer`）。

### 1.3 双缓冲 GPU Decode 流水线、零停顿稀疏 DMA 与跨步预热（Double-Buffered Decode Staging & Stall-Free Sparse DMA）
- **双槽位跨层流水重叠（`DecodeIndexCache`）**：在 GPU 上维护 2 个固定基址的解码暂存槽位 `slots[layer % 2]`（兼容 CUDA Graph 静态地址捕获）。当第 $\ell$ 层最后一个 MQA 打分内核读取完当前槽位后立即触发 `release`，高优先级传输流并发将第 $\ell + 2$ 层的可见索引页预装入该槽位，使 H2D 传输与当前层的 Top-$k$ 选择、HiSparse 注意力 KV swap-in 及后续层计算完全重叠。
- **三种可插拔 H2D 传输后端（`SGLANG_DSV4_C4_INDEX_H2D_BACKEND`）**：
  1. `triton`（默认，支持 CUDA / ROCm / XPU）：通过 Triton 内核按活跃页列表收集并拷贝压缩索引页；
  2. `hisparse`（支持 CUDA / ROCm）：复用 HiSparse 计划拷贝内核，以完整打包索引页（含 scale）为粒度搬运；
  3. `dma`（`DMADecodeIndexCache`，NVIDIA CUDA + Breakable Decode Graph）：自动合并 Pinned Host 中相邻的可见物理页为有序不相交区间 `[first_page, end_page)`，在 CUDA 12.8+ 上优先调用 `cudaMemcpyBatchAsync`（单区间或旧驱动回退至 `cudaMemcpyAsync`），利用硬件 Copy Engine 完成零 SM 争用的批量稀疏 DMA。
- **CPU 页表镜像与零阻塞重规划**：在 CPU 侧实时镜像请求页 ID 与逐行映射版本号（`ensure_index_page_mirror` / `row_mapping_revision`）。当单步解码跨越 C4 页边界、批次请求加入/退出或穿插 Prefill 时，直接在 CPU 侧增量计算可见区间与缺失区间，并在第 0 层开始前提前发起首批 DMA 预取，消除 GPU 页收集回退停顿；若处于异步掩码回读过渡期，GPU 直接从映射主机视图无缝聚合直至 CPU 区间就绪，且仅在存在活跃外部逐层 KV 恢复（`has_active_layer_transfer`）时才启用传输栅栏。
- **倒数第二层跨步预热与延迟汇合**：在最后一个使用槽位 0 的偶数 CSA 层（`tail_layer = (L - 1) & ~1`）释放槽位时，传输流直接将**下一 token 第 0 层**的索引页预装回 `slots[0]`（即使本地 CSA 层数为奇数也无需额外 D2D 搬移）。跨步及穿插 Prefill 时仅选择性失效受影响的物理页，并将最终传输流 `wait_stream` 推迟至整次模型前向结束（`finish_model_forward`）。

### 1.4 Attention-TP 分片与 CPU AVX-512 解码索引器（Attention-TP Sharding & CPU AVX-512 Decode Indexer）
- **Decode 请求级 DMA / 打分 / 投影 TP 分片**：在 `dma` 后端下开启 `SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD=1` 时，按请求行将活跃批次均匀切分给各 Attention-TP rank（`RowShard`）。每个 rank 仅预装并打分自身负责的 $1 / \mathrm{TP}$ 请求子集的索引页（配合 `SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD_Q=1` 可进一步仅对本 rank 负责的请求行计算索引 Query 与权重投影），All-Gather 逻辑 Top-$k$ 位置后各自执行本地 KV swap-in；同时每卡压缩器仍将全批次新生成的索引行写回本地 Host，保证请求跨步可在任意 rank 间迁移而无需额外同步。配合 `SGLANG_DSV4_C4_DECODE_PREPARE_OVERLAP=1` 还可在单个 Breakable Graph 段内将注意力 Q/KV 准备与索引投影多流重叠。
- **Prefill Query 行级 TP 分片**：默认启用 `SGLANG_DSV4_HISPARSE_PREFILL_TP_SHARD=1`，在 Eager FP8 Prefill（有效 chunk 行数 $\ge 512$ 且 `attn_cp_size == 1`）中将 Query 行均分至各 Attention-TP rank 并行打分并交换逻辑 Top-$k$ 位置。
- **CPU AVX-512 解码索引器（`CPUDecodeIndexer`）与 GLM-5.3 适配**：C++/OpenMP 扩展（`cpu_indexer.cpp`）利用 AVX-512F 直接在 Pinned Host 页表上计算加权 ReLU FP8 点积与逻辑 Top-$k$，自动根据进程 CPU 亲和性与嵌套 cgroup v2 配额划分每 rank 线程预算，并支持 Attention-TP 行分片、主机写回重叠与 Breakable CUDA Graph。对于 `index_kpool=4` 的 **GLM-5.3-Flash**，CPU 选出最多 512 个已完成的 4-token 压缩组后，由 GPU 展开组 ID 并自动拼接末尾最多 3 个未完成组的可见 tail token。

---

## 2. 本分支架构与代码实现

### 2.1 执行数据流

```text
[Prefill / 分块准入（DeepSeek-V4-Flash & GLM-5.3）]
  request_index_caches() -> PrefillIndexBatch / GLMPrefillIndexBatch
    ├─ prime_layers()：若存在已缓存 Host 前缀，按 2 层滚动窗口在高优先级 H2D 流异步恢复前缀页
    ├─ 逐层 GPU Prefill Indexing：
    │    ├─ Compressor 将新压缩索引键与 scale 追加写入请求专属的紧凑（compact）GPU 暂存页
    │    ├─ GPU MQA 打分内核直接读取设备暂存页（可选开启 Prefill Query 行级 TP 分片）
    │    ├─ 独立 backup 流将新压缩行异步镜像写回 canonical Pinned Host 槽位
    │    └─ 稀疏注意力从压缩器物理设备槽位 gather KV（BF16 / Q8KV8）
    └─ 最终 chunk 结束：释放该请求持有的全部 GPU 索引暂存页，完整历史仅保留在 Pinned Host

[每步 Decode — 路径 A：DeepSeek-V4-Flash 双缓冲 GPU Staging & Sparse DMA]
  1. ModelRunner.forward_decode()
       ├─ decode_index_cache.prepare_batch()：利用 CPU 页表镜像与行版本号增量规划可见/缺失页区间，
       │    选择性保留槽位 0 中未受影响的 warm 页，并在满足条件时提前在传输流启动第 0、1 层 DMA 预取
       └─ decode_index_cache.begin_model_forward()（延迟末尾传输流汇合）
  2. 早期页表就绪钩子（若未提前启动）
       └─ decode_index_cache.start_step()：并发预装前 2 个本地 CSA 层的可见索引页至 slots[0], slots[1]
  3. 逐层 Forward（本地 CSA 层 l = 0 .. L-1，支持 Breakable CUDA Graph / Eager）
       ├─ acquire(l)：等待外部就绪事件 ready[l % 2]（DMA 模式下可选与 Q/KV 准备段内多流重叠）
       ├─ Compressor 追加当前步新压缩行至 slots[l % 2]，并调用 back_up(l) 同步写回 Pinned Host
       ├─ GPU MQA 打分（可选按 Attention-TP 请求分片）-> release(l)：
       │    ├─ 若 l + 2 < L：传输流立即用 Copy Engine (cudaMemcpyBatchAsync) 预装第 l + 2 层至 slots[l % 2]
       │    └─ 若 l == tail_layer（倒数第二个偶数层）：直接将下一 token 的第 0 层索引预装回 slots[0]
       └─ Top-K 选择（TP 分片时 All-Gather 逻辑位置）-> HiSparse C4 注意力 KV 按需 swap-in -> Attention
  4. ModelRunner 前向结束
       └─ decode_index_cache.finish_model_forward()：完成传输流最终汇合

[每步 Decode — 路径 B：GLM-5.3 / GLM-5.3-Flash Host Index + AVX-512 CPU Top-K]
  1. 首层稀疏注意力：CPUDecodeIndexer.prepare() 记录本步页表、压缩序列长度与在途 Host 写回槽位
  2. 逐层 stage_decode() -> CPUDecodeIndexer.stage_query()（Breakable Graph 回调）：
       ├─ 将索引 Query 与权重异步拷贝至 Pinned Host（Attention-TP 下按 RowShard 切分负责行）
       └─ AVX-512F + OpenMP 并行扫描 Pinned Host FP8 索引页计算加权 ReLU 分数并选出逻辑 Top-k
  3. finish_decode() -> write_topk()：
       ├─ 拷回（并跨 TP All-Gather）选中的逻辑索引；共享选择的后续层直接复用锚点层结果
       └─ GLM-5.3-Flash (kpool=4) 在 GPU 上将 512 个组索引展开为 token 索引并追加末尾未完成组 tail token，
          随后触发 HiSparse 主 KV swap-in 与稀疏注意力计算
```

### 2.2 核心代码模块索引

| 模块 | 路径 | 职责说明 |
| --- | --- | --- |
| 模型判定、默认图策略与环境变量 | `python/sglang/srt/configs/model_config.py`<br>`python/sglang/srt/arg_groups/deepseek_v4_hook.py`<br>`python/sglang/srt/arg_groups/model_overrides/deepseek_v2.py`<br>`python/sglang/srt/environ.py` | 定义 `supports_dsv4_indexer_offload`、`get_dsv4_index_h2d_backend`、`use_glm_index_offload` 及相关 `SGLANG_*` 环境变量；自动为索引卸载选择 Eager Prefill 与（DMA / CPU Indexer 下的）Breakable Decode CUDA Graph |
| 显存预算、映射主机池与页表镜像 | `python/sglang/srt/model_executor/pool_configurator.py`<br>`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`<br>`python/sglang/srt/mem_cache/hisparse_memory_pool.py`<br>`python/sglang/srt/mem_cache/pool_host/common.py`<br>`python/sglang/srt/mem_cache/kv/requests.py` | 剔除持久化索引 HBM 预算并计入 2 槽位 staging 开销；通过 `alloc_mapped_host_buffer` 分配加速器可寻址锁页主机池；在 `RequestTable` 中维护 CPU 索引页镜像与逐行映射修订号 |
| Prefill 请求级设备索引暂存 | `python/sglang/srt/layers/attention/dsv4/prefill_index_cache.py`<br>`python/sglang/srt/layers/attention/dsv4/sparse_prefill_utils.py`<br>`python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py` | 实现 `PrefillIndexCache`、`PrefillIndexBatch`、2 层滚动 Host 前缀预取、异步 Host 备份、末次 chunk 即时释放，以及稀疏 Prefill 从物理 C4 设备槽位 gather KV |
| Decode 双缓冲暂存与稀疏 DMA 内核 | `python/sglang/srt/layers/attention/dsv4/decode_index_cache.py`<br>`python/sglang/srt/layers/attention/dsv4/decode_index_dma.py`<br>`python/sglang/kernels/ops/kvcache/dsv4_index_k_cache.py`<br>`python/sglang/kernels/jit/csrc/kvcacheio/index_page_dma.cuh`<br>`python/sglang/kernels/jit/csrc/kvcacheio/cuda_memcpy_batch.cuh`<br>`python/sglang/kernels/jit/csrc/kvcacheio/hisparse.cuh` | 实现双槽位 `DecodeIndexCache` 与 `DMADecodeIndexCache`、高优先级传输流、尾层跨步直接入槽预热、选择性 warm 页保留，以及 Triton / HiSparse / `cudaMemcpyBatchAsync` 三种索引 H2D 传输实现 |
| DSv4 后端、TP 分片与段内多流重叠 | `python/sglang/srt/layers/attention/dsv4/indexer.py`<br>`python/sglang/srt/layers/attention/dsv4/row_shard.py`<br>`python/sglang/srt/layers/attention/deepseek_v4_backend.py`<br>`python/sglang/srt/models/deepseek_v4.py`<br>`python/sglang/srt/model_executor/model_runner.py`<br>`python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py` | 串联 Decode/Prefill 索引生命周期、Prefill Query 行 TP 分片、Decode 请求级 DMA/打分/Q 投影 TP 分片、单段内注意力准备与索引投影多流重叠，以及 Breakable CUDA Graph 结构化输出支持 |
| CPU AVX-512 索引器与 GLM-5.3 卸载 | `python/sglang/srt/layers/attention/dsv4/cpu_indexer.py`<br>`python/sglang/srt/layers/attention/dsv4/cpu_indexer.cpp`<br>`python/sglang/srt/layers/attention/dsa/glm_index_offload.py`<br>`python/sglang/srt/layers/attention/dsa/dsa_indexer.py`<br>`python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py` | 实现 AVX-512F + OpenMP C++ 主机打分与逻辑 Top-$k$（含 cgroup v2 线程预算与 TP 行分片），以及 GLM-5.3 / GLM-5.3-Flash（`kpool=1/4`）的 `GLMIndexKeyCache` 全流程卸载 |
| 性能剖析工具与文档 | `python/sglang/benchmark/c4_indexer_profile.py`<br>`docs/docs/advanced_features/hisparse_guide.mdx` | 按匹配的 `forward_id` 聚合多卡 TP 解码 Trace 中的索引阶段耗时与 H2D/D2H 拷贝分布；更新 HiSparse 官方高级特性文档 |

---

## 3. 配置与启动方式

### 3.1 参数与环境变量说明

启用 HiSparse 索引卸载时需传入 `--enable-hisparse --disable-radix-cache`，并通过 `--hisparse-config` 配置主 KV 的热缓存与主从容量比：

```json
{
  "top_k": 2048,
  "device_buffer_size": 4096,
  "host_to_device_ratio": 4,
  "swap_in_block_size": 960
}
```

本分支新增的核心环境变量说明：

| 环境变量 | 默认值 | 适用范围与作用 |
| --- | --- | --- |
| `SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD` | `0`（默认开启卸载） | 设为 `1` 可回退至全量 C4 索引常驻 GPU HBM 的基线路径，用于在相同显存预算下做容量与吞吐 A/B 对比 |
| `SGLANG_DSV4_C4_INDEX_H2D_BACKEND` | `triton` | DeepSeek-V4-Flash 解码索引预装后端：可选 `triton`（CUDA/ROCm/XPU）、`hisparse`（CUDA/ROCm）或 `dma`（推荐 NVIDIA CUDA 使用，调用 Copy Engine 批量异步 DMA 并自动启用 Breakable Decode Graph） |
| `SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD` | `0` | 在 NVIDIA CUDA + `dma` + `attn_tp_size > 1`（`attn_cp_size == 1`）下设为 `1`，按请求行切分各 TP rank 的 DMA 索引预装与 MQA 打分 |
| `SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD_Q` | `0` | 在开启 `SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD=1` 时设为 `1`，进一步仅对本 rank 负责的请求行执行 BF16 / 原生 FP8 索引 Query 与权重线性投影 |
| `SGLANG_DSV4_C4_DECODE_PREPARE_OVERLAP` | 未设置 | 在 `--cuda-graph-backend-decode breakable` 下设为 `1`，使单个图分段内的注意力 Q/KV 准备与索引投影多流重叠（设为 `0` 强制串行准备以便对比） |
| `SGLANG_DSV4_HISPARSE_PREFILL_TP_SHARD` | `1`（默认开启） | Eager FP8 Prefill（chunk 行数 $\ge 512$，`attn_tp_size > 1`，`attn_cp_size == 1`）时跨 Attention-TP 切分 Query 行打分；设为 `0` 可回退复制打分 |
| `SGLANG_GLM_INDEX_OFFLOAD` | 自动（GLM-5.3 默认开启） | 控制 GLM-5.3 / GLM-5.3-Flash 的 DSA 索引卸载；重命名的本地 GLM-5.3 权重可显式设为 `1`，设为 `0` 回退至 HBM 常驻索引基线 |
| `SGLANG_DSV4_CPU_INDEXER_THREADS` | `0`（自动均分） | CPU 解码索引器每个 rank 的最大 OpenMP 线程数；`0` 表示按进程 CPU 亲和性与 cgroup v2 配额在本地 worker 间自动均分 |

> 注意事项：
> - 启用索引卸载后，Prefill 会自动切换为 Eager 模式（请求级动态设备页生命周期），`dma` 传输后端与 GLM-5.3 CPU Indexer 会在开启 CUDA Graph 时自动将 Decode 切换为 `breakable` 图后端。
> - 启动日志会打印 `c4_index_hbm_bytes_per_logical_slot=0` 与 `c4_index_staging_bytes_per_page=...`，可用于确认索引卸载和双槽位预算已生效。
> - 对于 **GLM-5.3-Flash**（`index_kpool=4`），`--hisparse-config` 中的 `device_buffer_size` 须至少设为 `2051`（默认 `4096` 已满足）。

### 3.2 参考启动命令

**1）DeepSeek-V4-Flash（推荐高性能配置：双缓冲卸载 + Sparse DMA + Decode/Prefill TP 分片 + 段内准备重叠）：**

```bash
SGLANG_DSV4_FP4_EXPERTS=0 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024 \
SGLANG_DSV4_C4_INDEX_H2D_BACKEND=dma \
SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD=1 \
SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD_Q=1 \
SGLANG_DSV4_C4_DECODE_PREPARE_OVERLAP=1 \
python3 -m sglang.launch_server \
  --model-path <DEEPSEEK_V4_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp 8 \
  --disable-radix-cache \
  --enable-hisparse \
  --hisparse-config '{"device_buffer_size": 4096, "host_to_device_ratio": 4}' \
  --max-running-requests 64 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 --port 30000
```

**2）DeepSeek-V4-Flash（HBM 全量常驻索引基线，用于相同预算下的容量与吞吐对比）：**

```bash
SGLANG_DSV4_FP4_EXPERTS=0 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024 \
SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1 \
python3 -m sglang.launch_server \
  --model-path <DEEPSEEK_V4_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp 8 \
  --disable-radix-cache \
  --enable-hisparse \
  --hisparse-config '{"device_buffer_size": 4096, "host_to_device_ratio": 4}' \
  --max-running-requests 64 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 --port 30000
```

**3）GLM-5.3 / GLM-5.3-Flash（单机 HiSparse 索引卸载 + AVX-512 CPU Decode Top-$k$）：**

```bash
SGLANG_GLM_INDEX_OFFLOAD=1 \
python3 -m sglang.launch_server \
  --model-path <GLM_5_3_OR_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp 8 \
  --disable-radix-cache \
  --enable-hisparse \
  --hisparse-config '{"top_k": 2048, "device_buffer_size": 4096, "host_to_device_ratio": 4}' \
  --max-running-requests 64 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 --port 30000
```

---

## 4. 测试与性能剖析指南

### 4.1 CPU 单元测试（无需 GPU）

在无 GPU 环境中，可直接运行双缓冲/DMA 页规划状态机、CPU 页表镜像与修订号追踪、Prefill 暂存生命周期、显存池容量规划、AVX-512/OpenMP CPU 打分器以及 Profiler 聚合单测（依赖真卡的子用例会自动跳过）：

```bash
PYTHONPATH=python python3 -m pytest -q \
  test/registered/unit/layers/test_dsv4_cpu_indexer.py \
  test/registered/unit/layers/test_dsv4_prefill_index_cache.py \
  test/registered/unit/layers/test_dsv4_decode_tp_shard.py \
  test/registered/unit/layers/test_dsv4_sparse_prefill_gather.py \
  test/registered/unit/layers/test_glm_hisparse_index_offload.py \
  test/registered/unit/mem_cache/test_request_table.py \
  test/registered/unit/mem_cache/test_dsv4_compressed_pools.py \
  test/registered/unit/model_executor/test_pool_configurator.py \
  test/registered/unit/model_executor/runner_backend/test_breakable_cuda_graph_backend.py \
  test/registered/unit/observability/test_c4_indexer_profile.py
```

测试覆盖点：
- `test_dsv4_cpu_indexer.py` & `test_request_table.py`：双缓冲槽位轮转、倒数第二层跨步直接入槽预热（含奇偶层数 stage）、CPU 页表镜像下的页边界跨越与穿插 Prefill 选择性失效、外部逐层恢复栅栏、最终传输流延迟汇合及 AVX-512/标量数值一致性。
- `test_dsv4_prefill_index_cache.py` & `test_dsv4_sparse_prefill_gather.py`：多 chunk Prefill 设备页复用、2 层滚动窗口 Host 前缀异步恢复、末次 chunk 释放时机，以及 BF16/Q8KV8 物理槽位碎片化 gather 正确性。
- `test_dsv4_compressed_pools.py` & `test_pool_configurator.py`：完整逻辑容量 C4 索引分配、2 槽位 staging 显存扣减及 `SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD` 开关一致性。

### 4.2 NVIDIA GPU 内核、DMA 与多卡 TP 分片测试

在配备 NVIDIA GPU（分布式用例需至少 2 张 GPU）的环境中，运行完整硬件 Copy Engine DMA（`cudaMemcpyBatchAsync` / `cudaMemcpyAsync`）、HiSparse 计划页拷贝内核、Breakable CUDA Graph 捕获重放与多卡 Attention-TP 分片测试：

```bash
PYTHONPATH=python python3 -m pytest -q \
  test/registered/kernels/ops/kvcache/test_hisparse.py \
  test/registered/unit/layers/test_dsv4_cpu_indexer.py \
  test/registered/unit/layers/test_dsv4_cpu_indexer_distributed.py \
  test/registered/unit/layers/test_dsv4_decode_tp_shard.py \
  test/registered/unit/layers/test_dsv4_nonpaged_indexer.py \
  test/registered/unit/layers/test_glm_hisparse_index_offload.py \
  test/registered/unit/model_executor/runner_backend/test_breakable_cuda_graph_backend.py
```

验证内容包括：
- `triton` / `hisparse` / `dma` 三种传输后端在非连续物理页、请求加入/退出与 Breakable CUDA Graph 多次 replay 下的逐页精确一致；
- 多卡 Attention-TP 下 Decode 请求分片（含 Q/权重分片投影与段内多流准备重叠）与 Prefill Query 行分片同全量复制打分的 Top-$k$ 结果对齐；
- GLM-5.3 与 GLM-5.3-Flash（`kpool=4` 组展开 + 尾组拼接）端到端前向与 Breakable Graph 重放正确性。

### 4.3 端到端验证与 C4 Indexer Trace 剖析

1. **正确性验证（Greedy 对齐）**：
   - 使用固定随机种子和 `temperature=0` 的长上下文请求（16K–64K+），对比 `SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1`（GPU 常驻基线）与默认卸载路径（`triton` / `hisparse` / `dma` 及开启 `SGLANG_DSV4_HISPARSE_DECODE_TP_SHARD=1`）下的生成序列一致性，并检查启动日志 `DSV4 pool sizes` 中可容纳的 `full` / `c4` 槽位提升比例。
2. **吞吐与并发压测**：
   - 使用 `sglang.bench_serving`（例如 `python3 -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port 30000 --dataset-name random --random-input-len 32768 --random-output-len 1024 --max-concurrency <C> --num-prompts <N>`）在不同并发度 $C$ 下对比 TTFT、TPOT 与总输出吞吐（可配合 `SGLANG_LOG_FORWARD_ITERS=1` 观察实时 `#full token` 与 `#gpu token` 占用）。
3. **多卡 TP 解码索引细粒度 Trace 剖析**：
   - 在稳定解码期间开启带 `detailed_annotations` 的 Profiler 采样，并使用本分支提供的 `c4_indexer_profile` 按匹配的 `forward_id` 汇总各 TP rank 的最大阶段耗时与拷贝开销：

```bash
curl -fsS http://127.0.0.1:30000/start_profile -H 'Content-Type: application/json' \
  -d '{"output_dir":"/tmp/c4-index-prof","num_steps":24,"activities":["CPU","GPU"],"detailed_annotations":true,"with_stack":false,"record_shapes":false}'

PYTHONPATH=python python3 -m sglang.benchmark.c4_indexer_profile /tmp/c4-index-prof --tp-size 8 --layers 21
```
