# ScoutAttention (`scoutattn` 分支)

本分支基于论文 [ScoutAttention: Efficient KV Cache Offloading via Layer-Ahead CPU Pre-computation for LLM Inference (DAC '26)](https://doi.org/10.1145/3770743.3804320)，在 SGLang 的分级稀疏 KV 框架上实现了 **GPU-CPU 协同稀疏注意力（Co-Attention）**、**跨 CSA 超前层预测预取（Layer-Ahead Prefetch）** 与 **异步周期性 KV 缓存召回（Async Periodic KV Recall）**（同时内置 **InfiniGen** 侧流召回对比基线与校准缺失补齐模式），面向本仓库支持的 **DeepSeek-V4 / DeepSeek-V4-Flash**（混合 SWA + C4/C128 压缩稀疏注意力架构，同时支持单实例常规服务与 PD 分离 Decode 部署）。

---

## 1. 论文方案简介

在长上下文与思维链（CoT）推理场景下，Decode 阶段受限于 GPU HBM 显存容量而难以扩大批处理并发度（Batch Size）。现有将 KV Cache 卸载至主机内存（Pinned Host DRAM）的工作主要分为两类，但都会引入严重的流水线空闲气泡（Pipeline Bubbles）：
1. **基于召回的卸载方案（Recall-based，如 InfiniGen）**：在 Decode 阶段提前一层预测 Top-$k$ 重要 token，并将其 KV 从 DRAM 经 PCIe 重载回 GPU。受限于细粒度/页粒度 PCIe 有效带宽（约 0.8–15 GB/s，远低于 HBM 的 TB/s 级带宽），慢速 I/O 仍会导致高达 **61%** 的 GPU 空闲等待。
2. **同层并行协同注意力方案（Co-attention，如 HGCA）**：避免回传卸载的 KV，而是在同一层由 GPU 与 CPU 并行计算各自分区的注意力。然而 Decode 阶段 GPU 注意力算力约为 CPU 的 20 倍，同层同步等待慢速 CPU 计算仍会造成约 **57%** 的 GPU 空闲时间。

ScoutAttention 围绕三项核心机制消除上述 I/O 与算力瓶颈：

### 1.1 GPU-CPU 协同块级稀疏注意力（GPU-CPU Collaborative Sparse Co-Attention）
- **近数据协同计算替代 PCIe 召回**：现代多核服务器 CPU 的注意力计算等效吞吐（如 36 核可达约 100 GB/s）显著高于 PCIe 细粒度 KV 搬运带宽（约 15 GB/s）。因此 ScoutAttention 将非热点 KV 卸载至 Host DRAM，GPU 仅常驻紧凑的块摘要/索引键（Block Digest / Indexer Key，$K_{\mathrm{digest}}$）与固定容量的热点 KV 子集 $B_{\mathrm{gpu}}$。
- **利用时间局部性削减 CPU 计算负载**：相邻 Decode 步的重要块分布具有极强的时间局部性（相邻生成 token 间平均仅不到 15% 的 Top-$k$ 重要块发生变化）。由于绝大多数命中块已驻留在 GPU 热缓存 $B_{\mathrm{gpu}}$ 中，CPU 仅需就地计算极少量未驻留 GPU 的缺失子集：
  $$B_{\mathrm{cpu}} = B_{\mathrm{pred}} \setminus B_{\mathrm{gpu}}$$
- **基于在线 Softmax（LSE）的精确分区归并**：GPU 计算驻留命中分区的部分注意力输出与对数配分函数 $(A_{\mathrm{gpu}}, \mathrm{LSE}_{\mathrm{gpu}})$，CPU 计算主机缺失分区的 $(A_{\mathrm{cpu}}, \mathrm{LSE}_{\mathrm{cpu}})$，最终在自然对数空间下无损合并两块不相交分区的结果：
  $$\mathrm{LSE} = \log\left(\exp(\mathrm{LSE}_{\mathrm{gpu}}) + \exp(\mathrm{LSE}_{\mathrm{cpu}})\right), \quad A = \exp(\mathrm{LSE}_{\mathrm{gpu}} - \mathrm{LSE}) \cdot A_{\mathrm{gpu}} + \exp(\mathrm{LSE}_{\mathrm{cpu}} - \mathrm{LSE}) \cdot A_{\mathrm{cpu}}$$

### 1.2 超前层预测与流水线执行（Layer-Ahead Prediction & Pipelined Execution）
- **利用跨层残差相似性预测下一层 Query**：受益于 Transformer 残差连接，相邻层的输入隐状态高度相似。在 GPU 执行第 $i$ 层时，将下一稀疏层 $i+1$ 的查询投影矩阵 $W_Q^{i+1}$ 作用于当前层输入 $X^i$ 得到预测查询 $Q_{\mathrm{pred}}^{i+1}$（跨多种主流模型与真实 $Q^{i+1}$ 的余弦相似度达 **0.93–0.97**），提前筛选出下一层的重要集合与 CPU 缺失集：
  $$Q_{\mathrm{pred}}^{i+1} = W_Q^{i+1} X^i, \quad B_{\mathrm{pred}}^{i+1} = \mathrm{TopK}\!\left(Q_{\mathrm{pred}}^{i+1} {K_{\mathrm{digest}}^{i+1}}^{\top}\right), \quad B_{\mathrm{cpu}}^{i+1} = B_{\mathrm{pred}}^{i+1} \setminus B_{\mathrm{gpu}}^{i+1}$$
- **拉长流水线重叠窗口**：相比传统同层并行方案仅能与单个 GPU Attention 内核重叠（例如约 300 µs），超前层机制将索引预测、驻留分类及预取/协同计算准备提前至前序层执行，使延迟隐藏窗口扩展至完整的 Transformer 层乃至跨中间层的计算周期（涵盖 Attention、FFN 与 QKV 投影，窗口扩大约 3 倍），将 GPU 空闲占比压缩至约 **6%**。

### 1.3 异步周期性 KV 缓存召回（Asynchronous Periodic KV Cache Recall）
- **抑制重要性漂移（Importance Drift）**：随着自回归解码推进，重要 KV 集合会随上下文演进发生时间漂移；若 GPU 热缓存保持静态不变，主机缺失比例（`#miss / budget`）将逐层递增，导致 CPU 计算负载持续上升。
- **脱离关键路径的整步异步召回窗口**：每隔固定解码步数间隔触发一次异步 H2D 召回，将当前选中的热点 KV 刷入 GPU 热缓存并更新 LRU 状态。与每层阻塞等待的传统预取不同，ScoutAttention **在当前层 $i$ 的注意力计算完成后**才在后台异步流发起召回——召回的数据直到**下一 Decode 步（$m+1$）的同一层 $i$** 才会被使用，I/O 窗口从单层拉伸至整步 Decode（通常超过 20 ms），在维持低 CPU 计算占比（论文中平均仅 8.2%）的同时完全消除 GPU 的 I/O 停顿。

---

## 2. 本分支在 DeepSeek-V4 上的实现

DeepSeek-V4（如 `DeepSeek-V4-Flash`）在本仓库中采用 **SWA + C4/C128 压缩稀疏注意力（CSA）与 HCA 层交替**的混合架构。本分支的主机卸载稀疏运行时仅卸载 **C4 压缩 KV 池**（压缩比 `compress_ratio = 4`，即每 4 个 token 打包为 1 条 C4 行；每页 64 条，采用与 FlashMLA 一致的页填充布局：每条包含 `448B FP8 E4M3FN nope + 128B BF16 rope = 576B` 数据与 `8B UE8M0` 缩放因子，有效载荷 584B）；SWA KV、`c4_indexer` 索引键以及 C128 KV 均常驻 GPU（PD 分离 Direct-to-Host 模式下同样仅将 C4 KV 通过 RDMA 直写 Decode 端 `DeepSeekV4PagedHostPool`）。

结合 DeepSeek-V4 架构特性，本分支在工程实现上做了如下适配与扩展：
- **动态 CSA 层链发现与压缩边界保护**：`HiSparseCoordinator.register_dsv4_csa_layers()` 自动扫描模型中的 C4 CSA 层并建立 `source CSA -> next CSA` 跨层预取链（不假定固定层间距；首个 CSA 层无前驱，或序列尚无已提交 C4 行即 `seq_len <= 4` 时，自动回退同层索引路径）。在源 CSA 层以归一化后的输入隐状态 `x` 预测目标 CSA 层 Top-$k$ 时，若请求恰好处于 C4 压缩边界（`seq_len % 4 == 0`），目标层 `compressor` 尚未写入新增 C4 行（该位置已被 SWA 覆盖），`exclude_active_compression()` 会自动剔除该未提交边界槽位并按需重建 `deep_gemm_metadata`；到达目标 CSA 层后仍以真实输入运行 `forward_indexer_compressor()` 写入精确的 `c4_indexer` K，仅跳过重复的 Query/Top-$k$ 筛选。
- **双模式目标策略与精确 Query 协同注意力**：
  - **`scout` 模式（默认，ScoutAttention）**：源 CSA 层侧流完成目标 CSA 层 Top-$k$ 预测后，调用**无状态副作用**的 `classify_cache_residency_kernel`（不改动 `device_buffer_tokens` 与 `lru_slots`）将选择拆分为 GPU 驻留命中索引（未命中置 `-1`）与主机缺失地址 `miss_host_locs`。目标 CSA 层算出**真实 Query `q`** 后，经 `dsv4_d2h_stream` 异步拷出真实 `q` 与 `miss_host_locs` 至后台 CPU 工作线程执行 `cpu_miss_attention()`（收集页填充 C4 行、精确反量化 FP8 E4M3FN + UE8M0 并通过 PyTorch oneDNN/MKL AVX2/AVX-512/AMX 计算 QK/Softmax/PV），与 GPU 侧 `flash_mla_with_kvcache`（计算 SWA + 驻留 C4 命中项并返回 `gpu_lse`）并行重叠；随后通过 `merge_cpu_gpu_attention()` 执行自然对数 LSE 归并（正确处理 FlashMLA 空分区 `inf` 哨兵与 `attn_sink`，避免重复计入 sink 权重）。每 `dsv4_recall_interval` 个全局 Decode 批（默认 `8`），在注意力合并后于 `dsv4_periodic_stream` 异步发起真实 `swap_in` 刷新 GPU 驻留与 LRU。
  - **`infinigen` 模式（对比基线，InfiniGen）**：源 CSA 层侧流预测出目标 CSA 层 Top-$k$ 后，直接在 `dsv4_prefetch_stream` 上运行完整 HiSparse `swap_in` 内核将缺失 C4 行经 PCIe 拷入 GPU 热缓存，与源 CSA 层及中间 HCA 层计算流水线重叠，目标层通过每层 CUDA Event 等待就绪。
  - **`dsv4_prefetch_correction`（可选预测缺失校准）**：开启后目标 CSA 层仍计算真实校准 Top-$k$，并由 `correct_dsv4_prefetch()` 仅补齐预测未命中的差集槽位，便于对比分析预测 Top-$k$ 与精确 Top-$k$ 的精度/性能折中。
- **免 `--enable-hisparse` 的独立稀疏运行时策略（`SparseRuntimePolicy`）**：在 `--hisparse-config` 中显式指定 `dsv4_prefetch_mode` 为 `"scout"` 或 `"infinigen"` 即可直接激活 DeepSeek-V4 主机卸载稀疏运行时，同时支持**单实例常规推理服务**与 **PD 分离 Decode 实例**（同一配置传给 PD Prefill 实例时会自动告警忽略并保持常规 KV 池）。

### 2.1 执行数据流

```text
[Prefill / 请求准入]
  ├─ 单实例常规服务：admit_request_into_staging()
  │    └─ write_staging_stream 异步将 C4 KV 全层备份至 DeepSeekV4PagedHostPool -> alloc_device_buffer()
  └─ PD 分离 Decode：admit_request_direct()（Direct-to-Host）
       └─ Prefill 经 RDMA 将 C4 KV 直写 Decode Pinned Host 池，仅在 GPU 分配固定容量热缓存槽位

[每步 Decode（DeepSeek-V4 CSA 跨层超前流水线）]
  1. ModelRunner -> HiSparseCoordinator.begin_decode_step() & map_last_loc_to_buffer()
       ├─ 更新全局解码步计数与周期召回标志 _dsv4_periodic_due（每 dsv4_recall_interval 步触发）
       └─ _eager_backup_previous_token() 异步备份上一完成压缩的 C4 行，并为 seq_len % 4 == 0 绑定新保留槽位
  2. DeepseekV4Model.forward() -> register_dsv4_csa_layers()
       └─ 首次 Decode 自动扫描并注册有序 C4 CSA 层链 L_0 -> L_1 -> ... -> L_{m-1}
  3. 源 CSA 层 L_k（提前触发下一 CSA 层 L_{k+1} 的侧流预取，与 L_k 注意力/FFN 及中间 HCA 层重叠）
       └─ MQALayer.forward() -> launch_dsv4_next_csa_prefetch() [dsv4_prefetch_stream]
            ├─ _wait_dsv4_periodic(L_{k+1})：按需同步上一轮后台周期召回完成事件
            ├─ 以 L_k 归一化输入 x 执行 L_{k+1} 的 _compute_q_a(x) 与 indexer(..., skip_compressor=True)
            │    └─ exclude_active_compression() 排除当前步尚未写入的 C4 压缩边界行
            └─ complete_dsv4_prediction() -> _run_dsv4_selection()
                 ├─ scout 模式：classify_cache_residency_mla() 无副作用拆分 GPU hit_device_locs 与主机 miss_host_locs
                 └─ infinigen 模式：_run_swap_in_kernel() 在侧流发起 H2D 搬运并更新 LRU，记录 _dsv4_ready_events
  4. 目标 CSA 层 L_{k+1}
       ├─ dsv4/indexer.py -> try_consume_dsv4_prefetch()（首层 L_0 无前驱则走 process_dsv4_current_index()）
       │    ├─ 等待 L_{k+1} 的 _dsv4_ready_events，仅执行 forward_indexer_compressor() 写入真实 c4_indexer K
       │    └─ 若开启 dsv4_prefetch_correction：继续计算真实 Top-k 并调用 correct_dsv4_prefetch() 补齐差集
       └─ DeepseekV4AttnBackend.forward_decode()
            ├─ scout 模式：
            │    ├─ launch_dsv4_cpu_attention()：dsv4_d2h_stream 异步拷出真实 q 与 miss_host_locs，
            │    │   后台线程并行执行 cpu_miss_attention()（FP8 E4M3FN + UE8M0 反量化 + CPU QK/Softmax/PV）
            │    ├─ GPU 并行执行 flash_mla_with_kvcache[_sm120] 计算 SWA + 驻留 C4 命中项，输出 (gpu_out, gpu_lse)
            │    ├─ finish_dsv4_cpu_attention() -> merge_cpu_gpu_attention() 完成自然对数 LSE 稳定归并
            │    └─ 若命中周期召回步：_schedule_dsv4_periodic_recall() 在 dsv4_periodic_stream 异步执行真实 swap-in
            └─ infinigen 模式：直接使用侧流已换入热缓存的物理索引执行 flash_mla_with_kvcache
```

### 2.2 核心代码模块索引

| 模块 | 路径 | 职责说明 |
| --- | --- | --- |
| 稀疏运行时策略与参数解析 | `python/sglang/srt/mem_cache/sparsity/runtime.py`<br>`python/sglang/srt/mem_cache/sparsity/factory.py`<br>`python/sglang/srt/arg_groups/hisparse_hook.py`<br>`python/sglang/srt/server_args.py` | 解析 `--hisparse-config` 中的 `dsv4_prefetch_mode`（`scout` / `infinigen` 及兼容别名 `cpu` / `h2d`）、`dsv4_recall_interval`、`dsv4_prefetch_correction`、`dsv4_cpu_*` 与 `dsv4_profile*`；实现免 `--enable-hisparse` 的 `SparseRuntimePolicy` 与 PD 角色校验 |
| DeepSeek-V4 C4 显存池与容量配置 | `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`<br>`python/sglang/srt/mem_cache/kv_cache_configurator.py`<br>`python/sglang/srt/model_executor/pool_configurator.py`<br>`python/sglang/srt/disaggregation/decode.py` | 根据 `sparse_runtime_policy.enabled` 为 C4 层切换 `HiSparseC4DevicePool` 并按 `host_to_device_ratio` 缩放主机支撑逻辑池容量，适配常规服务与 PD Decode 预分配准入 |
| 超前预取与协同调度器 | `python/sglang/srt/managers/hisparse_coordinator.py`<br>`python/sglang/srt/managers/scheduler.py` | 动态注册 CSA 层链，编排 `dsv4_prefetch_stream`（跨 CSA 预测与分类/侧流召回）、`dsv4_d2h_stream`（真实 Q 与缺失索引下发）、后台 CPU 注意力线程池、`dsv4_periodic_stream`（异步周期 KV 召回）、逐层耗时剖析以及 staging 中止资源安全回收 |
| CUDA 无副作用驻留分类内核 | `python/sglang/kernels/jit/csrc/kvcacheio/hisparse.cuh`<br>`python/sglang/kernels/ops/kvcache/hisparse.py` | JIT 编译 `classify_cache_residency_kernel`（`classify_cache_residency_mla`），在不修改 `device_buffer_tokens` 与 `lru_slots` 的前提下将 Top-$k$ 拆分为 GPU 命中槽位与 Pinned Host 缺失地址 |
| CPU 缺失注意力与 LSE 归并 | `python/sglang/srt/layers/attention/dsv4/hisparse_cpu.py` | 实现页填充 C4 布局收集与 `FP8 E4M3FN + UE8M0` 反量化（`gather_and_dequant_host_c4`）、基于 PyTorch CPU 分发器的缺失部分注意力（`cpu_miss_attention`）以及兼容 `attn_sink` 的稳定 LSE 归并（`merge_cpu_gpu_attention`） |
| 模型层、C4 Indexer 与注意力后端接入 | `python/sglang/srt/models/deepseek_v4.py`<br>`python/sglang/srt/layers/attention/dsv4/indexer.py`<br>`python/sglang/srt/layers/attention/dsv4/metadata.py`<br>`python/sglang/srt/layers/attention/deepseek_v4_backend.py`<br>`python/sglang/kernels/ops/attention/flash_mla_sm120.py` | 在 `MQALayer` 入口触发下一 CSA 预取，在 `C4IndexerBackendMixin` 处理压缩边界过滤、预取消费与校准补齐，在 `DeepseekV4AttnBackend` 并行调度 CPU 缺失注意力与 GPU FlashMLA LSE 合并（含 SM120 Triton LSE 修复） |

---

## 3. 配置与启动方式（DeepSeek-V4-Flash）

### 3.1 参数说明

在 DeepSeek-V4 上，通过 `--hisparse-config` 显式设置 `dsv4_prefetch_mode` 为 `"scout"` 或 `"infinigen"` 即可启用主机卸载稀疏运行时（**无需**额外传入 `--enable-hisparse`；若仅传旧版 `--enable-hisparse` 而不指定模式，则默认使用 `"scout"`）。启用该运行时必须同时传入 `--disable-radix-cache` 与 `--disable-decode-cuda-graph`。

```json
{
  "top_k": 512,
  "device_buffer_size": 4096,
  "host_to_device_ratio": 4,
  "dsv4_prefetch_mode": "scout",
  "dsv4_recall_interval": 8,
  "dsv4_prefetch_correction": false,
  "dsv4_cpu_attention_backend": "auto",
  "dsv4_cpu_threads": 0,
  "dsv4_profile": false,
  "dsv4_profile_log_interval": 100
}
```

关键字段说明：
- `dsv4_prefetch_mode`（str，默认 `"scout"`）：目标层策略选择。`"scout"` 启用 ScoutAttention（无副作用分类 + CPU 缺失部分注意力 + 异步周期召回）；`"infinigen"` 启用侧流 H2D 全量召回基线（旧别名 `"cpu"` 与 `"h2d"` 仍兼容但会打印弃用警告）。**显式指定该字段即可在单实例或 PD Decode 实例上激活稀疏运行时**。
- `top_k`（int，默认 `2048`，单位为 **C4 压缩条目**）：每步稀疏选择的条目数；当模型配置含 `index_topk`（如 DeepSeek-V4-Flash 为 `512`，对应 `2048` 原始 token）时优先采用模型配置的 `index_topk`。
- `device_buffer_size`（int，默认 `2 * top_k`，单位为 **C4 压缩条目**，须满足 `device_buffer_size >= top_k`）：每请求常驻 GPU 的热缓存容量（例如 `4096` 条 C4 对应 16K 原始 token 跨度）。
- `host_to_device_ratio`（int，默认 `2`）：Pinned Host C4 逻辑池相对 GPU C4 池的容量倍数，可根据宿主机内存大小按需调大（例如约 1 TB 主机内存可设为 `5`，约 2 TB 可设为 `10`）。
- `dsv4_recall_interval`（int，默认 `8`）：`scout` 模式下触发后台异步 H2D 周期召回的全局 Decode 批间隔；设为 `<= 0` 可关闭周期召回（用于消融实验）。
- `dsv4_prefetch_correction`（bool，默认 `false`）：是否在目标 CSA 层用真实校准 Top-$k$ 补齐预测未命中的 KV 差集。
- `dsv4_cpu_attention_backend`（str，默认 `"auto"`）：CPU 缺失注意力后端（支持 `"auto"` 或 `"torch"`，底层经 PyTorch oneDNN/MKL 自动选择宿主机支持的 AVX2 / AVX-512 / AMX 指令集）。
- `dsv4_cpu_threads`（int，默认 `0`）：PyTorch CPU 算子内并行线程数，`0` 表示保持进程默认线程配置。
- `dsv4_profile` / `dsv4_profile_log_interval`（bool / int，默认 `false` / `100`）：开启逐层 CUDA Event 与 CPU 墙钟统计，每 `dsv4_profile_log_interval` 个 Decode 批输出一次各阶段 mean/p50/p95/max 延迟与重叠率摘要（含同步计时开销，仅建议在性能诊断时开启）。

> 注意：当前 DeepSeek-V4 稀疏运行时约束为 **NVIDIA CUDA**、`PP=1`、不与投机解码或 `--dcp-size > 1` 同时开启，且需传入 `--disable-radix-cache` 与 `--disable-decode-cuda-graph`。在 SM120 架构 GPU 上运行 `scout` 模式时，需额外设置环境变量 `SGLANG_SM120_FLASHMLA_BACKEND=triton` 以返回合并所需的 LSE。

### 3.2 DeepSeek-V4-Flash 参考启动命令

**1）单实例常规服务 — ScoutAttention 模式（推荐默认）：**

```bash
SGLANG_DSV4_FP4_EXPERTS=0 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256 \
python3 -m sglang.launch_server \
  --model-path <DEEPSEEK_V4_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp 4 \
  --page-size 256 \
  --disable-radix-cache \
  --disable-decode-cuda-graph \
  --hisparse-config '{"top_k": 512, "device_buffer_size": 4096, "host_to_device_ratio": 4, "dsv4_prefetch_mode": "scout", "dsv4_recall_interval": 8}' \
  --max-running-requests 64 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 --port 30000
```

**2）单实例常规服务 — InfiniGen 侧流召回模式（用于对比实验）：**

```bash
SGLANG_DSV4_FP4_EXPERTS=0 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256 \
python3 -m sglang.launch_server \
  --model-path <DEEPSEEK_V4_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp 4 \
  --page-size 256 \
  --disable-radix-cache \
  --disable-decode-cuda-graph \
  --hisparse-config '{"top_k": 512, "device_buffer_size": 4096, "host_to_device_ratio": 4, "dsv4_prefetch_mode": "infinigen"}' \
  --max-running-requests 64 \
  --mem-fraction-static 0.85 \
  --host 0.0.0.0 --port 30000
```

**3）PD 分离部署（Prefill + Direct-to-Host ScoutAttention Decode）：**

```bash
# Prefill 实例（即使传入相同 --hisparse-config 也会自动忽略并保持常规 KV 池）
SGLANG_DSV4_FP4_EXPERTS=0 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256 \
python3 -m sglang.launch_server \
  --model-path <DEEPSEEK_V4_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp-size 8 --dp-size 8 --enable-dp-attention \
  --page-size 256 \
  --context-length 81920 \
  --chunked-prefill-size 65536 \
  --mem-fraction-static 0.85 \
  --disaggregation-mode prefill \
  --disaggregation-ib-device mlx5_0,mlx5_1,mlx5_2,mlx5_3 \
  --host 0.0.0.0 --port 30000

# Decode 实例（C4 KV 经 RDMA Direct-to-Host 直写主机内存，启用 ScoutAttention）
SGLANG_DSV4_FP4_EXPERTS=0 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256 \
python3 -m sglang.launch_server \
  --model-path <DEEPSEEK_V4_FLASH_MODEL_PATH> \
  --trust-remote-code \
  --tp-size 8 --dp-size 8 --enable-dp-attention \
  --page-size 256 \
  --context-length 81920 \
  --mem-fraction-static 0.85 \
  --disable-radix-cache \
  --disable-decode-cuda-graph \
  --disaggregation-mode decode \
  --disaggregation-ib-device mlx5_0,mlx5_1,mlx5_2,mlx5_3 \
  --hisparse-config '{"top_k": 512, "device_buffer_size": 6144, "host_to_device_ratio": 10, "dsv4_prefetch_mode": "scout", "dsv4_recall_interval": 8}' \
  --host 0.0.0.0 --port 30001
```

> 建议调试与剖析顺序：首次验证可先设置较小的 `--max-running-requests`（如 `8` 或 `16`）并在 `--hisparse-config` 中临时开启 `"dsv4_profile": true` 观察启动日志汇报的 CPU 指令集能力（AVX2/AVX-512/AMX）及逐层 `prefetch_overlap_coverage`、`attention_overlap_coverage`、`cpu_unhidden_ms` 与 `periodic_kv_recall_wait_ms`；确认重叠充分且无异常后，将 `"dsv4_profile"` 设回 `false` 再进行高并发吞吐压测。

---

## 4. 测试指南

### 4.1 CPU 单元测试（无需 GPU）

运行 CPU 侧 C4 页反量化与 LSE 归并、独立稀疏运行时配置矩阵、DeepSeek-V4 C4 显存池切换以及容量/参数校验单元测试：

```bash
PYTHONPATH=python python3 -m pytest -q \
  test/registered/kernels/ops/attention/test_dsv4_hisparse_cpu.py \
  test/registered/mem_cache/test_hisparse_config.py \
  test/registered/unit/mem_cache/test_dsv4_sparse_runtime_pool.py \
  test/registered/unit/managers/test_hisparse_unit.py \
  test/registered/unit/mem_cache/test_hisparse_allocator.py \
  test/registered/unit/mem_cache/test_hisparse_max_token_pool_size.py \
  test/registered/unit/server_args/test_server_args.py
```

测试覆盖点：
- `test_dsv4_hisparse_cpu.py`：`FP8 E4M3FN` 与 `UE8M0` 参考解码精度、页填充 C4 布局（64 行/页，576B 数据 + 8B scale）跨页边界收集、`cpu_miss_attention` 部分输出与自然对数 LSE 计算，以及 `merge_cpu_gpu_attention` 不相交分区归并与 FlashMLA `attn_sink` 防重计入验证。
- `test_hisparse_config.py` & `test_dsv4_sparse_runtime_pool.py`：`dsv4_prefetch_mode`（`scout` / `infinigen` 及旧别名 `cpu` / `h2d`）参数校验、单实例/PD Prefill/PD Decode 运行时激活矩阵、`--disable-radix-cache` / `--dcp-size` 约束检查，以及 `HiSparseC4DevicePool` 与常规 `DeepSeekV4SingleKVPool` 的按需切换。

### 4.2 NVIDIA GPU 内核测试

在配备 NVIDIA GPU 的环境中，运行 JIT CUDA 驻留分类与 C4 换入搬运内核测试：

```bash
PYTHONPATH=python python3 -m pytest -q \
  test/registered/kernels/ops/kvcache/test_hisparse.py
```

验证内容包括：
- `classify_cache_residency_mla`：精确拆分 GPU 驻留命中物理槽位与主机缺失位置、统计 `miss_count`，并严格验证执行前后 `device_buffer_tokens`、`lru_slots` 与 `device_buffer` 零状态突变；
- DeepSeek-V4 C4 页填充布局下的 `load_cache_to_device_buffer_dsv4_mla` 与 `transfer_cache_dsv4_mla` 搬运一致性。

### 4.3 DeepSeek-V4-Flash 端到端验证与基准对比

1. **端到端回归测试（H200）**：
   - 单实例独立运行时（覆盖 `scout` 与 `infinigen` 并发短请求与超出 `device_buffer_size` 的长上下文请求）：
     ```bash
     PYTHONPATH=python python3 -m pytest -q \
       test/registered/models_e2e/test_deepseek_v4_sparse_runtime_h200.py
     ```
   - PD 分离部署（覆盖 `TestDisaggregationDSV4ScoutAttention`、`TestDisaggregationDSV4InfiniGen` 与传统 `--enable-hisparse` 的 GSM8K 精度验证）：
     ```bash
     PYTHONPATH=python python3 -m pytest -q \
       test/registered/disaggregation/test_disaggregation_hisparse.py
     ```
2. **正确性对齐与消融/吞吐压测**：
   - **正确性与消融对比**：在 `temperature=0` 长上下文（16K–64K+）下，依次对比全量常驻（不传 `dsv4_prefetch_mode`）、`infinigen` 模式、`scout` 无周期召回（`"dsv4_recall_interval": 0`）、`scout` 默认周期召回（`"dsv4_recall_interval": 8`）以及开启 `"dsv4_prefetch_correction": true` 时的生成质量与 LongBench / GSM8K 得分。
   - **长上下文吞吐基准**：使用 `sglang.bench_serving`（例如 `python3 -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port 30000 --dataset-name random --random-input-len 32768 --random-output-len 1024 --max-concurrency <C> --num-prompts <N>`）在不同输入长度（8K–100K）和并发度 $C$ 下对比 Decode 输出吞吐（tokens/s）、TPOT 与 GPU 空闲率。

---

## 5. 论文引用

```bibtex
@inproceedings{zhang2026scoutattention,
  author    = {Zhang, Qiuyang and Zhou, Kai and Tang, Ding and Lu, Kai and Li, Cheng and Yang, Zhenyu and Xu, Peng and Wan, Jiguang},
  title     = {ScoutAttention: Efficient KV Cache Offloading via Layer-Ahead CPU Pre-computation for LLM Inference},
  booktitle = {Proceedings of the 63rd ACM/IEEE Design Automation Conference (DAC '26)},
  year      = {2026},
  address   = {Long Beach, CA, USA},
  publisher = {ACM},
  pages     = {1--7},
  doi       = {10.1145/3770743.3804320}
}
```
