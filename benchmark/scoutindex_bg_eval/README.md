# ScoutIndex (SIGOPS ATC '27) 背景与动机实验测试计划及绘图套件

本目录包含 **ScoutIndex** 论文（目标投稿会议：**ACM SIGOPS ATC 2027**）在 **§2 Background**、**§3 Motivation** 以及 **§5 / §6 / §7 设计章节开头动机呼应** 中所需的全部 **背景与动机验证实验（BG-0 至 BG-5）** 的详尽执行指南、自动化采集/解析脚本、结构化数据模板，以及一键生成论文级矢量图表（`.pdf` / `.png`）与 LaTeX 代码片段（`.tex`）的绘图工具链。

---

## 1. 目录结构与实验总览

```text
benchmark/scoutindex_bg_eval/
├── README.md                          # 本测试计划与分步操作手册
├── plot_bg_figures.py                 # 一键绘图与 LaTeX 表格/pgfplots 坐标生成器
├── data/
│   └── bg_eval_results.json           # 统一实验数据文件（当前含占位数据，实测后替换并置 is_placeholder=false）
├── scripts/
│   ├── bench_bg1_pcie_streaming.py    # [BG-0 & BG-1] 显存占比核算 + 单卡/多卡物理 PCIe Pinned H2D 带宽实测
│   ├── parse_c4_timing.py             # [BG-2 & BG-3] 解析 SGLANG_DSV4_C4_TIMING_DIR 零图断裂采样日志
│   ├── bench_bg3_cpu_indexer.py       # [BG-3] 独立 NUMA 绑核 CPU Indexer 微基准（朴素 PyTorch vs C++ FP32 vs AMX+AVX512）
│   ├── eval_bg4_pred_fidelity.py      # [BG-4] 跨层超前查询预测保真度评估（CosSim / Top-k 重合率 / 注意力质量召回率）
│   └── calc_bg5_pool_utilization.py   # [BG-5] 静态多池失衡利用率与统一 LCM 共享池最大准入并发核算 + 启动日志解析
├── figures/                           # 自动生成的论文排版级 PDF 矢量图与 300-DPI PNG 预览图
└── latex_snippets/                    # 自动生成的可直接替换进论文 sections/*.tex 的 booktabs 表格与 pgfplots 坐标
```

### 实验与论文图表一一映射表

| 实验编号 | 对应论文章节与图表 | 核心待证论点（Takeaway） | 依赖脚本 | 是否需要完整权重/多卡 GPU |
| :--- | :--- | :--- | :--- | :--- |
| **BG-0** | **§2.2 Table 1** & `fig_bg0_hbm_footprint_scaling` | HiSparse 卸载主 KV 后，全历史 `Indexer-K` 在 128K 下达 `Hot KV Buffer` 的 **3.8×–15.0×**，成为第一大显存瓶颈 | `bench_bg1_pcie_streaming.py` | 否（解析核算 + 启动日志核对） |
| **BG-1** | **§2.3 Figure 2** (`fig2_pcie_streaming_bw`) | 将 `Indexer-K` 放主机并每步经 PCIe 流式传回 GPU 打分，带宽需求超出单卡 PCIe Gen4/Gen5 物理上限 **3×–100×+**，且与 KV Miss H2D 争抢链路 | `bench_bg1_pcie_streaming.py --measure-pcie` | 单机 GPU 即可（无需模型权重） |
| **BG-2** | **§3.2 支撑数据** & `fig_bg2_cudagraph_modes` | 多卡 MoE 解码对主机启动开销极敏感：`Eager` 与按稀疏层切碎的 `Breakable CUDA Graph`（22 段）相比单主图带来显著 TPOT 退化 | `parse_c4_timing.py` | 需要（8×GPU + DS-V4-Flash 权重或 `--load-format dummy`） |
| **BG-3** | **§3.3 Figure 3** & **§6 Table 3** | 朴素 CPU 索引（`FP8 Unpack + QK^T` + `torch.topk`）单层耗时达数十毫秒，远超 GPU 单层与跨稀疏层可掩盖窗口（~0.8–2.3 ms）；ScoutIndex AMX + 两阶段 AVX-512 Top-k 将其压入可掩盖窗口内 | `bench_bg3_cpu_indexer.py` + `parse_c4_timing.py` | CPU 部分**无需 GPU/权重**；GPU 窗口由 BG-2 顺带采集 |
| **BG-4** | **§5.1 Table 2** & `fig_bg4_pred_fidelity` | 即便跨越中间 1–2 层非稀疏层（SWA / C128），相邻残差预测的查询仍保持高余弦相似度、>80% Top-k 重合率与 >95% 注意力概率质量召回率，长文本基准精度几乎无损 | `eval_bg4_pred_fidelity.py` | 需要真实权重（精度评测） |
| **BG-5** | **§7 Figure 7a & 7b** (`fig7_hbm_pool_imbalance`) | 卸载 `Indexer-K` 后，HiSparse 原有静态独立多池在 33K 突发与 128K 长上下文下产生严重显存搁浅（某池 99% 满而另一池 <30%）；统一固定地址 LCM 共享池消除搁浅并将突发并发再提升 ~1.5×（相对 HiSparse 总体提升 3.5×–4.9×） | `calc_bg5_pool_utilization.py` | 解析核算免 GPU；真实准入核验可用 `--load-format dummy` |

---

## 2. 实验前硬件与环境预检（Pre-flight Checklist）

在 GPU 服务器（推荐：8× H100/H200/H800 + 双路第 4/5/6 代 Intel Xeon Scalable，支持 `AMX-BF16` 与 `AVX-512`）上执行实验前，请先运行以下命令记录硬件拓扑并确认内核可用性：

```bash
# 1. 记录 CPU 型号、物理核数、NUMA 拓扑以及 AMX / AVX-512 指令集标志
lscpu | grep -E "Model name|Socket|Core\(s\) per socket|Thread\(s\) per core|NUMA"
grep -m1 -o -E "amx_tile|amx_bf16|avx512f|avx512bf16|avx512_vpopcntdq" /proc/cpuinfo | sort -u

# 2. 检查 GPU 与 NUMA 节点的亲和关系及物理 PCIe 协商速率（Gen4 16GT/s 或 Gen5 32GT/s, x16）
nvidia-smi topo -m
nvidia-smi -q -i 0 | grep -A 6 "PCIe Generation"

# 3. 锁定 CPU 频率为 performance 模式，避免节能降频干扰 CPU 微基准测试
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor || true

# 4. 预编译并校验 ScoutIndex C++ AMX / AVX-512 JIT 扩展（确保 amx_unavailable_reason() 返回空字符串）
python3 -c "
from sglang.srt.layers.attention.dsv4.cpu_indexer import _cpu_kernel
mod = _cpu_kernel(amx=True)
reason = mod.amx_unavailable_reason() if hasattr(mod, 'amx_unavailable_reason') else ''
print('AMX kernel loaded successfully! Unavailable reason:', repr(reason))
assert reason == '', f'AMX not active on this host: {reason} (check Linux kernel >= 5.16 XSAVE support)'
"
```

> **提示（Decode 阶段独立评测技巧）**：由于论文聚焦 **Decode 阶段**，在仅测量 **延迟 / 吞吐 / 显存准入上限**（BG-2、BG-3 GPU 窗口、BG-5）而无需检验生成文本语义的实验中，可使用 `--load-format dummy`（免加载真实磁盘权重）以及 PD 分离 Decode 模拟参数 `--disaggregation-mode decode --disaggregation-transfer-backend fake`（跳过超长上下文 Prefill 等待时间，直接以指定上下文长度进入稳态 Decode！）。只有 **BG-4（预测保真度与下游任务精度）** 必须加载真实模型 Checkpoint。

---

## 3. 分步实验执行指南

### 实验 BG-0 & BG-1：单请求显存瓶颈核算与物理 PCIe 流式带宽实测（对应 §2.2 Table 1 & §2.3 Figure 2）

#### 实验目的
1. 定量展示在 `L = 128K`（及 `33K -> 256K` 扩展区间）下，`DeepSeek-V4-Flash`、`GLM-5.3`、`DeepSeek-V3.2` 的单请求 `Indexer-K` 显存体积远超 `Hot KV Buffer`（Table 1）。
2. 实测当前服务器单卡与 8 卡并发 Pinned Host-to-Device (`cudaMemcpyAsync`) 物理有效带宽上限（PCIe 4.0 x16 约 `25–26 GB/s`，PCIe 5.0 x16 约 `52–56 GB/s`），并对比在目标 `TPOT = 30 ms`、`B ∈ {16, 32, 64}` 下每步从主机流式拉取全量 `Indexer-K` 所需的单卡带宽需求（Figure 2）。

#### 执行步骤
```bash
# 在 GPU 节点上直接运行（自动实测单卡与 8 卡并发 Pinned H2D 物理带宽，并更新 bg_eval_results.json）：
python3 benchmark/scoutindex_bg_eval/scripts/bench_bg1_pcie_streaming.py \
    --context-len 131072 \
    --target-tpot-ms 30.0 \
    --batch-sizes 16 32 64 \
    --measure-pcie \
    --payload-mb 256 \
    --update-json

# （可选对比）查看 33K 中等上下文（--context-len 33792）或 256K 超长上下文（--context-len 262144）下的流式带宽需求：
python3 benchmark/scoutindex_bg_eval/scripts/bench_bg1_pcie_streaming.py --context-len 33792 --target-tpot-ms 30.0
```
> **预期观察**：由于 MQA 结构的 `Indexer-K` 为单头共享键（每槽位 `128 B FP8 + 4 B FP32 scale = 132 B`，在每个 TP rank 上完整保存），即便在 4:1 C4 压缩的 `DeepSeek-V4-Flash` 上，`128K` 上下文、`B=16/32/64` 每卡流式拉取仍需 `48.4 / 96.9 / 193.7 GB/s`，在 `B=16` 即突破 PCIe 4.0 上限（~25 GB/s）并逼近 PCIe 5.0 极限（~55 GB/s），在 `B=32/64` 下彻底超限并与 HiSparse 按需 KV Cache-Miss H2D 传输严重争抢链路；而在 `1:1` 粒度的 `GLM-5.3` 与 `DeepSeek-V3.2` 上需求更是高达 `360–2,250+ GB/s`，在通用 PCIe 服务器上完全不可行。

---

### 实验 BG-2：多卡 MoE 下三种 CUDA Graph 执行模式的解码延迟与启动开销对比（对应 §3.2 支撑数据）

#### 实验目的
验证为什么针对 7B/14B 稠密小模型（如 ScoutAttention）可接受的 **关闭 CUDA Graph（Eager）** 或 **按稀疏层分段打断的 Breakable CUDA Graph（22 段）** 在多卡 TP/EP MoE 模型（`DeepSeek-V4-Flash`，61 层含 21 层 CSA，每层含 MoE 路由、专家分组 GEMM 与跨卡 All-to-All/All-Reduce 集合通信微内核）上会造成严重的内核发射气泡与同步税，从而确立 **单主图（Single Main CUDA Graph, `in_graph`）** 的设计必要性。

#### 三组对照配置与启动命令
设置公共环境变量与模型路径（若仅测延迟，可加 `--load-format dummy`）：
```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash   # 或配合 --load-format dummy
export HISPARSE_SHARED_CFG='{"top_k":512,"device_buffer_size":1024,"pool_mode":"shared","target_context_len":131072,"target_prompt_len":131072,"min_context_len":33792}'
```

1. **组 A — `Eager (--disable-cuda-graph)`**：
   ```bash
   SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
   SGLANG_INDEX_LAYER_AHEAD=1 \
   SGLANG_DSV4_CPU_INDEXER_AMX=1 \
   SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
   SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
   python3 -m sglang.launch_server \
       --model-path "$MODEL_PATH" --tp-size 8 --trust-remote-code \
       --enable-hisparse --disable-radix-cache --page-size 256 \
       --hisparse-config "$HISPARSE_SHARED_CFG" \
       --disable-cuda-graph \
       --port 30000
   ```

2. **组 B — `Breakable CUDA Graph (SGLANG_DSV4_C4_INDEX_GRAPH_MODE=split)`**（在每个 CSA 层因主机 Top-k 回拷打断分段录制，共约 22 段小图）：
   ```bash
   mkdir -p /tmp/c4_timing_breakable
   SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
   SGLANG_INDEX_LAYER_AHEAD=1 \
   SGLANG_DSV4_C4_INDEX_GRAPH_MODE=split \
   SGLANG_DSV4_CPU_INDEXER_AMX=1 \
   SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
   SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
   SGLANG_DSV4_C4_TIMING_DIR=/tmp/c4_timing_breakable \
   SGLANG_DSV4_C4_TIMING_EVERY=11 \
   python3 -m sglang.launch_server \
       --model-path "$MODEL_PATH" --tp-size 8 --trust-remote-code \
       --enable-hisparse --disable-radix-cache --page-size 256 \
       --hisparse-config "$HISPARSE_SHARED_CFG" \
       --cuda-graph-bs 1 8 16 32 64 \
       --port 30000
   ```

3. **组 C — `ScoutIndex Single Main CUDA Graph (SGLANG_DSV4_C4_INDEX_GRAPH_MODE=in_graph)`**（全预测 CSA 链封装于单个主 CUDA Graph 内，通过双缓存行映射邮箱同步）：
   ```bash
   mkdir -p /tmp/c4_timing_in_graph
   SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
   SGLANG_INDEX_LAYER_AHEAD=1 \
   SGLANG_DSV4_C4_INDEX_GRAPH_MODE=in_graph \
   SGLANG_DSV4_C4_COMPACT_TAIL=1 \
   SGLANG_DSV4_CPU_INDEXER_AMX=1 \
   SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
   SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
   SGLANG_DSV4_C4_TIMING_DIR=/tmp/c4_timing_in_graph \
   SGLANG_DSV4_C4_TIMING_EVERY=11 \
   python3 -m sglang.launch_server \
       --model-path "$MODEL_PATH" --tp-size 8 --trust-remote-code \
       --enable-hisparse --disable-radix-cache --page-size 256 \
       --hisparse-config "$HISPARSE_SHARED_CFG" \
       --cuda-graph-bs 1 8 16 32 64 \
       --port 30000
   ```

#### 施压与采样解析命令
对每组服务依次发送固定并发 `B ∈ {1, 8, 16, 32, 64}`、`input_len=130000, output_len=128` 的请求：
```bash
for BS in 1 8 16 32 64; do
  python3 -m sglang.bench_serving \
      --backend sglang --host 127.0.0.1 --port 30000 \
      --dataset-name random --random-input-len 130000 --random-output-len 128 \
      --random-range-ratio 1.0 --num-prompts $((BS * 2)) --max-concurrency "$BS"
done

# 解析 C4Timing 采样文件，直接获得各 Batch Size 下的 TPOT (period_ms)、Graph Replay (graph_ms)、
# Host Launch Overhead (period_ms - graph_ms)，以及 GPU 单层时间和跨稀疏层可掩盖窗口 (preceding_ms)！
python3 benchmark/scoutindex_bg_eval/scripts/parse_c4_timing.py \
    --timing-dir /tmp/c4_timing_breakable --rank 0 --warmup 5

python3 benchmark/scoutindex_bg_eval/scripts/parse_c4_timing.py \
    --timing-dir /tmp/c4_timing_in_graph --rank 0 --warmup 5 \
    --dump-summary-json /tmp/c4_in_graph_summary.json
```
将三组的 `TPOT (ms)` 与 `Host Launch Overhead (ms)` 填入 `data/bg_eval_results.json` 的 `bg2_cudagraph_modes` 字段。

---

### 实验 BG-3：朴素 CPU 索引延迟拆解 vs. GPU 可掩盖窗口与 ScoutIndex CPU 内核（对应 §3.3 Figure 3 & §6 Table 3）

#### 实验目的
1. **§3.3 Figure 3（动机挑战二）**：用实测数据证明，尽管服务器配备第 4–6 代 Xeon CPU，直接使用朴素 PyTorch CPU 实现（分页 `FP8 -> BF16` 解包 + `torch.bmm` $QK^\top$ 打分 + `torch.topk` 选择）在单 rank 分配的物理核预算（如双路 112 物理核 / 8 卡 = **14 物理核/rank**）下，**单层** 延迟在 `B=16..64` 时高达 `25–100+ ms`，比 GPU 跨稀疏层可掩盖计算窗口（`preceding_ms` ≈ `0.85–2.3 ms`）慢 **20×–45×**，且打分与 Top-k 两阶段均超出整个窗口预算。
2. **§6 Table 3（CPU 内核设计章节动机呼应）**：同时测量 C++ 标量/AVX FP32 基线与 ScoutIndex 的 **AMX-BF16 转置分块打分 + 两阶段无索引直方图 AVX-512 Top-k**，证明优化后单层总耗时降至 `0.12–3.0 ms` 量级（提速 **25×–35×**），成功压入跨稀疏层 GPU 可掩盖窗口内。

#### 执行步骤（纯 CPU 节点即可独立运行！）
```bash
# 绑定到 NUMA Node 0 的物理核（例如双路 56 核/路、共 8 张 GPU 时，每张 GPU 对应 14 个独立物理核）：
numactl --cpunodebind=0 --membind=0 \
  python3 benchmark/scoutindex_bg_eval/scripts/bench_bg3_cpu_indexer.py \
    --threads 14 \
    --context-len 131072 \
    --compress-ratio 4 \
    --page-size 64 \
    --top-k 512 \
    --batch-sizes 1 8 16 32 64 \
    --warmup 5 \
    --iters 15 \
    --update-json
```
随后将 **实验 BG-2 组 C** 中 `parse_c4_timing.py` 输出的 `1-Lyr(ms)`（填入 `gpu_single_layer_ms`）和 `MaskWin(ms)`（均值填入 `gpu_inter_sparse_window_avg_ms`，`3+-hop` 均值填入 `gpu_inter_sparse_window_max_3hop_ms`）同步到 `data/bg_eval_results.json` 的 `bg3_cpu_indexer_latency` 字段。

---

### 实验 BG-4：跨非稀疏层的超前查询预测保真度与下游精度验证（对应 §5.1 Table 2）

#### 实验目的
在混合架构（`DeepSeek-V4-Flash` 中 CSA 稀疏层之间穿插了 1–2 层 SWA 或 C128 非稀疏层；`GLM-5.3` 中 IndexShare 每隔 2 层才重算一次索引）下，定量证明利用前一个稀疏层输入残差状态 $h^{l_{\text{prev}}}$ 超前预测下一稀疏层查询 $\widehat{Q}^l$ 的有效性：
1. **微观指标（按跨层跳数分组：`1-hop` 相邻 CSA、`2-hop` 跨 1 层 SWA、`3-hop` 跨 SWA+C128、`GLM-5.3 2-layer IndexShare`）**：
   - 查询余弦相似度 $\cos(\widehat{Q}^l, Q^l)$；
   - Top-$k$ 索引集合重合率 $|\operatorname{TopK}(\hat{s}^l, k) \cap \operatorname{TopK}(s^l, k)| / k$；
   - **Softmax 后注意力概率质量召回率（Post-Softmax Attention Mass Recall）**——即便边界低分块有 15%–18% 替换，主导 Softmax 权重的尖峰块仍被 >95% 召回。
2. **宏观端到端精度**：在 `RULER-128K`（13 子任务平均）与 `LongBench` 上对比 `Exact GPU Index (SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1)` 与 `ScoutIndex Layer-Ahead (SGLANG_INDEX_LAYER_AHEAD=1)` 的精度差 $\Delta$（目标 $|\Delta| \le 0.3\%$）。

#### 执行步骤
1. **快速自检指标计算流水线**：
   ```bash
   python3 benchmark/scoutindex_bg_eval/scripts/eval_bg4_pred_fidelity.py --synthetic-smoke
   ```
2. **采集真实长上下文 Decode 预测保真度**：
   - 在使用 `sglang.Engine` 运行长上下文评测样本（如 32 条 `RULER-128K` 样本）的评测脚本中，导入并挂载 `eval_bg4_pred_fidelity.py` 提供的无侵入 Hook（或在离线评测脚本中保存每对关联稀疏层的 `(q_exact, q_pred, scores_exact, scores_pred)` `.pt` 快照到 `/tmp/bg4_traces/`）：
     ```python
     from benchmark.scoutindex_bg_eval.scripts.eval_bg4_pred_fidelity import (
         attach_prediction_fidelity_hooks,
     )
     handles = attach_prediction_fidelity_hooks(model_runner.model, "/tmp/bg4_traces/dsv4_cos.jsonl")
     ```
   - 聚合统计并自动更新 JSON：
     ```bash
     python3 benchmark/scoutindex_bg_eval/scripts/eval_bg4_pred_fidelity.py \
         --trace-dir /tmp/bg4_traces --model-tag dsv4 --top-k 512 --update-json
     ```
3. **下游基准测试对照（Exact GPU Index vs. ScoutIndex Layer-Ahead）**：
   - **基线（Exact GPU Index）**：`SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1 SGLANG_INDEX_LAYER_AHEAD=0` 启动服务，运行 `RULER-128K` / `LongBench` 评测客户端。
   - **ScoutIndex 超前预测**：`SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 SGLANG_INDEX_LAYER_AHEAD=1` 启动服务，运行完全相同的评测种子，将得分填入 `bg4_prediction_fidelity.downstream_accuracy`。

---

### 实验 BG-5：静态多池显存分配失衡与统一固定地址 LCM 共享池并发收益（对应 §7 Figure 7a & 7b）

#### 实验目的
证明 HiSparse 原有的 **静态物理隔离多池设计**（`Full C128 Pool`、`SWA Pool`、`Hot C4 KV Pool` 各自固定预算、互不借用）在 `Indexer-K` 驻留 GPU 时被 `Indexer-K` 巨额显存开销掩盖；一旦 ScoutIndex 将 `Indexer-K` 卸载至主机释放出大量 HBM，静态多池的比例失衡立刻暴露：
- **Figure 7a（准入饱和时的各池显存利用率失衡）**：按 128K 目标配置的静态池遇到 `33K` 突发短请求时，`Hot KV (C4)` 与 `SWA` 池率先 98%+ 耗尽并拒绝新请求，而 `Full C128` 池利用率不足 30%（>70% 显存被闲置搁浅）；反之按短上下文偏置配置的静态池遇到 `128K` 长请求时，`Full C128` 99% 耗尽而 `Hot KV` / `SWA` 搁浅过半；**ScoutIndex 统一 LCM 共享池** 在任意负载下均实现 ~99% 统一池利用率、零显存搁浅。
- **Figure 7b（固定单卡 HBM 预算下的最大准入并发数）**：对比三组系统在 `33K Short Burst` 与 `128K Long Context` 下的最大并发请求数 `max_running_requests`。

#### 执行步骤
1. **第一步：启动真实 SGLang 服务捕获三组配置的精确池容量日志（支持 `--load-format dummy` 快速核验，约 10 秒/组）**
   分别以相同 `--mem-fraction-static` 与相同 TP 规模启动以下三组配置，并将标准输出重定向到日志文件（**注意：切勿在配置 3 中传入较小的 `--max-running-requests`，否则 `HiSparsePolicy.solve()` 会在请求上限处提前截断，无法吃满同等 HBM 预算**）：
   - **配置 1 — HiSparse 原生基线（`Indexer-K` 驻留 GPU + 原有静态比例池 `pool_mode="ratio"`）**：
     ```bash
     SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1 \
     python3 -m sglang.launch_server \
         --model-path "$MODEL_PATH" --tp-size 4 --trust-remote-code \
         --load-format dummy --mem-fraction-static 0.8 \
         --enable-hisparse --disable-radix-cache --page-size 256 \
         --hisparse-config '{"top_k":512,"device_buffer_size":1024,"host_to_device_ratio":30,"pool_mode":"ratio"}' \
         2>&1 | tee /tmp/bg5_hisparse_gpu_index.log
     ```
   - **配置 2 — CPU Index-Offload + HiSparse 原有静态比例池（`pool_mode="ratio"`，无跨池共享）**：
     ```bash
     SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
     python3 -m sglang.launch_server \
         --model-path "$MODEL_PATH" --tp-size 4 --trust-remote-code \
         --load-format dummy --mem-fraction-static 0.8 \
         --enable-hisparse --disable-radix-cache --page-size 256 \
         --hisparse-config '{"top_k":512,"device_buffer_size":1024,"host_to_device_ratio":30,"pool_mode":"ratio"}' \
         2>&1 | tee /tmp/bg5_offload_static_ratio.log
     ```
   - **配置 3 — ScoutIndex（CPU Index-Offload + 统一固定地址 LCM 共享池 `pool_mode="shared"`）**：
     ```bash
     SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
     python3 -m sglang.launch_server \
         --model-path "$MODEL_PATH" --tp-size 4 --trust-remote-code \
         --load-format dummy --mem-fraction-static 0.8 \
         --enable-hisparse --disable-radix-cache --page-size 256 \
         --hisparse-config '{"top_k":512,"device_buffer_size":1024,"pool_mode":"shared","target_context_len":262144,"target_prompt_len":262144,"min_context_len":33792}' \
         2>&1 | tee /tmp/bg5_scoutindex_shared_lcm.log
     ```
     > **口径说明**：配置 3 的 `Memory pool end` 日志打印的 `swa_size` / `c4_size` / `c4_logical_size` 是同一片共享 LCM 物理块在各逻辑视图上的**最大虚拟地址跨度（virtual address spans）**，并非三个独立物理池容量，不可与配置 1/2 直接做比值；真实物理容量以 `HiSparse sizing ... HBM=<used>/<budget> ... blocks(full,swa,c4)=(...)` 行的 `sum(blocks)` 为准。
2. **第二步：直接由三组真实日志一键核算 Figure 7a/7b 并写回 JSON（自动校验是否被截断）**
   ```bash
   python3 benchmark/scoutindex_bg_eval/scripts/calc_bg5_pool_utilization.py \
       --model-config "$MODEL_PATH/config.json" \
       --cfg1-log /tmp/bg5_hisparse_gpu_index.log \
       --cfg2-log /tmp/bg5_offload_static_ratio.log \
       --cfg3-log /tmp/bg5_scoutindex_shared_lcm.log \
       --short-ctx 33792 --long-ctx 131072 --ultra-long-ctx 262144 \
       --update-json
   ```
   （无 GPU 时也可省略 `--cfg{1,2,3}-log`，直接传入 `--hbm-budget-gb` 与 `--layers c128,swa_total,c4` 跑同源解析模型。）

---

## 4. 一键重绘全部论文图表与生成 LaTeX 代码片段

当上述任一或全部实验完成并写入 `benchmark/scoutindex_bg_eval/data/bg_eval_results.json` 后：

1. 若所有实测数据均已替换完毕，将 `data/bg_eval_results.json` 顶部的 `"_meta": { "is_placeholder": true }` 改为 **`false`**（图表右上角的 `[PLACEHOLDER DATA]` 水印角标将自动移除）。
2. 执行绘图脚本：
   ```bash
   python3 benchmark/scoutindex_bg_eval/plot_bg_figures.py
   ```
3. 输出产物说明：
   - **`figures/*.pdf` & `figures/*.png`**：符合 ACM SIGOPS ATC 双栏排版的独立出版级矢量图与高清预览图：
     - `fig_bg0_hbm_footprint_scaling.{pdf,png}`：单请求显存开销随上下文长度（33K–256K）扩展曲线
     - `fig2_pcie_streaming_bw.{pdf,png}`：**论文 Figure 2**（对数坐标单卡 PCIe 流式带宽需求 vs. Gen4/Gen5 物理上限）
     - `fig_bg2_cudagraph_modes.{pdf,png}`：§3.2 三种 CUDA Graph 模式 TPOT 与 Host Launch Overhead 对比
     - `fig3_naive_cpu_latency.{pdf,png}`：**论文 Figure 3**（朴素 CPU 索引延迟拆解 + ScoutIndex 优化后延迟 vs. GPU 单层与跨稀疏层可掩盖窗口）
     - `fig_bg4_pred_fidelity.{pdf,png}`：§5.1 不同跨层跳数下的预测保真度三指标柱状图
     - `fig7_hbm_pool_imbalance.{pdf,png}`：**论文 Figure 7a & 7b**（静态多池显存利用率失衡 vs. 统一 LCM 共享池最大准入并发）
   - **`latex_snippets/*.tex`**：自动格式化好的 LaTeX `booktabs` 表格（`tab1_hbm_footprint.tex`、`tab2_pred_fidelity.tex`、`tab3_cpu_window_gap.tex`、`tab_bg2_cudagraph.tex`）以及与论文 `sections/*.tex` 内嵌 `pgfplots` 语法完全兼容的坐标片段（`fig2_pgfplots_coords.tex`、`fig3_pgfplots_coords.tex`、`fig7_pgfplots_coords.tex`），可直接粘贴更新论文源码！
