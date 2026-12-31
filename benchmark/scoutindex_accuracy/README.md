# ScoutIndex DeepSeek-V4 Accuracy & Background Experiment Suite (`scoutindex-accuracy`)

本目录包含 ScoutIndex 论文（DeepSeek-V4-Flash，46 层 / 21 个 C4 CSA 稀疏层，压缩比 $r=4, k=512$）的全部**背景实验（Exp 1–3）与正式 40 任务精度评测（Exp 4）**的代码、数据集准备工具、评测脚本与出版级绘图/LaTeX 生成器。

> **零 HuggingFace 依赖**：所有数据集均通过 **ModelScope（魔搭社区）**、**OpenCompass 阿里云上海 OSS 镜像** 或 **GitHub `OpenLMLab/LEval`** 获取，评测进程默认强制开启 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`，适配无 HuggingFace 外网权限的 GPU 集群。

---

## 1. 实验矩阵与论文图表映射

| 实验编号 | 脚本 | 目标与核心测量项 | 对应论文图表/章节 |
|---|---|---|---|
| **Exp 1** | `scripts/run_exp1_ahead_vs_2k.sh` | 提前一层 `top-k` ($\alpha=1$) vs 两阶段 `top-2k -> k` ($\alpha=2$) vs Exact GPU（+ 可选 `--also-test-direct-2k-attn` 直接 1024 槽 GPU 注意力）：记录**全部 21 个稀疏层**索引重合度/注意力质量召回，以及 RULER-128K + LongBench 子集端到端精度、Token Exact-Match Rate 与 Next-Token KL 散度 | §3.2、Fig. 4a/b |
| **Exp 2A** | `scripts/run_exp2_alpha_sweep.sh --cpu-only` | 纯 CPU（11 个 NUMA-local 物理核）$\alpha \in \{1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0\}$ × $B \in \{1, 8, 16, 32, 64\}$ × $L \in \{32\text{K}, 64\text{K}, 128\text{K}, 256\text{K}\}$ 延迟拆解（Stage 1 `AMX QK^T` / `AVX-512 Top-M` / `L2 Pre-Pack` + Stage 2 `Warm L2` vs `Cold Cache` 对照） | §4.1、Fig. 8a/b、Fig. 13c |
| **Exp 2B** | `scripts/run_exp2_alpha_sweep.sh --gpu-only` | 单实例零重启热切换测量 $\alpha \in \{1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0\}$ 下全部 21 层的召回率与端到端 RULER-128K 精度/KL 权衡曲线 | §3.2、Fig. 4a、Fig. 8a |
| **Exp 3** | `scripts/run_exp3_layer_sensitivity.sh` | 单实例零重启热切换，遍历全部 20 个卸载稀疏层（`csa:1..20`；`csa:0` 保持 GPU 精确）执行 **Leave-One-In** 单层高精度归因（+ 可选 `--include-loo` Leave-One-Out），按综合敏感度（$\Delta\text{Acc}, \Delta\text{KL}, \Delta\text{Overlap}$）排序并自动验证 Top-6 / Top-8 / Top-10 **Selective Gating** | §5.3、Fig. 4b、Fig. 9c、Fig. 12c |
| **Exp 4** | `scripts/run_exp4_formal_accuracy.sh` | 生产级**单主 CUDA Graph（`in_graph`）**模式，在完整 **40 项任务**（L-Eval 13 + LongBench 14 + RULER 13×{16K, 32K, 64K, 128K, 256K}）上对比 Exact GPU vs **全稀疏层高精度 ScoutIndex（$\alpha=2$, `all`）**（及 RULER 上的 Ahead-Only $\alpha=1$ 消融曲线） | §7.2 Tables 5–7、Fig. 9a/b |

---

## 2. 环境自检（Pre-Flight Check）

请在 GPU 节点（建议 8× H100 + 双路 Intel Xeon Platinum 8458P）执行以下检查：

```bash
# 1. 确认分支与依赖
git status -sb
pip install -q modelscope matplotlib numpy   # 如需中文分词更精确可额外安装: pip install jieba

# 2. 确认 AMX 与 CPU Governor（Xeon 8458P 应为 performance）
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
python3 -c '
from sglang.srt.layers.attention.dsv4.cpu_indexer import _cpu_kernel
m = _cpu_kernel(amx=True)
print("AMX reason (empty=OK):", repr(m.amx_unavailable_reason()))
print("AVX512 TopK available:", m.avx512_topk_available())
print("Two-stage ops present:", hasattr(m, "fp8_stage1_shortlist_prepack"), hasattr(m, "fp8_stage2_refine_prepacked"))
'

# 3. 设置模型路径（DeepSeek-V4-Flash 真实权重目录，禁止使用 --load-format dummy 跑精度！）
export MODEL_PATH=/path/to/DeepSeek-V4-Flash
export TP_SIZE=8          # 若仅 4 卡空闲可改为 TP_SIZE=4
export CPU_THREADS=11     # 44 物理核 / 4 GPU per socket = 11 物理核/rank
```

---

## 3. 零 HuggingFace 数据集准备

### 3.1 数据源清单（全部已核实免 HF）

| 套件 | 任务数 | 主下载源 | 备用镜像 |
|---|---|---|---|
| **LongBench** | 14 项无重叠任务（`qasper`, `multifieldqa_en`, `hotpotqa`, `2wikimqa`, `musique`, `dureader`, `multi_news`, `qmsum`, `vcsum`, `triviaqa`, `samsum`, `passage_count`, `passage_retrieval_en`, `lcc`） | ModelScope `ZhipuAI/LongBench` (`https://www.modelscope.cn/datasets/ZhipuAI/LongBench`) | OpenCompass 阿里云上海 OSS `http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/Longbench.zip` |
| **L-Eval** | 13 项开放式任务（`financial_qa`, `gov_report_summ`, `legal_contract_qa`, `meeting_summ`, `multidoc_qa`, `narrative_qa`, `natural_question`, `news_summ`, `paper_assistant`, `patent_summ`, `review_summ`, `scientific_qa`, `tv_show_summ`） | GitHub `https://github.com/OpenLMLab/LEval` (`LEval-data/Open-ended-tasks/*.jsonl`) | 本地预克隆路径 `--leval-local-dir /path/to/LEval` |
| **RULER** | 13 项标准任务 × `{16K, 32K, 64K, 128K, 256K}` | ModelScope 语料：`AI-ModelScope/Needle-in-a-Haystack-Corpus`、`modelscope/squad`（备选 `OmniData/SQuAD`）、`Melmaphother/Agent-R1-data` + `ZhipuAI/LongBench` HotpotQA | OpenCompass 上海 OSS `http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ruler.zip` |
| **扩展超长套件（可选）** | `LongBench-v2`, `LVEval`, `MRCR`, `AA-LCR`, `ruler-128k-subset` | ModelScope `ZhipuAI/LongBench-v2`, `InfiniAI/LVEval`, `AI-ModelScope/mrcr`, `evalscope/AA-LCR`, `iic/ruler-128k-subset` | 传 `--suites extra_ms` 拉取 |

### 3.2 一键拉取与校验

```bash
python3 benchmark/scoutindex_accuracy/scripts/prepare_datasets.py \
    --output-dir benchmark/scoutindex_accuracy/datasets \
    --suites longbench leval ruler \
    --ruler-lengths 16384 32768 65536 131072 262144 \
    --ruler-num-samples 50 \
    --tokenizer "$MODEL_PATH" \
    --verify
```

确认终端输出 `=== Verification PASSED ===`（LongBench `14/14`、L-Eval `13/13`、RULER 各档位 `13/13`）后即可进入实验阶段。

---

## 4. 按顺序执行四组实验

### Exp 2A（纯 CPU 微基准，无需占用 GPU，约 3 分钟）
```bash
bash benchmark/scoutindex_accuracy/scripts/run_exp2_alpha_sweep.sh --cpu-only
```
产物：`results/exp2_alpha_sweep/exp2_cpu_latency.json`（自动写入 `data/accuracy_eval_results.json` 的 `exp2_cpu_latency`）。

### Exp 1（提前一层 `top-k` vs 两阶段 `top-2k -> k` 逐层保真度与端到端对比）
```bash
MODEL_PATH="$MODEL_PATH" TP_SIZE="$TP_SIZE" \
  bash benchmark/scoutindex_accuracy/scripts/run_exp1_ahead_vs_2k.sh

# 如需额外对比「直接把 top-2k (1024) 送入 GPU FlashMLA 注意力」的消融对照：
MODEL_PATH="$MODEL_PATH" TP_SIZE="$TP_SIZE" \
  bash benchmark/scoutindex_accuracy/scripts/run_exp1_ahead_vs_2k.sh --also-test-direct-2k-attn
```
产物：`results/exp1_ahead_vs_2k/`（包含 Teacher-Forced 与 Closed-Loop 全部 21 层的 `fidelity_rank0.jsonl` 与 RULER-128K/LongBench 评测及 KL 统计）。

### Exp 2B（端到端 $\alpha \in [1.0, 4.0]$ 精度-延迟曲线，零重启热切换）
```bash
MODEL_PATH="$MODEL_PATH" TP_SIZE="$TP_SIZE" \
  bash benchmark/scoutindex_accuracy/scripts/run_exp2_alpha_sweep.sh --gpu-only
```
产物：`results/exp2_alpha_sweep/alpha_*` 与 `fidelity_alpha_sweep/fidelity_rank0.jsonl`。

### Exp 3（全部 20 个卸载稀疏层单层高精度归因 + 自动 Selective Gating 验证，零重启）
```bash
# 默认运行完整 20 层 Leave-One-In + Top-6/8/10 Selective Gating 验证（全程仅启一次服务）：
MODEL_PATH="$MODEL_PATH" TP_SIZE="$TP_SIZE" \
  bash benchmark/scoutindex_accuracy/scripts/run_exp3_layer_sensitivity.sh

# 如需额外补跑 20 层 Leave-One-Out 交叉验证：
MODEL_PATH="$MODEL_PATH" TP_SIZE="$TP_SIZE" \
  bash benchmark/scoutindex_accuracy/scripts/run_exp3_layer_sensitivity.sh --include-loo
```
产物：
- `results/exp3_layer_sensitivity/sensitivity_ranking.json`（含按综合敏感度排序的 20 层归因表与推荐的 `SGLANG_DSV4_C4_REFINE_LAYERS` 字符串）
- `results/exp3_layer_sensitivity/selective/selective_top{6,8,10}/summary.json`

### Exp 4（正式 40 任务全稀疏层高精度评测，生产级 `in_graph` 单主图模式）
```bash
MODEL_PATH="$MODEL_PATH" TP_SIZE="$TP_SIZE" \
  bash benchmark/scoutindex_accuracy/scripts/run_exp4_formal_accuracy.sh
```
> **断点续跑**：所有脚本均默认开启 `--resume`，中途中断后直接重跑同一命令会自动跳过已完成的样本；如需复用已跑完的 Exact GPU 基线，可传 `--skip-exact`。

---

## 5. 生成论文图表与 LaTeX 表格

任意实验完成后均可运行绘图器，实时输出 300 DPI PDF/PNG 图表与可直接粘贴进论文的 `booktabs` LaTeX 表格及 `pgfplots` 坐标：

```bash
python3 benchmark/scoutindex_accuracy/scripts/plot_accuracy_figures.py \
    --input-json benchmark/scoutindex_accuracy/data/accuracy_eval_results.json \
    --output-dir benchmark/scoutindex_accuracy/figures \
    --latex-dir benchmark/scoutindex_accuracy/latex_snippets
```

---

## 6. 新增运行期环境变量与热切换协议参考

| 环境变量 | 类型 / 默认值 | 说明 |
|---|---|---|
| `SGLANG_DSV4_C4_REFINE_ALPHA` | `float` (`1.0`) | 两阶段扩展倍率 $\alpha$。Stage 1 选出 $M=\lceil\alpha k\rceil$ 并预打包至 L2，Stage 2 用精确 $(Q, w)$ 重排回 $k$。`1.0` 时走原始单阶段零开销路径。 |
| `SGLANG_DSV4_C4_REFINE_LAYERS` | `str` (`"all"`) | 启用两阶段精排的卸载稀疏层集合：`"all"`、`"none"`、1-based CSA 序号如 `"csa:1,2,9,10,19,20"` 或原始模型层号如 `"3,5,19"`（`csa:0` 始终精确）。 |
| `SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR` | `str` (`None`) | 开启后（Eager 模式），仅由 Rank 0 在每采样步将全部 21 个稀疏层的 `q_cos_sim`、多 $\alpha$ `shortlist_recall`、`score_mass_recall` 及真实 AMX `actual_topk_overlap` 写入 `<dir>/fidelity_rank0.jsonl`。 |
| `SGLANG_DEBUG_C4_INDEX_FIDELITY_EVERY` | `int` (`16`) | 保真度采样步频（每 N 个 decode 步记录一次全 21 层指标）。 |
| `SGLANG_DEBUG_C4_INDEX_FIDELITY_ALPHAS` | `tuple` (`1.0,1.25,1.5,2.0,2.5,3.0,4.0`) | 在每个采样步同时计算的 $\alpha$ 网格（一次前向同时出多 $\alpha$ 召回率）。 |
| `SGLANG_DEBUG_C4_REFINE_CONTROL_FILE` | `str` (`None`) | Eager 模式热切换 JSON 控制文件路径（按 `mtime` 缓存，在每个 decode 步首层检查一次）：`{"mode":"exact"|"ahead"|"refine","alpha":2.0,"refine_layers":"csa:5","tag":"loi_csa_5","fidelity_every":4}`。 |

---

## 7. 常见问题排查（Troubleshooting）

1. **为什么 Exp 1–3 要加 `--disable-cuda-graph`，而 Exp 4 使用 `--cuda-graph-bs ...`？**
   - Exp 1–3 需要逐层拦截 Python 侧的 `(q_exact, q_pred)` 计算全 21 层余弦相似度与多 $\alpha$ 召回率，并在 Exp 2B/3 中热切换单层精排配置；CUDA Graph 回放期不经过 Python。Exp 4 则是正式生产模式，双阶段精确重排完全通过双缓存行映射邮箱（`kQReadyIdx` → `kStage1DoneIdx` → `kRefineQReadyIdx` → `kTopkReadyIdx`）封装在单个主 CUDA Graph 内运行。
2. **如果 `EXP4` 256K 上下文出现显存紧张怎么调？**
   - 降低并发与捕获桶：`EXP4_CONCURRENCY=4 EXP4_CUDA_GRAPH_BS="1 2 4 8" MEM_FRACTION_STATIC=0.85 bash ...`
3. **验证 C++ 两阶段算子数值正确性（CPU 单元测试）**：
   ```bash
   python3 -m pytest benchmark/scoutindex_accuracy/tests/test_c4_two_stage_refinement.py -v
   ```
