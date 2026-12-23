# 阶段 G 同批量 TPOT 对照

本轮先判断 ScoutIndex 在原版能稳定运行的实际 Decode BS 上是否多花时间。只在出现差距的档位继续检查 P3-4 的 CPU 评分启动与 P3-5 的结果交接。两组均使用单个 TP4 Decode 服务、fake Prefill 和实际 HiSparse 换入。不会启动 Prefill 或 Router。

| 组 | 服务端提交 | 配置 |
|---|---|---|
| orig | `36ab1bb121` | 原版 HiSparse，C4 Index Key 在 GPU，沿用原版分配策略 |
| scout | `f233fde997` | P1 全开，关闭所有 C4 KV 预取，首个 CSA 走 GPU，后续 20 层由 CPU 评分，20 线程每 rank，shared pool |

两版使用同一套服务端 CLI。原版会把陌生的 shared 容量字段留在 extra config 中，没有 ScoutIndex 的共享池实现。两版的图后端、缓存分配、索引来源和调度可能不同。因此这里测量的是完整实现差距，不能把差值直接归因于 AMX 评分。保留两版各自的正常 GPU 计算路径，不改 Attention Kernel、MoE 精度和多流开关。

## 执行

在 `scoutindex-amx-diagnostics` 分支的仓库根目录执行。脚本复用 `benchmark/kernels/scoutindex_p1_g.py` 和 `analyze_c4_timing.py`。需要 Python 3.10 以上、Git、tar 和下游运行阶段 G 的原有依赖。

先检查本机提交和统计插入位置。此命令不使用 GPU。

```bash
export MATCH="$PWD/benchmark/kernels/scoutindex_g_diagnostics/scoutindex_g_match.py"
export LAB="${LAB:-$HOME/scoutindex-runs}"
python "$MATCH" check
```

如果浅克隆没有原版提交，可为 `check` 和 `run` 增加 `--orig-repo /path/to/scoutindex-base`，该仓库需要包含原版提交。脚本用 `git archive` 读取指定版本，在临时目录给两版加入同口径的主机端统计，不修改检出的源码或分支。临时目录需有约 0.5 GB 空间。

在同一个 gpuq 四卡作业内执行主测。使用现有的 `MODEL_PATH`，保留 gpuq 设置的 `CUDA_VISIBLE_DEVICES` 和顺序。默认 `0,0,1,1` 是各本地 rank 的 NUMA 节点，按实际拓扑调整。使用新的输出目录，建议选本地盘，减少逐步日志写入抖动。

```bash
: "${MODEL_PATH:?需要设置模型路径}"
python "$MATCH" run \
  --model "$MODEL_PATH" --bs 64 96 --node-map 0,0,1,1 \
  --out "$LAB/g-match"
```

加 `--dry-run` 可在分配到四张卡后检查启动计划，不加载模型。默认按 orig、scout 顺序各启动一次，每版两个档位各三轮，共 12 轮。若只筛查 96 档，使用 `--bs 96`，共 6 轮。每档固定 32768 输入、512 输出、共享前缀 32512、Top-K 512、设备热缓存 1024、cap 290，匹配客户端 seed、每行请求 ID、服务端随机种子。不同 BS 列表会生成不同 seed 序列，不跨目录配对。

## 主测判读

| 输出 | 用途 |
|---|---|
| `summary.csv` | 每档合格对数、客户端 TPOT 均值和 p95、稳定步时、各项配对差中位数 |
| `paired.csv` | 每对 seed 的 TPOT、实测 BS、图批量、图后端、稳定步数、吞吐与差值 |
| `{orig,scout}/trials.csv` | 各轮 TTFT、TPOT、完整波次吞吐、队列、稳定窗口等 |
| `{orig,scout}/plan.json`、`D.log` | 命令、开关、日志。临时服务端路径在结束后自动清理 |

时间差均为 ScoutIndex 减原版，正值表示 ScoutIndex 更慢。吞吐差为正表示 ScoutIndex 更快。每个指标先按同 seed 配对相减，再对三轮取中位数。

- 每轮校验完成数、输入输出总 token、一次预热和全量准入。去掉前后各 32 步，在全部准入后找到实际 BS 恰好等于目标、连续发批且等待、预分配、传输、回退队列都为空的最长窗口。至少 129 次发批提供 128 个时间间隔。
- 校验稳定窗口内每次图回放的原始 BS 和图批量。两边图批量必须一致。窗口不足、图回放缺失或图批量不匹配会标记不合格，不能用于相同 BS 下的比较。
- 客户端 TPOT 按请求统计，覆盖整轮生成。稳定步时取调度端相邻发批间隔，同时计算各自窗口居中的 128 个间隔。检查 `at_target_pct`、`quiet_n` 和 TPOT p95，避免把批量爬升、收尾及长尾影响解释为评分耗时。
- `incomplete` 表示不足三对。若原版 96 档跑不满，可改测 80 或更低的共同档位。只在两版都合格时讨论时延差，较高档位单独报告容量。
- `check_handoff` 表示至少两对同时出现 TPOT 均值、最长窗口步时及居中步时增加。这个规则用于筛查，三轮不能证明统计显著性。差值很小、方向不稳定或 p95 与均值相反时，优先在新目录以相同 BS 列表加 `--reverse` 交换启动顺序复核。
- `check_wave_or_noise` 表示客户端均值变慢，稳定步时未同向确认。先看波次内 BS 分布、准入和尾部。若为 `no_consistent_mean_gap`，先停止围绕平均 TPOT 的改动，另查是否存在 p95 退化。

## 需要反序复核时

沿用主测配置和 BS 顺序，在新的输出目录交换两版的启动顺序。

```bash
python "$MATCH" run --model "$MODEL_PATH" --bs 64 96 --node-map 0,0,1,1 \
  --reverse --out "$LAB/g-match-rev"
```

## 有差距再诊断

在 gpuq 的四卡作业内运行。最好沿用主测的同一卡组及 NUMA 拓扑。

```bash
python "$MATCH" diagnose "$LAB/g-match" --out "$LAB/g-match-diag"
```

只为 `check_handoff` 档位启动 ScoutIndex，每档三轮，保留主测对应 seed。没有合格差距时不启动服务。使用 `--trace layers`、间隔 17，关闭全模型计时，跳过前 3 个完整 TP 采样组，按模型 forward ID 匹配稳定窗口，要求至少 5 个完整样本。诊断另有计时开销，禁止用诊断耗时直接减主测结果。

- `handoff_summary.csv` 输出各档位的三轮 p50、p95 中位数。每个 case 的 `handoff.csv` 保留每个 forward、每层的跨 rank 最小值、最大值。`ranks.csv` 保留各 rank 的 Q 传输、CPU 评分、Top-K、服务时间、等待及交接。
- **P3-4** 看 `sum_layer_max_gap_ms` 和 `d2h_wait_ms`，结合逐层 `q_to_consumer_ms`、`service_ms`、评分速度和最慢 rank。若消费时频繁等不到 Top-K，优先检查预测 Q 能否更早交给 CPU、是否单 rank 长尾。CPU 等 Q 的 `q_wait_ms` 与 GPU 等结果的 `gap_ms` 方向相反。
- **P3-5** 看 Tail Merge、TP Gather、Swap。某个 rank 的 gather 较长可能在等迟到的其他 rank，检查同一步同层各 rank 的 `gap_ms` 与 gather 差异。原版也做最终换入，不能把全部 Swap 计为新增成本。不能相加各阶段的跨 rank 最大值，亦不能把整个 CPU 服务时间计入 TPOT。
- 若上述两类证据均不足，保持代码不变。fake Prefill 缺少真实提示词 KV，不用本轮结果判断输出质量，也不据此推断真实 PD 吞吐。

已有结果可离线复算。

```bash
python "$MATCH" report "$LAB/g-match"
python "$MATCH" report "$LAB/g-match-diag"
```

完成正序、反序和逐层实验后，可按[窗口诊断说明](README.md)复算已有记录或使用两版共同的时间戳比较 CSA 准备区间。
