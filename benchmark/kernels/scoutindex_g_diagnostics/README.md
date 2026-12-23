# 阶段 G 同批量诊断复核

当前优先查 BS 96。三组 seed 在正反序都出现 ScoutIndex 较慢，TPOT 均值的配对差为 +3.0242 ms，稳定步时为 +2.8993 ms，居中 128 步为 +2.7460 ms。BS 64 的顺序波动更大，保留作复核。

本目录的脚本先用已有记录分辨 CPU 同步等待和 GPU 流上真正经过的区间，再按需用原版与 ScoutIndex 的共同起止点定位慢在何处。测试范围为阶段 G、单台 TP4 Decode、fake Prefill。沿用 P1、每 rank 20 线程、NUMA 映射 0,0,1,1、关闭 KV 预取。所有插桩都在临时源码快照中完成。脚本不启动 Prefill 服务，不启用双路评分。

## 运行入口

在 `scoutindex-amx-diagnostics` 分支的仓库根目录执行。需要 Python 3.10 以上。将 `LAB` 指向已有结果的父目录，或指定新的实验目录。输出子目录应当尚不存在。

```bash
export DIAG_DIR="$PWD/benchmark/kernels/scoutindex_g_diagnostics"
export WIN="$DIAG_DIR/scoutindex_g_window.py"
export LAB="${LAB:-$HOME/scoutindex-runs}"
```

- 已有 `g-match-offline/ranks.csv` 时，直接运行第 1 节的 `audit`。
- 已有正序、反序和逐层结果时，先用第 1 节的离线脚本生成六张 CSV。
- 已有窗口诊断目录时，直接按第 3 节复算 `other_ms` 和 B 点裁剪量，无需重新启动服务。
- 已确认差额主要落在 `edges_ms` 时，直接跑第 4 节的 `--edges`。原始日志缺少首尾时间戳，无法离线分开图头、图尾和回放间隔。
- 已有 `--edges` 结果时，按第 4.3 节复核逐 seed 差值和上一步到本步的 TP4 时间分布。全程离线。
- 只想测量两版的 CSA 准备时间时，直接进入第 2 节。该实验可以独立运行。
- 若要重新建立无窗口插桩的基线，见[同批量 TPOT 对照](scoutindex_g_match.md)。

## 1. 复算旧数据，不占 GPU

已有六张 CSV 可跳过这一步。离线脚本默认读取 `$LAB` 下的 `g-match`、`g-match-rev`、`g-match-diag`。各组分布在不同目录时，分别通过 `--main`、`--reverse`、`--diag` 指定实际路径。

```bash
python "$DIAG_DIR/scoutindex_g_offline.py" "$LAB" --out "$LAB/g-match-offline"
```

输出包括 `by_seed.csv`、`orders.csv`、`diag_by_seed.csv`、`diagnostic.csv`、`steps.csv` 和 `ranks.csv`。复核主机等待和各 rank 的 Gather 耗时需要保留逐层实验的原始回放。

```bash
python "$WIN" audit "$LAB/g-match-offline" \
  --diag "$LAB/g-match-diag" \
  --out "$LAB/g-window-audit"
```

若只有包含 `metadata_wait_ms`、`prepare_ms` 和 `prepare_gap_ms` 的 `g-match-offline/ranks.csv`，去掉 `--diag` 可单独核查主机等待。脚本只读输入目录。

- `aligned.csv` 按同一 BS、seed、forward、rank 计算。主机从调用当前流同步到返回得到 W，CUDA 事件从 prepare_start 到 ready 得到 G。ready 在主机同步返回后才入队。在两种计时器对真实时长的读数误差可忽略的条件下，W 中落在 GPU 开始 prepare 之前的时长至少约为 `max(0, W-G)`。脚本按记录计算这个保守下界 `before_start_lower_ms`。其中可能有 GPU 此前已排队的工作、CPU 唤醒延迟等，无法直接折算为步时收益。不要用两个总体 p50 相减来替代逐记录计算。
- `by_seed.csv` 先取同一步 TP4 的中位数，再取逐步 p50 和 p95。终端最后汇总各 seed 的 p50 中位数。
- `gather_steps.csv` 使用原始稳定窗口中每个 forward 的 20 层 × 4 个 rank。先对每个 rank 求区间和，再在同层对四个 rank 求极差，最后将 20 层的极差相加。`gather_range_ms` 仅含 Gather，`merge_gather_range_ms` 含 Tail Merge 与 Gather，`path_range_ms` 再计入 d2h_wait 和 gap。若后两者比第一项明显小，说明部分时长差在相邻区间相互抵消。极差不能当作纯等待。
- `merge_offset_ms` 对每层取 Gather 最短者的 Tail Merge 减去 Gather 最长者的 Tail Merge，再把差值求和。`opposite_layers` 统计该差为正的层数。`paired_layers` 给出两端都无并列的可比层数。
- `gather_rank.csv` 分 seed 和 rank 统计最长、最短 Gather 以及最大 CPU service、最大 gap 的归属。并列极值跳过。比较 `slow_cpu_and_min_gather`、`slow_cpu_and_max_gather` 时同时看 `max_service` 的分母。时长不能恢复各卡绝对到达时刻，也不能证明谁阻塞了其他 rank。

旧数据的局限是只有 ScoutIndex 的细分计时，缺少原版同一执行窗口。旧版 `gap_ms` 测 CTA 0 的 ready 检查段，采样时 Tail Merge 还会增加完成计数。它们不覆盖全部交接工作。

## 2. 需要定位两版差额时，只跑一个 BS

本节要求下游原有阶段 G 的 NVIDIA CUDA、Triton、AMX 环境。先在仓库根目录导出运行入口中的三个变量。窗口驱动会复用同目录的 `scoutindex_g_match.py`，将 `g_window_probe.py` 复制到两个版本的临时快照中。

```bash
python "$WIN" check
python "$DIAG_DIR/test_window.py" -v
```

`check` 从 Git 对象库读取原版 `36ab1bb121` 与 ScoutIndex `f233fde997`，用临时快照校验插入位置及 Python 语法。若原版提交在另一仓库，给 check 和 run 增加 `--orig-repo /path/to/orig`。测试用合成数据，均不需要 GPU。

在同一个 gpuq 分配的四卡作业内执行。保持调度器给出的 CUDA_VISIBLE_DEVICES 及顺序，不设置 D_GPUS。按实际拓扑调整 NUMA 映射。服务依次启动，每组各跑三个 seed。输出目录需为新目录。

```bash
: "${MODEL_PATH:?需要模型路径}"
: "${CUDA_VISIBLE_DEVICES:?请在 gpuq 的 TP4 作业内执行}"
OUT="$LAB/g-window-96-$(date +%Y%m%d-%H%M%S)"
python "$WIN" run --model "$MODEL_PATH" --bs 96 --node-map 0,0,1,1 --out "$OUT" --dry-run
python "$WIN" run --model "$MODEL_PATH" --bs 96 --node-map 0,0,1,1 --out "$OUT"
```

可用 `python "$WIN" report "$OUT"` 从原始文件复算。默认只测 BS 96，保留上轮 seed 11001、11003、11005，输入 32768、输出 512、共享前缀 32512、cap 290、Top-K 512、热缓存 1024。按 seed 和请求行固定 RID。单轮要求完成数与长度一致，实际 BS 达标、准入结束、无排队、图批量一致，稳定窗口至少含 128 个发批间隔。每 17 个 model forward 采一次，取稳定窗口内完整 TP4 样本，每轮至少 5 组，查看 `eligible` 和 `complete` 判断缺失。每版的 forward ID 单独与各自稳定窗口对齐，两版之间只按 seed 配对。

若需要单独核对低批量或启动顺序，可使用 `--bs 64` 或 `--reverse`，分别使用独立的新目录。BS 64 对应 seed 11000、11002、11004。更换 BS 同时改变工作量，无法单独测出多流的作用。请勿强制让开启 CPU offload 的 ScoutIndex 直接使用 Full Graph。

## 3. 用同一回放的时间判断优先级

已有 `b6e5d22e85` 生成的窗口诊断目录时，在仓库根目录运行以下命令。将 `OUT` 设为包含 `config.json`、`orig` 和 `scout` 的原始目录。复算会刷新派生的表格和各波次的 `summary.json`，保留原始日志。仅有汇总 CSV 时无法重建相邻层时间戳。

```bash
: "${OUT:?请指定已有窗口诊断目录}"
python benchmark/kernels/scoutindex_g_diagnostics/scoutindex_g_window.py report "$OUT"
```

`summary.csv` 和 `paired.csv` 的差值均为 ScoutIndex 减原版，单位 ms。正数表示 ScoutIndex 较慢。`trials.csv` 另含每轮 TP 均值的逐步 p50、p95，`ranks.csv` 保存单步单 rank，`layers.csv` 保存单层的窗口。`paired.csv` 的时间列为同 seed 两版的差值，配对数为 3。

先检查 `orig_route`、`scout_route`。它们标识 Attention 准备阶段采用的流调度方式。原版多流时使用旁流执行 Indexer，单流时在主流依次执行 Indexer 和 Core Compressor。ScoutIndex 的 CPU Decode 多流路径在 KV 与压缩流汇合后才在主流调用 Indexer。两版即使都是 multi，Indexer 的调度也可能不同。

第一层分解使用同一 rank、同一次回放的值，每个 seed 对完整样本和 rank 等权取均值。跨 seed 只有 `delta_mean` 的下列互斥项保持可加性。用 `delta_median` 和逐 seed 结果复查方向。

```text
graph_ms = callback_ms + first_ms + later_ms + other_ms
```

| 指标 | 判断方法 |
|---|---|
| graph_ms | 两版都用回放前后 CUDA 事件。先确认诊断下稳定步时与图耗时仍有相同方向的差距。 |
| callback_ms | ScoutIndex 单个 eager 回调前后 CUDA 事件，覆盖元数据准备到 kick 返回。原版 Full 没有该回调。这里不含下一段提交之后的时间，也不能代表更换图后端的全部影响。 |
| to_copy_ms / after_copy_ms / kick_ms | 回调入口到元数据复制后标记、该标记到 ready、ready 到回调退出。含主机提交造成的空档，非纯带宽或纯 CPU 算时。host_wait_ms 单列，禁止相加。 |
| first_ms | 两版首个 CSA 准备窗口。ScoutIndex 此层仍用 GPU 评分，也负责下一层预测。 |
| later_ms | 两版后续 20 个 CSA 的准备窗口总时间。从主流开始准备 Q/KV 到索引与换入完成并汇合，两版边界相同。 |
| other_ms | 回放总时长减上述互斥区间。包含其余层、Attention、MLP、图段衔接及计时差异。只用来判断差距是否主要在考察范围之外。 |

### 3.1 分解准备窗口以外的时间

每个 rank 都有 21 个 CSA 准备窗口。A 表示进入准备路径，F 表示准备完成。按同一次回放、同一 GPU 的原始时间戳取差，保留 20 对相邻 CSA。汇总有以下两个关系。

```text
other_ms = between_csa_ms + edges_ms
csa_finish_interval_ms = between_csa_ms + later_ms
```

- `between_csa_ms` 为每个 F 到下一个 A 的耗时之和，包含当前 CSA 后续的 Attention、MLP、中间层、通信和其他衔接工作。CPU 评分也可能与这些工作重叠。
- `edges_ms` 用图总时间减去回调和首个 A 到最后一个 F 的时长，保留符号。首尾合在一起，包含首个 CSA 之前和最后一个 CSA 之后的其余工作，以及 CUDA Event 与 globaltimer 的计时误差。现有时间戳无法将首尾各自拆开。
- `csa_finish_interval_ms` 为首个 F 到最后一个 F 的时间。若两个 CSA 之间的时间增加，同时后一个窗口缩短，检查 F 到 F 的净变化，避免只按其中一项归因。
- `intervals.csv` 按相邻层、指标列出各 seed 的配对差和汇总。每一对的 `window_ms` 属于后一个 CSA。先看差异是否集中在少数区间，再看各 seed 方向是否一致。同一指标的 20 个 `delta_mean` 可加，不能把 20 个配对中位数相加充当整体中位数。

另查 `matched_gpu_period_ms` 和 `matched_dispatch_period_ms`。两者选取稳定窗口中首尾两个完整 TP4 采样批次，分母使用这两个批次之间实际的发批间隔数 `period_intervals`。前者先在各 GPU 内计算两个首层 A 的时间差，再取四卡平均。后者用相同批次的调度发批时间戳。两者都含中间未采样的步骤。`graph_ms` 只统计被采样的单次回放。不能把以上两种周期与 `graph_ms` 的差值直接当作图外等待或插桩开销。

### 3.2 核查 B 点是否裁剪了交接区间

优先比较完整 `later_ms`。下面的分解描述相同版本的主流区间。

```text
later_ms = front_ms + to_select_ms + select_exposed_ms + swap_exposed_ms + join_ms
```

多流时 B 在 Q 计算和 KV、压缩流汇合后。单流时 B 在调用 Indexer 之前，Core Compressor 仍在后面。Indexer 所在流的 C 在原版开始算分前或 ScoutIndex 进入消费路径前，D、E 在实际换入前后。同一 GPU 使用 globaltimer。先取 A 到 B 为 front，其余各段用 B、max(B,C)、max(B,D)、max(B,E)、F 的相邻差计算，保证 B 之前的旁流工作不会再算一遍。

- `to_select_ms` 是 B 之后、进入评分或消费路径之前的区间，包含可能的下一层 Q 预测提交和 Index Key 写入。
- `select_exposed_ms` 在 ScoutIndex 包含消费端等待、Tail Merge 和 Gather 在 B 之后的部分。在原版包含对应 GPU 评分和 Top-K 在 B 之后的部分。`swap_exposed_ms` 为换入在 B 之后的部分。`join_ms` 还包含末尾的剩余准备与汇合。
- `select_span_ms`、`swap_span_ms` 是未按 B 裁剪的完整区间，`select_swap_span_ms` 为 C 到 E。`select_clipped_ms`、`swap_clipped_ms` 分别统计两个区间中落在 B 之前的时间。查看 `summary.csv` 的 `orig_mean` 和 `scout_mean` 两列。只有核对两边各自的绝对值，才能区分都没有裁剪和裁剪量相同。
- 若两边的裁剪量都为零，`exposed` 等于对应的 `span`。此时可比较所测区间的耗时，仍应区分原版 GPU 算分与 ScoutIndex 消费 CPU 结果的不同工作内容。不同路线的 `join_ms` 也可能包含不同工作。fake Prefill 不提供真实的提示词 KV，相同 seed 和请求 ID 不能保证两版 Top-K、缓存命中和换入量相同。
- `window_except_swap_ms` 在每层取 A 到 D 加 E 到 F，汇总后等于 `later_ms - swap_span_ms`。用 `paired.csv` 核查逐 seed 的窗口快慢是否依赖换入时间差。这个数同时排除了 D 到 E 内的其他并行工作，无法预测关闭换入或两版换入量相同时的实际步时。
- 若两版 later_ms 差值稳定为正，且两版均走多流、增量集中在 select_exposed_ms / swap_exposed_ms，优先评估 P3-5 能否让结果交接早于主流汇合。若增量集中在 to_select_ms，先查预测 Q 的提交顺序和写入依赖。单凭 CPU 的 q_wait_ms 大不能启动 P3-4 改造。
- 若增量主要在 callback_ms，按三个子段确认机会。若主要在 other_ms，现有证据无法归责给 P3-4 或 P3-5。保持生产逻辑，避免用牺牲容量或省略正确性检查来换取表面收益。

## 4. 用连续 128 步分开图头、图尾和回放间隔

BS 96 现有窗口诊断的三个 seed 均值差为 `callback_ms +0.3813`、首个 A 到最后 F 合计 `−0.6682`、`edges_ms +2.6085`，相加为采样回放差 `+2.3216 ms`。其中 `edges_ms` 是混用两类计时器得到的首尾残差。整段 GPU 周期差 `+4.3784 ms` 包括未采样步骤。二者相差的 2.0568 ms 不能直接归到图外，也不能用来补算 CPU 阻塞。以下实验让每个分项都来自同一批连续回放、同一 GPU 的 globaltimer。

在仓库根目录运行。前两行检查不占 GPU。测量沿用第 2 节配置，使用同一次 gpuq 的四卡分配，保留卡序，不手动指定任何卡号。只启动 Decode，原版与 ScoutIndex 各三个 seed，共六轮。无需重跑原来的窗口或 layers 组。

```bash
WIN=benchmark/kernels/scoutindex_g_diagnostics/scoutindex_g_window.py
python "$WIN" check --edges
python benchmark/kernels/scoutindex_g_diagnostics/test_window.py -v

: "${MODEL_PATH:?需要模型路径}"
: "${CUDA_VISIBLE_DEVICES:?请在 gpuq 的 TP4 作业内执行}"
OUT="${LAB:-$HOME/scoutindex-runs}/g-edges-96-$(date +%Y%m%d-%H%M%S)"
python "$WIN" run --edges --model "$MODEL_PATH" --bs 96 --node-map 0,0,1,1 --out "$OUT" --dry-run
python "$WIN" run --edges --model "$MODEL_PATH" --bs 96 --node-map 0,0,1,1 --out "$OUT"
```

运行结束自动生成表格。复算用 `python "$WIN" report "$OUT"`，脚本根据 `config.json` 区分两种格式。每轮取稳定窗口居中的 129 个连续 forward，产生 128 个相邻间隔。必须四个 rank 记录齐全，图后端、断点数和回调顺序符合预期，时间戳有效且有序。先在每个 rank 内做整数时间差，再取 TP4 均值，按步、seed 求均值。对比量均为 ScoutIndex 减原版。

### 4.1 先看整步，再定位差额

先看 `summary.csv` 的 `matched_gpu_period_ms` 和 `matched_dispatch_period_ms`，后者等于同一段的 `diagnostic_center_step_ms`。前者从本步回放前到下步回放前，后者从调度发批到下次发批。两者均值接近说明周期相符，不能据此区分 GPU 运算和等待。若差距方向和无标记主测不一致，先排查运行波动和插桩干扰。

```text
matched_gpu_period_ms = replay_ms + between_replays_ms
replay_ms = head_ms + callback_ms + csa_span_ms + tail_ms
edges_ms = head_ms + tail_ms
head_ms = entry_ms + metadata_ms + to_callback_ms + resume_ms + pre_csa_ms
tail_ms = post_csa_ms + logits_ms + graph_tail_ms + return_ms
between_replays_ms = post_to_load_ms + next_load_ms
```

| 区间 | 设备主流上的起止点与判断 |
|---|---|
| `entry_ms` | 回放前到图内首标记，含图提交和排队影响。 |
| `metadata_ms` | 图首到模型调用前，扣除第一段图末到第二段图首的时间。含捕获钩子与元数据准备。 |
| `to_callback_ms`、`callback_ms`、`resume_ms` | 从第一段图末到进入回调、回调内、回调结束到第二段图首。原版无断点，三项按 0 计。若增量集中于此，优先核查元数据交接、主机唤醒和第二段提交。 |
| `pre_csa_ms` | 模型调用前到 L2 的 A，含输入、前两层和 L2 前段。若这段增长，检查 TP 到达差异，不能直接归到 CPU 评分。 |
| `csa_span_ms` | L2 的 A 到 L42 的 F，覆盖准备窗口及其间所有工作。只用首尾两层的分支标记核对路线。 |
| `post_csa_ms` | L42 的 F 到 logits 处理前，含最后一层的 Attention、MLP 和末端处理。 |
| `logits_ms`、`graph_tail_ms`、`return_ms` | logits 处理、处理结束到图尾标记、图尾标记到回放返回后的设备标记。 |
| `post_to_load_ms`、`next_load_ms` | 本轮回放后到下轮准备输入前、再到下轮回放前。含输出处理、采样、调度、输入装载及可能的空闲。若增量集中于此，优先查两次提交之间的 CPU 与 GPU 协同。 |

### 4.2 核对稳定性和主机侧证据

- `paired.csv` 含三个 seed 的差值，每行两版的 `orig_n`、`scout_n` 均应为 128。重点核对五项互斥区间的方向是否一致。只有同口径均值可相加。原窗口使用 CUDA Event 测量回放，新模式使用设备标记，不能跨实验相减估收益。
- `trials.csv` 给出每轮均值和逐步 p50、p95。`steps.csv` 为 6 × 128 行，`ranks.csv` 为 6 × 128 × 4 行。若均值受个别尖峰影响，按 seed、forward 和 rank 回查。新模式不生成逐层表。
- 主机的 `host_wait_ms` 是元数据同步等待，包含在 `host_replay_ms` 内。`host_between_ms` 为主机上本次回放调用结束至下次调用前的时间。单机 TP4 的 `host_begin_spread_ms` 和 `host_end_spread_ms` 分别表示四个进程提交前和调用返回后的主机时间戳极差。主机指标只能辅助定位，不能加到设备周期上，也不能据此判定某个 rank 阻塞了其他卡。
- 每 8 个目标批次异步复制一块记录，后续轮询已完成事件再写日志，无新增 GPU 同步。`log_io` 标记本步回放后提交复制或下步装载前写日志，`log_ranks` 统计该间隔涉及的 rank 数。可按此检查回放间隔尖峰与日志是否相关。未落盘的尾块不会用于插值。

### 4.3 已有首尾记录时，先离线检查 TP 到达差异

在诊断分支的仓库根目录执行。将 `OUT` 设为第 4 节运行完成的目录，直接使用原始文件，保留完整数值精度。此命令只读输入，输出目录应当尚不存在。不需要 GPU、模型、服务或 PyTorch。

```bash
: "${OUT:?请指定已有的 --edges 输出目录}"
DIAG_DIR=benchmark/kernels/scoutindex_g_diagnostics
python "$DIAG_DIR/scoutindex_g_edge_audit.py" "$OUT" --out "${OUT%/}-audit"
```

只有 `ranks.csv`、`steps.csv`、`trials.csv`、`paired.csv` 和 `summary.csv` 时，可加 `--csv-only`。原始记录齐全时保留默认模式，额外核查 ScoutIndex 主机时钟。脱敏或拷贝后请保留同一轮的五张原始 CSV，避免使用手工整理或截断精度的表格。

**先核对数字。** 脚本从每轮 128 × 4 条 rank 记录逐步重算设备时长，检查各段闭合、TP4 完整性、连续 forward、逐 seed 差值及汇总均值和中位数。遇到不一致会报出字段和复算值。确认五张表属于同一次运行后，如需刷新派生表，保留原始目录副本再使用第 4 节的 `report`。`verified.csv` 同一行给出每个 seed 的差值及汇总，建议直接引用该表。

**再对齐相邻两步。** `between_replays_ms[i-1]` 从上一步回放后到本步回放前。`pre_csa_ms[i]` 在本步模型入口之后。不能把同一行的两项用于判断本步是否因上一步晚到而等待。每轮 128 条记录可组成 127 对，脚本在同一卡内计算下列时长。

```text
before_model[i] = between_replays[i-1] + head[i] - pre_csa[i] + callback[i]
through_a2[i]   = before_model[i] + pre_csa[i]
pre_ms          = pre_min_ms + pre_above_min_ms
```

最后一式在每步四卡上取均值、最小值和两者之差，再对步骤取均值。只在 127 对内检查这条恒等式，和 128 步的整轮统计分开读。最小值也可能含等待。

| 输出 | 用途 |
|---|---|
| `arrival.csv` | 比较两版每个 seed 的 `pre_min_ms`、`pre_above_min_ms` 以及从前一步回放结束到本步模型入口、A2 的四卡时长极差。 |
| `runs.csv` | 每版每 seed 的绝对值。`same_rank / unique_extremes` 表示前段最长与 pre 最短落在同一 rank 的比例，两端任一并列则跳过。检查 `host_begin_spread_ms`、`host_end_spread_ms` 辅助判断主机提交差异。 |
| `boundaries.csv` | 逐对列出 forward、前一间隔的日志标记及各指标。可改用上一步 F42 为起点，比较 `f42_to_model_range_ms` 和 `f42_to_a2_range_ms`，检查结论是否依赖起点。 |
| `by_rank.csv`、`by_log.csv` | 分 rank 检查上一步输出处理、本步装载、主机等待。按前一间隔是否有探针复制或写日志分组。该标签不含调度器原有的日志写入，不能据此排除全部插桩干扰。 |
| `scout_bounds.csv` | 有原始 ScoutIndex 回放时，估算每步四卡到达模型入口、A2 的时间极差范围，再对 128 步取均值。 |

若 `pre` 增量主要在 `pre_above_min_ms`，同时 `through_a2_range_ms` 比 `before_model_range_ms` 明显小、前段长的 rank 经常在 pre 用时短，优先排查各 rank 到达不齐。若 `pre_min_ms` 同样增长且极差不收窄，继续查四卡共同经历的输入处理、前两层路径和同步点。前一回放结束时各卡也可能未对齐，所以单看时长极差无法恢复绝对到达顺序。

在 TP 分片、输入未分散且非空的路径上，词嵌入可能先做 All-Reduce。ScoutIndex 的 `prepare()` 在模型入口前唤醒后台线程，首个 CSA 内才发出下一层预测 Q。以上现象可以提示启动或汇合时序问题，无法直接测量某次 All-Reduce、AMX 或 CPU 轮询的代价。

#### ScoutIndex 主机同步提供的时间范围

本方法仅用于原配置的单机 TP4，假定各进程共享单调主机时钟，设备与主机的纳秒时长误差可忽略，且元数据同步仍在记录标记的同一流上。用 `B`、`E` 表示主机回放调用前后的时间，`W` 为主机元数据同步等待。设备标记 2 是第一段图首，4 和 5 是回调进出，7 和 8 是模型入口与 A2。2 在 B 之后执行，4 必须在同步返回前执行，5 在同步返回后执行。对同一卡的标记 j（7 或 8），用以下区间估算它在主机时钟上的位置。

```text
L[j] = B + max(T[j] - T[2], W + T[j] - T[5])
U[j] = E + (T[j] - T[4])
```

四卡极差下界取 `max(0, max(L) - min(U))`，上界取不同卡之间最大的 `U[r] - L[s]`。只对同一 GPU 的设备时间戳做差。原版没有这个同步点，无法套用。`contraction_detected` 统计入口极差下界大于 A2 极差上界的步数，`contraction_lower_ms` 为该差截零后在所有步骤的均值。范围相交时只能说证据不足。极差收窄也不能折算成消除等待后的步时收益。

## 5. 测量限制

第 2 节的窗口实验中，两版每次图回放都含 21 × 6 个单 warp 时间戳标记。只有采样回放额外记录 CUDA 事件，并在回放结束后异步复制时间表，待完成后读取。第 4 节的 `--edges` 替换了全部逐层插桩，原版每步 10 个设备标记，ScoutIndex 另有 4 个断点标记。不启用原来的 layers、model-timing 或预取统计。插桩本身仍可能影响竞争和重叠，尤其是断点处的额外提交。分解用于定位相关区间，无法直接推导优化后能节省的毫秒数。吞吐和 TPOT 验收沿用无此插桩的 scheduler 主测。

离线单测覆盖窗口交集、同层 Gather 对照、旧数据复算和模拟回放。CUDA Graph 的实际执行需要在目标硬件验证。fake Prefill 无法验证真实输出质量、端到端 PD 吞吐或最大并发。
