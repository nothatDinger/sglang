# ScoutIndex P2 阶段 G 测试

本轮只启动 DeepSeek-V4-Flash-0731 的一个 TP4 Decode 服务，使用 fake Prefill 和实际 HiSparse KV 换入。**基线是本轮 P1 关闭预取的结果**。上一轮该组在 BS=288 时约为 43.5 ms/步，仅供量级核对。旧轮询版本慢约 9.3 ms，这部分收益已经包含在关闭组里。

## 1. 三组各测什么

本分支的 [P2 脚本](scoutindex_p2_g.py)为三组显式指定 `--layer-ahead 1`，沿用原有的跨层预测。若要测取消预测的代价，请单独运行 [Layer-ahead A/B](scoutindex_g_ab.md)，两组都关闭预取。当前层 Q 在 HCA 探测之后才产生，`ahead=0` 时运行时会跳过 `oneshot` 和 `delta`，保留正常换入。阶段 G 单组脚本会拒绝该无效组合。

| 目录 | 总开关 `SGLANG_DSV4_C4_KV_PREFETCH` | `SGLANG_DSV4_C4_PREFETCH_MODE` | 换入策略 |
|---|---:|---|---|
| `off/` | 0 | 忽略 | P1 只执行最终 Swap |
| `oneshot/` | 1 | `oneshot` | P2-1 在 HCA Attention 结束后检查一次 CPU 发布，仅提前换入无脏写的长序列，保留最终完整 Swap |
| `delta/` | 1 | `delta` | P2-2 同一时机准备本 rank 的命中、缺失和 LRU 计划，支持无脏写及单个最新 token 更新，最终校验并提交一次 |

总开关默认关闭。只设置总开关为 1 时保留旧的 `legacy` 轮询行为，本轮不跑该组。新模式仅对 `--disaggregation-mode decode` 的 CUDA HiSparse C4 CPU offload、`in_graph` 和单 token Decode 路径生效。Prefill 沿用原有启动方式。手动启动 D 端时将以下一组环境变量传给 `sglang.launch_server`，切换后重启服务并重新捕获图。`launch_scoutindex_p0.sh` 固定使用当前层 Q，复测 P2 请用本页第 2 节命令。

```bash
# P2-2。验证 P2-1 时把 delta 换成 oneshot
export SGLANG_INDEX_LAYER_AHEAD=1
export SGLANG_DSV4_C4_KV_PREFETCH=1
export SGLANG_DSV4_C4_PREFETCH_MODE=delta
```

```bash
# 关闭所有 C4 KV 预取，仍保留原有的 CPU Top-K 和最终换入
export SGLANG_INDEX_LAYER_AHEAD=1
export SGLANG_DSV4_C4_KV_PREFETCH=0
```

本轮采用图内检查，CPU 发布 Top-K 后不需要额外的 CUDA 提交线程。检查时未就绪就跳过，最终 Tail Merge 仍会等待正确代次。没有提前跨 rank 共享索引，也没有增加 TP collective。BS=288 且均分时每 rank 最多提前处理 72 行，其余行由最终 TP gather 后的常规 Swap 处理。

`delta` 每行最多暂存 16 个 miss 的 KV 和 scale。每个协调器只分配一套工作区，按最大请求槽数预留，每行计划占 `4 × (4 + K + hot)` 字节，暂存按每 64 项 37,440 字节分配。前一个 CSA 提交后才会在下一个 HCA 复用。最终 ID 未变时直接复用计划，单列替换为最新 token 时修正缺失顺序或可淘汰槽顺序。其余变化、内部脏写、多脏写、短行和代次不符均保留原始处理。暂存会多一次设备内复制，能否提速需要实测。

## 2. 在 gpuq 作业内运行

从仓库根目录执行，整个对照使用同一个 gpuq 四卡作业。沿用下游现有的 gpuq 提交方式及资源约束。若有设备白名单，请在调度端指定。脚本原样继承 `CUDA_VISIBLE_DEVICES` 和顺序，接受四个不同的数字编号或完整 GPU UUID。未分配、重复、数量异常会退出。不要自行设置卡号，旧的 `D_GPUS` 和 `DECODE_GPUS` 不参与选择。

```bash
set -euo pipefail
: "${MODEL_PATH:?请设置 DeepSeek-V4-Flash-0731 的模型路径}"
export MODEL_PATH
: "${CUDA_VISIBLE_DEVICES:?请在 gpuq 分配的 TP4 作业内运行}"
G=benchmark/kernels/scoutindex_p2_g.py
LAB="$(mktemp -d "${TMPDIR:-/tmp}/scoutindex-p2-G-XXXXXXXX")"
echo "LAB=$LAB"

# 只打印三次 D 启动和九轮请求命令，不启动服务、不占用结果目录
python "$G" run --out "$LAB/main" --dry-run

# 用真实 CUDA 对照原始 Swap，检查物理槽、标签、LRU、KV、scale 和连续图回放
python -m pytest -q test/registered/kernels/ops/kvcache/test_hisparse.py \
  -k 'dsv4_delta or dsv4_prefetch'

# 主测。每组单独启动和停止服务，完成后自动配对
python "$G" run --out "$LAB/main"
```

每轮的 `config.json` 位于实验根目录，保存掩码和 CUDA 可见设备属性。UUID 和 PCI 字段取决于本机 PyTorch 版本。确认 mask、设备顺序及 CPU 拓扑，尤其是分配到不同物理卡组时。默认按 rank 顺序使用 `--node-map 0,0,1,1`。若拓扑不同，在上述 run 命令和诊断命令中统一传入实际的 `--node-map`。端口默认 30011，可用 `FAKE_PORT` 调整。

- 固定 P1 的短表、流水、融合查询、本地投影、首个 CSA 走 GPU、20 线程/每 rank、AMX、AVX-512 Top-K。所有组都强制 `SGLANG_DEBUG_HISPARSE_SKIP_IO=0`。
- 输入 32,768，公共前缀 32,512，输出 512，BS=288，cap=290，额外槽 64，shared 池目标及最小上下文 36,864，Top-K=512，hot=1,024。
- 每组固定服务端 seed，客户端依次使用 11000、11001、11002。相同 seed 按数据集行生成相同请求 ID，包含一次单独的预热请求。每组的 `plan.json` 保存完整参数。主测仅使用 scheduler 计时。
- 结果目录必须是新路径。主测需要全部九轮合格，检查 `groups.csv` 的 `planned=valid=stable=3`，每轮 288 个请求完成、输入输出长度正确、实际 BS 达标且稳定窗口至少包含 129 次发批。若测试失败先查对应目录的 `D.log` 和 `trials.csv`。

## 3. 同一阶段的可选逐层诊断

```bash
python "$G" run --out "$LAB/layers" --layers
# 只从已有的各组 plan.json 和 trials.csv 重新配对，无需 GPU
python "$G" report "$LAB/main"
python "$G" report "$LAB/layers"
```

诊断另跑九轮，开启 `--trace layers --model-timing --every 17`。与主测使用独立的关闭组，不跨两种计时方式相减。检查每轮的 `layers.txt`、`gpu_layers.csv` 和每组的 `trials.csv`。关注 CSA MLP、层边界、`sum_layer_max_gap_ms`、`max_rank_tp_gather_ms`、`max_rank_prefetch_join_ms`、`max_rank_swap_ms` 的 p50 和 p95。

| 逐轮计数 | 读法 |
|---|---|
| `prefetch_ready / prefetch_probe` | 所有采样的 CPU 评分层与 rank 中，检查时已就绪的比例 |
| `prefetch_eligible / prefetch_candidates` | 本地真实行中，通过就绪、长度和脏写检查的比例 |
| `delta_rows / prefetch_eligible` | 通过检查后最终成功复用计划的行比例 |
| `delta_tail / delta_rows` | 复用行里发生单尾替换的比例 |
| `delta_staged - delta_used` | 已暂存但未使用的 KV 项数，乘以 584 得逻辑字节数 |
| `delta_residual` | 复用行仍需从 host 补读的项数，不含整行回退及非本 rank 的流量 |

计数来自采样回放，分母为零时不计算比例。缺失预期的 HCA 检查会判为异常。所有检查都迟到或 `delta_rows=0` 时，不能把该组的步时当作增量路径已生效的证据。

## 4. 判读和交付

`paired.csv` 按 seed 对齐，给出 oneshot 对 off、delta 对 off、delta 对 oneshot 三组差值。耗时用基线减候选，吞吐用候选除以基线再减一，正数表示改善。先看三轮原始差值和中位数，核对 step、TPOT、两项 p95 及 D tok/s。delta 与 oneshot 的差异同时包含单尾覆盖范围和提交方式的变化。

优先返回主测的 `config.json`、`paired.csv` 和三组 `plan.json`、`trials.csv`、`groups.csv`，并附 GPU 正确性测试结果。若未稳定超过 off 或尾延迟变差，保留关闭预取，再结合诊断判断检查时机和搬运量。固定 BS 的阶段 G 无法证明最大并发提升，fake Prefill 也无法验证真实生成质量。

### 无 GPU 的回归检查

```bash
python -m pytest -q benchmark/kernels/test_scoutindex_p2_g.py \
  test/registered/unit/layers/test_dsv4_cpu_indexer.py
check_dir="$(mktemp -d)"
c++ -O2 -std=c++17 benchmark/kernels/test_scoutindex_c4_delta.cpp -o "$check_dir/check"
"$check_dir/check"
```
