"""Two-stage refinement policy, hot-switch controller, and per-layer index
fidelity recorder for DeepSeek-V4 HiSparse C4 CPU lookahead decode indexing.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import torch
except ImportError:  # pragma: no cover - allows pure-Python policy unit tests
    torch = None  # type: ignore[assignment]

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsv4.indexer import IndexerQuery

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RefineLayerSpec:
    """Parsed layer filter for selective per-layer two-stage refinement."""

    raw: str
    mode: str  # "all", "none", or "subset"
    csa_indices: frozenset[int] = field(default_factory=frozenset)
    layer_ids: frozenset[int] = field(default_factory=frozenset)

    def matches(self, layer_id: int, csa_idx: int) -> bool:
        # csa_idx == 0 is the first sparse layer (no lookahead predecessor).
        if csa_idx == 0:
            return False
        if self.mode == "all":
            return True
        if self.mode == "none":
            return False
        return (csa_idx in self.csa_indices) or (layer_id in self.layer_ids)


def _expand_int_token(token: str) -> list[int]:
    token = token.strip()
    if not token:
        return []
    if "-" in token:
        lo_s, hi_s = token.split("-", 1)
        lo, hi = int(lo_s.strip()), int(hi_s.strip())
        if hi < lo:
            raise ValueError(f"Invalid layer range '{token}': end < start")
        return list(range(lo, hi + 1))
    return [int(token)]


def parse_refine_layers(spec: str | list[int] | None) -> RefineLayerSpec:
    """Parse ``SGLANG_DSV4_C4_REFINE_LAYERS`` or JSON ``refine_layers``.

    Supported formats:
    - ``"all"`` / ``"*"``: all offloaded sparse layers (``csa_idx >= 1``).
    - ``"none"`` / ``""``: no layers refined.
    - ``"csa:1,3,5-8"``: 1-based CSA ordinals among the 21 CSA layers.
    - ``"csa:1,csa:4,layer:17"`` or raw model layer IDs ``"5,9,17"``.
    - A JSON list of integers (interpreted as CSA ordinals if prefixed or
      via explicit ``"csa:..."`` strings; bare ints match raw model layer IDs
      unless ``csa:`` prefix is used).
    """
    if spec is None:
        return RefineLayerSpec(raw="all", mode="all")
    if isinstance(spec, (list, tuple, set)):
        spec = ",".join(str(x) for x in spec)
    raw = str(spec).strip()
    low = raw.lower()
    if not low or low in ("none", "false", "0", "off"):
        return RefineLayerSpec(raw=raw, mode="none")
    if low in ("all", "*", "true", "on"):
        return RefineLayerSpec(raw=raw, mode="all")

    csa_ids: set[int] = set()
    layer_ids: set[int] = set()
    default_csa = False
    if low.startswith("csa:"):
        default_csa = True
        body = raw[4:]
    elif low.startswith("layer:"):
        body = raw[6:]
    else:
        body = raw

    for part in body.split(","):
        tok = part.strip()
        if not tok:
            continue
        tok_low = tok.lower()
        if tok_low.startswith("csa:"):
            csa_ids.update(_expand_int_token(tok[4:]))
        elif tok_low.startswith("layer:"):
            layer_ids.update(_expand_int_token(tok[6:]))
        elif default_csa:
            csa_ids.update(_expand_int_token(tok))
        else:
            layer_ids.update(_expand_int_token(tok))

    return RefineLayerSpec(
        raw=raw,
        mode="subset",
        csa_indices=frozenset(csa_ids),
        layer_ids=frozenset(layer_ids),
    )


@dataclass(frozen=True)
class ActiveRefinePolicy:
    """Snapshot of the active refinement policy for one decode step."""

    mode: str  # "exact", "ahead", or "refine"
    alpha: float
    layers: RefineLayerSpec
    tag: str = ""
    fidelity_every: int | None = None

    def alpha_for_layer(self, layer_id: int, csa_idx: int) -> float:
        if self.mode != "refine" or self.alpha <= 1.0:
            return 1.0
        if self.layers.matches(layer_id, csa_idx):
            return self.alpha
        return 1.0


class HotRefineController:
    """Polls ``SGLANG_DEBUG_C4_REFINE_CONTROL_FILE`` (mtime-cached) once per step.

    When no control file is configured, reads ``SGLANG_DSV4_C4_REFINE_ALPHA``
    and ``SGLANG_DSV4_C4_REFINE_LAYERS`` with near-zero overhead.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_mtime_ns: int = -1
        self._last_path: str | None = None
        self._policy: ActiveRefinePolicy = self._policy_from_env()

    @staticmethod
    def _policy_from_env() -> ActiveRefinePolicy:
        alpha = max(1.0, float(envs.SGLANG_DSV4_C4_REFINE_ALPHA.get()))
        layers = parse_refine_layers(envs.SGLANG_DSV4_C4_REFINE_LAYERS.get())
        mode = "refine" if (alpha > 1.0 and layers.mode != "none") else "ahead"
        return ActiveRefinePolicy(mode=mode, alpha=alpha, layers=layers, tag="")

    @property
    def has_control_file(self) -> bool:
        return bool(envs.SGLANG_DEBUG_C4_REFINE_CONTROL_FILE.get())

    def current_policy(self) -> ActiveRefinePolicy:
        return self._policy

    def refresh_step(self) -> ActiveRefinePolicy:
        ctrl_path = envs.SGLANG_DEBUG_C4_REFINE_CONTROL_FILE.get()
        if not ctrl_path:
            # Re-read env lazily if changed in unit tests; cheap attribute check.
            self._policy = self._policy_from_env()
            return self._policy
        try:
            st = os.stat(ctrl_path)
            mtime_ns = st.st_mtime_ns
        except OSError:
            return self._policy

        if ctrl_path == self._last_path and mtime_ns == self._last_mtime_ns:
            return self._policy

        with self._lock:
            if ctrl_path == self._last_path and mtime_ns == self._last_mtime_ns:
                return self._policy
            try:
                data = json.loads(Path(ctrl_path).read_text(encoding="utf-8"))
                raw_mode = str(data.get("mode", "refine")).strip().lower()
                if raw_mode not in ("exact", "ahead", "refine"):
                    raise ValueError(f"Unsupported refine control mode: {raw_mode}")
                alpha = max(1.0, float(data.get("alpha", 1.0)))
                layers = parse_refine_layers(data.get("refine_layers", "all"))
                if raw_mode == "ahead":
                    alpha = 1.0
                tag = str(data.get("tag", ""))
                fe_raw = data.get("fidelity_every", None)
                fe = int(fe_raw) if fe_raw is not None else None
                self._policy = ActiveRefinePolicy(
                    mode=raw_mode,
                    alpha=alpha,
                    layers=layers,
                    tag=tag,
                    fidelity_every=fe,
                )
                self._last_path = ctrl_path
                self._last_mtime_ns = mtime_ns
                logger.info(
                    "ScoutIndex hot-control reloaded (%s): mode=%s alpha=%.3g layers=%s tag=%s",
                    ctrl_path,
                    raw_mode,
                    alpha,
                    layers.raw,
                    tag,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to reload ScoutIndex control file %s: %s", ctrl_path, exc
                )
        return self._policy


_GLOBAL_CONTROLLER = HotRefineController()


def get_hot_refine_controller() -> HotRefineController:
    return _GLOBAL_CONTROLLER


def _parse_alpha_grid() -> tuple[float, ...]:
    raw = envs.SGLANG_DEBUG_C4_INDEX_FIDELITY_ALPHAS.get()
    out: list[float] = []
    for item in raw:
        try:
            v = float(item)
            if math.isfinite(v) and v >= 1.0:
                out.append(v)
        except (TypeError, ValueError):
            continue
    if not out:
        return (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
    return tuple(sorted(set(out)))


def _is_rank0_writer() -> bool:
    if not torch.distributed.is_initialized():
        return True
    try:
        return torch.distributed.get_rank() == 0
    except Exception:
        return True


def compute_row_fidelity_metrics(
    *,
    scores_exact: torch.Tensor,
    scores_pred: torch.Tensor,
    topk: int,
    alphas: tuple[float, ...],
    actual_topk: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute exact-vs-predicted recall, refined overlap, and attention-proxy mass recall.

    Both ``scores_exact`` and ``scores_pred`` are 1D CPU float32 vectors of length ``L > topk``.
    """
    length = int(scores_exact.numel())
    k = min(int(topk), length)
    exact_vals, exact_idx = torch.topk(scores_exact, k, sorted=False)
    exact_set = set(exact_idx.tolist())

    # Softmax-normalized attention-proxy mass over the exact top-k set.
    s_max = float(exact_vals.max().item()) if k > 0 else 0.0
    exact_weights_map = {
        int(idx): math.exp(float(val) - s_max)
        for idx, val in zip(exact_idx.tolist(), exact_vals.tolist())
    }
    total_exact_mass = sum(exact_weights_map.values()) or 1.0

    # Compute the largest needed shortlist once from predicted scores (sorted descending).
    max_alpha = max(alphas) if alphas else 1.0
    max_m = min(length, max(k, int(math.ceil(max_alpha * k))))
    _, pred_sorted_idx = torch.topk(scores_pred, max_m, sorted=True)
    pred_list = pred_sorted_idx.tolist()

    shortlist_recall: dict[str, float] = {}
    score_mass_recall: dict[str, float] = {}
    for alpha in alphas:
        m = min(length, max(k, int(math.ceil(alpha * k))))
        cand = pred_list[:m]
        hits = [p for p in cand if p in exact_set]
        key = f"{alpha:g}"
        shortlist_recall[key] = len(hits) / float(k) if k > 0 else 1.0
        # Under exact Stage-2 re-ranking of `cand` down to `k`: every element in
        # `cand ∩ exact_set` is guaranteed to survive into the Stage-2 top-k.
        # Compute exact mass captured by the true top-k within `cand`.
        if m == k:
            refined_idx = cand
        else:
            cand_t = torch.tensor(cand, dtype=torch.long)
            cand_exact_scores = scores_exact.index_select(0, cand_t)
            _, sub_top = torch.topk(cand_exact_scores, k, sorted=False)
            refined_idx = [cand[int(j)] for j in sub_top.tolist()]
        captured_mass = sum(
            math.exp(float(scores_exact[p].item()) - s_max) for p in refined_idx
        )
        score_mass_recall[key] = min(1.0, captured_mass / total_exact_mass)

    out: dict[str, Any] = {
        "length": length,
        "shortlist_recall": shortlist_recall,
        "score_mass_recall": score_mass_recall,
        "direct_overlap_alpha1": shortlist_recall.get("1", 0.0),
    }

    if actual_topk is not None:
        act_list = [int(x) for x in actual_topk.tolist() if int(x) >= 0]
        act_hits = sum(1 for p in act_list if p in exact_set)
        out["actual_topk_overlap"] = act_hits / float(k) if k > 0 else 1.0
        act_mass = sum(
            math.exp(float(scores_exact[p].item()) - s_max)
            for p in act_list
            if 0 <= p < length
        )
        out["actual_mass_recall"] = min(1.0, act_mass / total_exact_mass)
    return out


class C4IndexFidelityRecorder:
    """TP-safe per-layer index fidelity logger for ScoutIndex accuracy analysis.

    Zero runtime cost when ``SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR`` is unset.
    Writes rank-0 JSONL records containing all 21 CSA layers across every
    configured expansion factor ``alpha`` so Exp 1, Exp 2, and Exp 3 can be
    analyzed offline from a unified schema.
    """

    def __init__(self) -> None:
        self._step_counter = 0
        self._current_step_sampled = False
        self._last_batch_id: int = -1
        self._lock = threading.Lock()
        self._warned_capture = False

    @property
    def enabled(self) -> bool:
        return bool(envs.SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR.get())

    def begin_decode_step(
        self, forward_batch: Any, policy: ActiveRefinePolicy, csa_idx: int = -1
    ) -> bool:
        """Advance step counter once per decode step (at csa_idx == 0 or new batch)."""
        if not self.enabled:
            self._current_step_sampled = False
            return False
        bid = id(forward_batch)
        if csa_idx == 0 or bid != self._last_batch_id:
            self._last_batch_id = bid
            self._step_counter += 1
            every = (
                policy.fidelity_every
                if policy.fidelity_every is not None
                else max(1, int(envs.SGLANG_DEBUG_C4_INDEX_FIDELITY_EVERY.get()))
            )
            self._current_step_sampled = (
                self._step_counter == 1 or (self._step_counter % every == 0)
            )
        return self._current_step_sampled

    @property
    def is_step_sampled(self) -> bool:
        return self.enabled and self._current_step_sampled

    def record_layer(
        self,
        *,
        layer_id: int,
        csa_idx: int,
        prev_csa_layer_id: int,
        policy: ActiveRefinePolicy,
        effective_alpha: float,
        q_exact: IndexerQuery,
        w_exact: torch.Tensor,
        q_pred: IndexerQuery | None,
        w_pred: torch.Tensor | None,
        token_to_kv_pool: Any,
        page_table: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        page_size: int,
        topk: int,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
        actual_raw_indices: torch.Tensor | None = None,
        num_threads: int = 4,
        trajectory_mode: str = "closed_loop",
    ) -> None:
        if not self.is_step_sampled or not _is_rank0_writer():
            return
        with torch.no_grad():
            self._record_layer_impl(
                layer_id=layer_id,
                csa_idx=csa_idx,
                prev_csa_layer_id=prev_csa_layer_id,
                policy=policy,
                effective_alpha=effective_alpha,
                q_exact=q_exact,
                w_exact=w_exact,
                q_pred=q_pred,
                w_pred=w_pred,
                token_to_kv_pool=token_to_kv_pool,
                page_table=page_table,
                compressed_seq_lens=compressed_seq_lens,
                page_size=page_size,
                topk=topk,
                fp8_dtype=fp8_dtype,
                preshuffle=preshuffle,
                weight_scale=weight_scale,
                actual_raw_indices=actual_raw_indices,
                num_threads=num_threads,
                trajectory_mode=trajectory_mode,
            )

    def _record_layer_impl(
        self,
        *,
        layer_id: int,
        csa_idx: int,
        prev_csa_layer_id: int,
        policy: ActiveRefinePolicy,
        effective_alpha: float,
        q_exact: IndexerQuery,
        w_exact: torch.Tensor,
        q_pred: IndexerQuery | None,
        w_pred: torch.Tensor | None,
        token_to_kv_pool: Any,
        page_table: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        page_size: int,
        topk: int,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
        actual_raw_indices: torch.Tensor | None = None,
        num_threads: int = 4,
        trajectory_mode: str = "closed_loop",
    ) -> None:
        if q_pred is None or w_pred is None:
            # Record l0 metadata entry so all 21 sparse layers appear in logs.
            self._append_record(
                {
                    "ts": time.time(),
                    "step_id": self._step_counter,
                    "tag": policy.tag,
                    "mode": policy.mode,
                    "trajectory": trajectory_mode,
                    "layer_id": int(layer_id),
                    "csa_idx": int(csa_idx),
                    "prev_csa_layer_id": int(prev_csa_layer_id),
                    "hop_distance": 0,
                    "effective_alpha": 1.0,
                    "is_l0_exact": True,
                    "topk": int(topk),
                    "batch_size": int(compressed_seq_lens.numel()),
                    "scored_rows": 0,
                    "seq_lens": compressed_seq_lens.detach().cpu().tolist(),
                    "q_cos_sim": 1.0,
                    "w_cos_sim": 1.0,
                    "shortlist_recall": {f"{a:g}": 1.0 for a in _parse_alpha_grid()},
                    "score_mass_recall": {f"{a:g}": 1.0 for a in _parse_alpha_grid()},
                    "direct_overlap_alpha1": 1.0,
                    "actual_topk_overlap": 1.0,
                    "actual_mass_recall": 1.0,
                }
            )
            return

        from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
        from sglang.srt.layers.attention.dsv4.cpu_indexer import (
            _cpu_kernel,
            _dequantize_query,
            _value_table,
        )

        # Synchronize GPU before reading exact KV buffers on this sampled step.
        if w_exact.device.type == "cuda":
            torch.cuda.current_stream(w_exact.device).synchronize()

        lengths_list = compressed_seq_lens.detach().reshape(-1).cpu().tolist()
        scored_rows = [
            (r, int(n)) for r, n in enumerate(lengths_list) if int(n) > int(topk)
        ]
        if not scored_rows:
            return

        fp4 = isinstance(q_exact, tuple)
        # Obtain host KV buffer (or copy device index-K buffer for GPU-resident exact baseline).
        host_payload: torch.Tensor
        split_scales: torch.Tensor | None = None
        if hasattr(token_to_kv_pool, "get_host_index_k_buffers") and getattr(
            token_to_kv_pool, "offload_c4_indexer", False
        ):
            host_payload, split_scales = token_to_kv_pool.get_host_index_k_buffers(
                layer_id
            )
        else:
            dev_buf = token_to_kv_pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            host_payload = dev_buf.detach().cpu()

        keys_view, scales_view = index_key_views(
            host_payload, split_scales, page_size, fp4, preshuffle
        )
        values_lut = _value_table(None if fp4 else fp8_dtype)

        def _to_cpu_q(q_obj):
            if isinstance(q_obj, tuple):
                return (q_obj[0].detach().cpu(), q_obj[1].detach().cpu())
            return q_obj.detach().cpu()

        q_exact_f32 = _dequantize_query(
            _to_cpu_q(q_exact), fp8_dtype, split_scales is not None
        )
        q_pred_f32 = _dequantize_query(
            _to_cpu_q(q_pred), fp8_dtype, split_scales is not None
        )
        w_exact_f32 = (
            w_exact.detach().cpu().float().reshape(q_exact_f32.shape[:2]).contiguous()
        )
        w_pred_f32 = (
            w_pred.detach().cpu().float().reshape(q_pred_f32.shape[:2]).contiguous()
        )
        if split_scales is not None:
            w_exact_f32 = w_exact_f32 * weight_scale
            w_pred_f32 = w_pred_f32 * weight_scale

        pt_cpu = page_table.detach().cpu().to(torch.int32)
        act_cpu = (
            actual_raw_indices.detach().cpu()
            if actual_raw_indices is not None
            else None
        )
        kernel = _cpu_kernel(amx=False)
        score_fn = kernel.fp4_scores if fp4 else kernel.fp8_scores
        alphas = _parse_alpha_grid()

        q_cos_vals: list[float] = []
        w_cos_vals: list[float] = []
        row_metrics: list[dict[str, Any]] = []

        for r, length in scored_rows:
            qe = q_exact_f32[r]
            qp = q_pred_f32[r]
            we = w_exact_f32[r]
            wp = w_pred_f32[r]

            q_cos = float(
                torch.nn.functional.cosine_similarity(qp, qe, dim=-1).mean().item()
            )
            w_cos = float(
                torch.nn.functional.cosine_similarity(
                    wp.unsqueeze(0), we.unsqueeze(0), dim=-1
                ).item()
            )
            q_cos_vals.append(q_cos)
            w_cos_vals.append(w_cos)

            scores_e = score_fn(
                qe, we, keys_view, scales_view, pt_cpu[r], length, values_lut, num_threads
            )
            scores_p = score_fn(
                qp, wp, keys_view, scales_view, pt_cpu[r], length, values_lut, num_threads
            )
            rm = compute_row_fidelity_metrics(
                scores_exact=scores_e,
                scores_pred=scores_p,
                topk=topk,
                alphas=alphas,
                actual_topk=act_cpu[r] if act_cpu is not None and r < act_cpu.size(0) else None,
            )
            row_metrics.append(rm)

        n_rows = len(row_metrics)
        agg_shortlist = {
            f"{a:g}": sum(rm["shortlist_recall"][f"{a:g}"] for rm in row_metrics) / n_rows
            for a in alphas
        }
        agg_mass = {
            f"{a:g}": sum(rm["score_mass_recall"][f"{a:g}"] for rm in row_metrics) / n_rows
            for a in alphas
        }
        rec: dict[str, Any] = {
            "ts": time.time(),
            "step_id": self._step_counter,
            "tag": policy.tag,
            "mode": policy.mode,
            "trajectory": trajectory_mode,
            "layer_id": int(layer_id),
            "csa_idx": int(csa_idx),
            "prev_csa_layer_id": int(prev_csa_layer_id),
            "hop_distance": int(layer_id - prev_csa_layer_id)
            if prev_csa_layer_id >= 0
            else 0,
            "effective_alpha": float(effective_alpha),
            "is_l0_exact": False,
            "topk": int(topk),
            "batch_size": len(lengths_list),
            "scored_rows": n_rows,
            "seq_lens": [int(n) for _, n in scored_rows],
            "q_cos_sim": sum(q_cos_vals) / n_rows,
            "w_cos_sim": sum(w_cos_vals) / n_rows,
            "shortlist_recall": agg_shortlist,
            "score_mass_recall": agg_mass,
            "direct_overlap_alpha1": agg_shortlist.get("1", 0.0),
        }
        if actual_raw_indices is not None:
            rec["actual_topk_overlap"] = (
                sum(rm["actual_topk_overlap"] for rm in row_metrics) / n_rows
            )
            rec["actual_mass_recall"] = (
                sum(rm["actual_mass_recall"] for rm in row_metrics) / n_rows
            )
        self._append_record(rec)

    def _append_record(self, rec: dict[str, Any]) -> None:
        out_dir = envs.SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR.get()
        if not out_dir:
            return
        with self._lock:
            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)
            out_path = p / "fidelity_rank0.jsonl"
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


_GLOBAL_RECORDER = C4IndexFidelityRecorder()


def get_c4_fidelity_recorder() -> C4IndexFidelityRecorder:
    return _GLOBAL_RECORDER
