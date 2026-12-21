"""Paired evaluation estimands, 4-term composition-shift decomposition, and exact tests.

Implements the statistical regression engine grounded in:
  "TRACE: A Paired Estimand for Static-to-Loop Context Effects in Tool-Using Code Agents"
  Songlin Du (AAAI 2027 Main Technical Track)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import functools
import hashlib
import math
import random
from typing import Any, Iterable, Mapping, Optional, Sequence, overload

from pydantic import BaseModel, Field

from .evaluator import evaluate_trace
from .schemas import AgentTrace

PRIMARY_SELECTION_SALT = "trace-balanced-primary-v1"


@dataclass(frozen=True)
class PairedTransferSummary:
    """Paired TRACE contrast summary on a fixed task/question population P."""

    n: int
    tau_static: Optional[float]
    tau_loop: float
    transfer_gap_g: Optional[float]


@dataclass(frozen=True)
class CompositionShiftResult:
    """Exact 4-term decomposition of marginal vs. fixed-composition transfer gap."""

    g_fixed: float
    g_marginal: float
    d_loop_treatment: float
    d_loop_comparator: float
    d_static_treatment: float
    d_static_comparator: float
    sigma_d: float
    residual: float


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot compute mean of an empty sequence.")
    return math.fsum(values) / len(values)


def paired_transfer_summary(
    loop_treatment: Mapping[str, float],
    loop_comparator: Mapping[str, float],
    questions: Sequence[str],
    static_treatment: Optional[Mapping[str, float]] = None,
    static_comparator: Optional[Mapping[str, float]] = None,
    has_static_counterpart: bool = True,
) -> PairedTransferSummary:
    """Compute paired stage contrasts and G = tau_loop - tau_static on fixed items."""
    if not questions:
        raise ValueError("Question population must be nonempty.")

    loop_diffs = [float(loop_treatment[q]) - float(loop_comparator[q]) for q in questions]
    tau_loop = _mean(loop_diffs)

    if not has_static_counterpart:
        return PairedTransferSummary(
            n=len(questions),
            tau_static=None,
            tau_loop=tau_loop,
            transfer_gap_g=None,
        )

    if static_treatment is None or static_comparator is None:
        raise ValueError("Static scores are required when has_static_counterpart=True.")

    static_diffs = [float(static_treatment[q]) - float(static_comparator[q]) for q in questions]
    tau_static = _mean(static_diffs)
    item_gaps = [dl - ds for dl, ds in zip(loop_diffs, static_diffs)]
    return PairedTransferSummary(
        n=len(questions),
        tau_static=tau_static,
        tau_loop=tau_loop,
        transfer_gap_g=_mean(item_gaps),
    )


def composition_shift_decomposition(
    target_set: Sequence[str],
    loop_treatment: Mapping[str, float],
    loop_comparator: Mapping[str, float],
    static_treatment: Mapping[str, float],
    static_comparator: Mapping[str, float],
    set_loop_treatment: Optional[Sequence[str]] = None,
    set_loop_comparator: Optional[Sequence[str]] = None,
    set_static_treatment: Optional[Sequence[str]] = None,
    set_static_comparator: Optional[Sequence[str]] = None,
) -> CompositionShiftResult:
    """Evaluate G_tilde - G_P = (D_loop,c - D_loop,b) - (D_ss,c - D_ss,b)."""
    plc = list(set_loop_treatment if set_loop_treatment is not None else loop_treatment.keys())
    plb = list(set_loop_comparator if set_loop_comparator is not None else loop_comparator.keys())
    psc = list(set_static_treatment if set_static_treatment is not None else static_treatment.keys())
    psb = list(set_static_comparator if set_static_comparator is not None else static_comparator.keys())
    p_target = list(target_set)

    if not (p_target and plc and plb and psc and psb):
        raise ValueError("Target and marginal evaluation sets must all be nonempty.")

    yl_c_p = _mean([float(loop_treatment[q]) for q in p_target])
    yl_b_p = _mean([float(loop_comparator[q]) for q in p_target])
    ys_c_p = _mean([float(static_treatment[q]) for q in p_target])
    ys_b_p = _mean([float(static_comparator[q]) for q in p_target])

    yl_c_m = _mean([float(loop_treatment[q]) for q in plc])
    yl_b_m = _mean([float(loop_comparator[q]) for q in plb])
    ys_c_m = _mean([float(static_treatment[q]) for q in psc])
    ys_b_m = _mean([float(static_comparator[q]) for q in psb])

    g_fixed = (yl_c_p - yl_b_p) - (ys_c_p - ys_b_p)
    g_marginal = (yl_c_m - yl_b_m) - (ys_c_m - ys_b_m)

    d_lc = yl_c_m - yl_c_p
    d_lb = yl_b_m - yl_b_p
    d_sc = ys_c_m - ys_c_p
    d_sb = ys_b_m - ys_b_p

    sigma_d = (d_lc - d_lb) - (d_sc - d_sb)
    residual = abs((g_marginal - g_fixed) - sigma_d)
    return CompositionShiftResult(
        g_fixed=g_fixed,
        g_marginal=g_marginal,
        d_loop_treatment=d_lc,
        d_loop_comparator=d_lb,
        d_static_treatment=d_sc,
        d_static_comparator=d_sb,
        sigma_d=sigma_d,
        residual=residual,
    )


def select_balanced_primary_ids(
    eligible_question_ids: Iterable[str],
    repo: str,
    target_n: int = 34,
    salt: str = PRIMARY_SELECTION_SALT,
) -> list[str]:
    """Deterministically select target_n IDs via value-blind SHA-256 priority."""
    unique_ids = sorted(set(eligible_question_ids))
    if len(unique_ids) < target_n:
        raise ValueError(f"Eligible set size {len(unique_ids)} is smaller than target_n={target_n}.")

    def digest_key(qid: str) -> tuple[str, str]:
        payload = f"{salt}:{repo}:{qid}".encode("utf-8")
        return (hashlib.sha256(payload).hexdigest(), qid)

    return sorted(unique_ids, key=digest_key)[:target_n]


def balanced_subset_bounds(values: Sequence[float], subset_size: int) -> tuple[float, float]:
    """Exact minimum and maximum mean across all C(N, subset_size) subsets."""
    n = len(values)
    if not (0 < subset_size <= n):
        raise ValueError(f"Invalid subset_size={subset_size} for N={n}.")
    ordered = sorted(float(v) for v in values)
    return (_mean(ordered[:subset_size]), _mean(ordered[n - subset_size :]))


def leave_one_out_bounds(values: Sequence[float]) -> tuple[float, float]:
    """Exact minimum and maximum mean under single-question deletion."""
    n = len(values)
    if n < 2:
        raise ValueError("Leave-one-out requires at least 2 observations.")
    total = math.fsum(values)
    means = [(total - float(v)) / (n - 1) for v in values]
    return (min(means), max(means))


def exact_sign_flip_pvalue(item_differences: Sequence[int | float], scale: int | None = None) -> float:
    """Exact two-sided paired sign-flip p-value via GCD-compressed dynamic programming."""
    if not item_differences:
        raise ValueError("item_differences must be nonempty.")

    if scale is None:
        has_fractional = any(not float(x).is_integer() for x in item_differences)
        effective_scale = 10_000 if has_fractional else 1
    else:
        effective_scale = scale

    scaled = [int(round(float(x) * effective_scale)) for x in item_differences]
    non_zero = [abs(x) for x in scaled if x != 0]
    if not non_zero:
        return 1.0

    gcd_divisor = functools.reduce(math.gcd, non_zero)
    if gcd_divisor > 1:
        scaled = [x // gcd_divisor for x in scaled]

    obs_abs = abs(sum(scaled))

    dist: dict[int, int] = {0: 1}
    for d in scaled:
        if d == 0:
            dist = {s_val: cnt * 2 for s_val, cnt in dist.items()}
            continue
        nxt: dict[int, int] = defaultdict(int)
        for s_val, cnt in dist.items():
            nxt[s_val + d] += cnt
            nxt[s_val - d] += cnt
        dist = nxt

    total = 1 << len(scaled)
    extreme = sum(cnt for s_val, cnt in dist.items() if abs(s_val) >= obs_abs)
    return extreme / total


@overload
def holm_step_down(pvalues: Mapping[str, float]) -> dict[str, float]: ...


@overload
def holm_step_down(pvalues: Sequence[float]) -> list[float]: ...


def holm_step_down(pvalues: Sequence[float] | Mapping[str, float]) -> list[float] | dict[str, float]:
    """Holm-Bonferroni step-down multiplicity-adjusted p-values."""
    if isinstance(pvalues, Mapping):
        keys = list(pvalues.keys())
        raw_list = [float(pvalues[k]) for k in keys]
        adj_list = holm_step_down(raw_list)
        return dict(zip(keys, adj_list))

    m = len(pvalues)
    indexed = sorted(enumerate(pvalues), key=lambda t: t[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_raw) in enumerate(indexed):
        cand = min(1.0, (m - rank) * float(p_raw))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_bootstrap_ci(
    item_differences: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile paired task-bootstrap confidence interval."""
    vals = [float(x) for x in item_differences]
    n = len(vals)
    if n == 0:
        raise ValueError("item_differences must be nonempty.")
    rng = random.Random(seed)
    means = sorted(
        math.fsum(vals[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_resamples)
    )
    lo_idx = max(0, min(n_resamples - 1, int(round((alpha / 2.0) * (n_resamples - 1)))))
    hi_idx = max(0, min(n_resamples - 1, int(round((1.0 - alpha / 2.0) * (n_resamples - 1)))))
    return (means[lo_idx], means[hi_idx])


class MetricContrastReport(BaseModel):
    metric: str
    higher_is_better: bool
    n_paired: int
    candidate_mean: float
    baseline_mean: float
    paired_delta: float
    ci_low: float
    ci_high: float
    p_value_raw: float
    p_value_holm: float
    loo_min: float | None = None
    loo_max: float | None = None


class TaskPairDiff(BaseModel):
    task_id: str
    repo_name: str
    candidate_trace_id: str
    baseline_trace_id: str
    candidate_success: bool
    baseline_success: bool
    candidate_pass_rate: float
    baseline_pass_rate: float
    pass_rate_delta: float
    token_delta: int
    candidate_prefix_hit_rate: float | None = None
    baseline_prefix_hit_rate: float | None = None
    resolved_tags: list[str] = Field(default_factory=list)
    introduced_tags: list[str] = Field(default_factory=list)


class TraceTransferReport(BaseModel):
    n_paired: int
    tau_static: float | None = None
    tau_loop: float
    transfer_gap_g: float | None = None
    composition_shift: dict[str, float] | None = None


class SuiteComparisonReport(BaseModel):
    candidate_label: str
    baseline_label: str
    n_candidate_total: int
    n_baseline_total: int
    n_paired_tasks: int
    paired_task_ids: list[str]
    unpaired_candidate_tasks: list[str] = Field(default_factory=list)
    unpaired_baseline_tasks: list[str] = Field(default_factory=list)
    contrasts: list[MetricContrastReport]
    transfer_analysis: TraceTransferReport
    task_pairs: list[TaskPairDiff]
    resolved_failure_counts: dict[str, int] = Field(default_factory=dict)
    introduced_failure_counts: dict[str, int] = Field(default_factory=dict)
    gate_passed: bool
    gate_reasons: list[str] = Field(default_factory=list)
    markdown_summary: str


def _extract_static_score(trace: AgentTrace) -> float | None:
    meta = trace.task.metadata or {}
    for key in ("static_score", "static_retrieval_score", "static_recall"):
        val = meta.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _select_latest_by_task(traces: Sequence[AgentTrace]) -> dict[str, AgentTrace]:
    by_task: dict[str, AgentTrace] = {}
    for trace in traces:
        if trace.metrics is None:
            trace.metrics = evaluate_trace(trace)
        tid = trace.task.task_id
        existing = by_task.get(tid)
        if existing is None or trace.runtime.started_at >= existing.runtime.started_at:
            by_task[tid] = trace
    return by_task


def format_suite_markdown(
    candidate_label: str,
    baseline_label: str,
    n_paired: int,
    contrasts: Sequence[MetricContrastReport],
    transfer: TraceTransferReport,
    gate_passed: bool,
    gate_reasons: Sequence[str],
) -> str:
    verdict = "PASS" if gate_passed else "FAIL (Regression Gate Triggered)"
    lines = [
        f"### TraceLab Paired Suite Regression Report (`{candidate_label}` vs `{baseline_label}`)",
        "",
        f"- **Gate Verdict**: **{verdict}** (`N = {n_paired}` fixed paired tasks)",
    ]
    if transfer.transfer_gap_g is not None and transfer.tau_static is not None:
        lines.append(
            f"- **TRACE Transfer Estimand**: `tau_static = {transfer.tau_static:+.4f}`, "
            f"`tau_loop = {transfer.tau_loop:+.4f}`, **`G = {transfer.transfer_gap_g:+.4f}`**"
        )
    else:
        lines.append(f"- **TRACE Closed-Loop Contrast**: `tau_loop = {transfer.tau_loop:+.4f}` (`G = N/A`, runtime-only)")

    if transfer.composition_shift:
        cs = transfer.composition_shift
        lines.append(
            f"- **Composition-Shift Audit**: `G_fixed = {cs['g_fixed']:+.4f}`, "
            f"`G_marginal = {cs['g_marginal']:+.4f}`, `Sigma_D = {cs['sigma_d']:+.4f}` "
            f"(algebraic residual `{cs['residual']:.2e}`)"
        )

    lines.extend(
        [
            "",
            "| Metric | Candidate | Baseline | Paired Delta | 95% Bootstrap CI | Exact Sign-Flip p | Holm p_adj |",
            "| :--- | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
    )
    for c in contrasts:
        lines.append(
            f"| `{c.metric}` | {c.candidate_mean:.4f} | {c.baseline_mean:.4f} | "
            f"`{c.paired_delta:+.4f}` | `[{c.ci_low:+.4f}, {c.ci_high:+.4f}]` | "
            f"{c.p_value_raw:.4f} | {c.p_value_holm:.4f} |"
        )

    if gate_reasons:
        lines.append("")
        lines.append("**Gate Notes:** " + "; ".join(gate_reasons))
    return "\n".join(lines)


def compare_trace_suites(
    candidate_traces: Sequence[AgentTrace],
    baseline_traces: Sequence[AgentTrace],
    candidate_label: str | None = None,
    baseline_label: str | None = None,
    min_pass_rate_delta: float = -0.02,
    max_token_inflation_ratio: float = 1.50,
    n_bootstrap: int = 4_000,
    seed: int = 42,
) -> SuiteComparisonReport:
    """Run paired TRACE statistical suite comparison across matched task_ids."""
    if not candidate_traces or not baseline_traces:
        raise ValueError("Both candidate_traces and baseline_traces must be nonempty.")

    cand_map = _select_latest_by_task(candidate_traces)
    base_map = _select_latest_by_task(baseline_traces)

    paired_ids = sorted(set(cand_map) & set(base_map))
    if not paired_ids:
        raise ValueError("No overlapping task_ids found between candidate and baseline suites.")

    unpaired_cand = sorted(set(cand_map) - set(base_map))
    unpaired_base = sorted(set(base_map) - set(cand_map))

    c_label = candidate_label or f"{candidate_traces[0].runtime.model} ({candidate_traces[0].runtime.scaffold})"
    b_label = baseline_label or f"{baseline_traces[0].runtime.model} ({baseline_traces[0].runtime.scaffold})"

    metric_extractors: list[tuple[str, bool, Any, int | None]] = [
        ("pass_rate", True, lambda t: float(t.metrics.pass_rate if t.metrics and t.metrics.pass_rate is not None else (1.0 if t.metrics and t.metrics.success else 0.0)), 10_000),
        ("solve_rate", True, lambda t: 1.0 if (t.metrics and t.metrics.success) else 0.0, 1),
        ("total_tokens", False, lambda t: float(t.metrics.total_tokens if t.metrics else 0), 1),
        ("dead_context_ratio", False, lambda t: float(t.metrics.dead_context_ratio if t.metrics else 0.0), 10_000),
    ]

    if all(
        (cand_map[q].metrics and cand_map[q].metrics.prefix_cache_hit_rate is not None)
        and (base_map[q].metrics and base_map[q].metrics.prefix_cache_hit_rate is not None)
        for q in paired_ids
    ):
        metric_extractors.append(
            (
                "prefix_cache_hit_rate",
                True,
                lambda t: float(t.metrics.prefix_cache_hit_rate or 0.0),  # type: ignore[union-attr]
                10_000,
            )
        )

    raw_contrasts: list[dict[str, Any]] = []
    raw_pvals: list[float] = []

    for name, higher_is_better, fn, p_scale in metric_extractors:
        c_vals = [fn(cand_map[q]) for q in paired_ids]
        b_vals = [fn(base_map[q]) for q in paired_ids]
        diffs = [cv - bv for cv, bv in zip(c_vals, b_vals)]
        p_raw = exact_sign_flip_pvalue(diffs, scale=p_scale)
        ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_resamples=n_bootstrap, seed=seed)
        loo_lo, loo_hi = leave_one_out_bounds(diffs) if len(diffs) >= 2 else (None, None)
        raw_pvals.append(p_raw)
        raw_contrasts.append(
            {
                "metric": name,
                "higher_is_better": higher_is_better,
                "n_paired": len(paired_ids),
                "candidate_mean": round(_mean(c_vals), 4),
                "baseline_mean": round(_mean(b_vals), 4),
                "paired_delta": round(_mean(diffs), 4),
                "ci_low": round(ci_lo, 4),
                "ci_high": round(ci_hi, 4),
                "p_value_raw": round(p_raw, 6),
                "loo_min": round(loo_lo, 4) if loo_lo is not None else None,
                "loo_max": round(loo_hi, 4) if loo_hi is not None else None,
            }
        )

    holm_pvals = holm_step_down(raw_pvals)
    contrasts = [
        MetricContrastReport(**item, p_value_holm=round(p_adj, 6))
        for item, p_adj in zip(raw_contrasts, holm_pvals)
    ]

    # TRACE Static-to-Loop paired transfer & composition shift audit
    loop_c_all = {
        q: float(t.metrics.pass_rate if t.metrics and t.metrics.pass_rate is not None else 0.0)
        for q, t in cand_map.items()
    }
    loop_b_all = {
        q: float(t.metrics.pass_rate if t.metrics and t.metrics.pass_rate is not None else 0.0)
        for q, t in base_map.items()
    }
    static_c_all = {q: s for q, t in cand_map.items() if (s := _extract_static_score(t)) is not None}
    static_b_all = {q: s for q, t in base_map.items() if (s := _extract_static_score(t)) is not None}

    has_static = all(q in static_c_all and q in static_b_all for q in paired_ids)
    transfer_summary = paired_transfer_summary(
        loop_treatment=loop_c_all,
        loop_comparator=loop_b_all,
        questions=paired_ids,
        static_treatment=static_c_all if has_static else None,
        static_comparator=static_b_all if has_static else None,
        has_static_counterpart=has_static,
    )

    comp_shift_dict: dict[str, float] | None = None
    if has_static:
        universe_LoopC = [q for q in cand_map if q in loop_c_all]
        universe_LoopB = [q for q in base_map if q in loop_b_all]
        universe_StatC = [q for q in cand_map if q in static_c_all]
        universe_StatB = [q for q in base_map if q in static_b_all]
        cs = composition_shift_decomposition(
            target_set=paired_ids,
            loop_treatment=loop_c_all,
            loop_comparator=loop_b_all,
            static_treatment=static_c_all,
            static_comparator=static_b_all,
            set_loop_treatment=universe_LoopC,
            set_loop_comparator=universe_LoopB,
            set_static_treatment=universe_StatC,
            set_static_comparator=universe_StatB,
        )
        comp_shift_dict = {
            "g_fixed": round(cs.g_fixed, 6),
            "g_marginal": round(cs.g_marginal, 6),
            "d_loop_treatment": round(cs.d_loop_treatment, 6),
            "d_loop_comparator": round(cs.d_loop_comparator, 6),
            "d_static_treatment": round(cs.d_static_treatment, 6),
            "d_static_comparator": round(cs.d_static_comparator, 6),
            "sigma_d": round(cs.sigma_d, 6),
            "residual": cs.residual,
        }

    transfer_report = TraceTransferReport(
        n_paired=transfer_summary.n,
        tau_static=round(transfer_summary.tau_static, 6) if transfer_summary.tau_static is not None else None,
        tau_loop=round(transfer_summary.tau_loop, 6),
        transfer_gap_g=round(transfer_summary.transfer_gap_g, 6) if transfer_summary.transfer_gap_g is not None else None,
        composition_shift=comp_shift_dict,
    )

    resolved_counts: dict[str, int] = defaultdict(int)
    introduced_counts: dict[str, int] = defaultdict(int)
    task_pairs: list[TaskPairDiff] = []

    for q in paired_ids:
        ct = cand_map[q]
        bt = base_map[q]
        cm = ct.metrics or evaluate_trace(ct)
        bm = bt.metrics or evaluate_trace(bt)
        c_tags = set(cm.failure_tags)
        b_tags = set(bm.failure_tags)
        resolved = sorted(b_tags - c_tags)
        introduced = sorted(c_tags - b_tags)
        for tag in resolved:
            resolved_counts[tag] += 1
        for tag in introduced:
            introduced_counts[tag] += 1

        c_pr = float(cm.pass_rate if cm.pass_rate is not None else (1.0 if cm.success else 0.0))
        b_pr = float(bm.pass_rate if bm.pass_rate is not None else (1.0 if bm.success else 0.0))
        task_pairs.append(
            TaskPairDiff(
                task_id=q,
                repo_name=ct.task.repo_name,
                candidate_trace_id=ct.trace_id,
                baseline_trace_id=bt.trace_id,
                candidate_success=cm.success,
                baseline_success=bm.success,
                candidate_pass_rate=round(c_pr, 4),
                baseline_pass_rate=round(b_pr, 4),
                pass_rate_delta=round(c_pr - b_pr, 4),
                token_delta=cm.total_tokens - bm.total_tokens,
                candidate_prefix_hit_rate=cm.prefix_cache_hit_rate,
                baseline_prefix_hit_rate=bm.prefix_cache_hit_rate,
                resolved_tags=resolved,
                introduced_tags=introduced,
            )
        )

    gate_reasons: list[str] = []
    pass_contrast = next(c for c in contrasts if c.metric == "pass_rate")
    tok_contrast = next(c for c in contrasts if c.metric == "total_tokens")

    if pass_contrast.paired_delta < min_pass_rate_delta:
        gate_reasons.append(
            f"Paired pass_rate delta {pass_contrast.paired_delta:+.4f} fell below gate threshold {min_pass_rate_delta:+.4f}"
        )
    if tok_contrast.baseline_mean > 0 and (tok_contrast.candidate_mean / tok_contrast.baseline_mean) > max_token_inflation_ratio:
        ratio = tok_contrast.candidate_mean / tok_contrast.baseline_mean
        gate_reasons.append(
            f"Token budget ratio {ratio:.2f}x exceeded max_token_inflation_ratio {max_token_inflation_ratio:.2f}x"
        )

    gate_passed = len(gate_reasons) == 0
    md = format_suite_markdown(
        candidate_label=c_label,
        baseline_label=b_label,
        n_paired=len(paired_ids),
        contrasts=contrasts,
        transfer=transfer_report,
        gate_passed=gate_passed,
        gate_reasons=gate_reasons,
    )

    return SuiteComparisonReport(
        candidate_label=c_label,
        baseline_label=b_label,
        n_candidate_total=len(cand_map),
        n_baseline_total=len(base_map),
        n_paired_tasks=len(paired_ids),
        paired_task_ids=paired_ids,
        unpaired_candidate_tasks=unpaired_cand,
        unpaired_baseline_tasks=unpaired_base,
        contrasts=contrasts,
        transfer_analysis=transfer_report,
        task_pairs=task_pairs,
        resolved_failure_counts=dict(sorted(resolved_counts.items())),
        introduced_failure_counts=dict(sorted(introduced_counts.items())),
        gate_passed=gate_passed,
        gate_reasons=gate_reasons,
        markdown_summary=md,
    )
