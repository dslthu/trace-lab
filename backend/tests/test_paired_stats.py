import itertools
import math
import random

import pytest

from backend.app.paired_stats import (
    balanced_subset_bounds,
    compare_trace_suites,
    composition_shift_decomposition,
    exact_sign_flip_pvalue,
    holm_step_down,
    leave_one_out_bounds,
    paired_bootstrap_ci,
    paired_transfer_summary,
    select_balanced_primary_ids,
)
from backend.app.swebench_cohort import build_builtin_paired_cohort


def test_paired_transfer_summary_and_runtime_only_na():
    qs = ["q1", "q2", "q3", "q4"]
    ss_c = {"q1": 0.20, "q2": 0.24, "q3": 0.30, "q4": 0.26}
    ss_b = {"q1": 0.30, "q2": 0.32, "q3": 0.34, "q4": 0.34}
    lp_c = {"q1": 0.84, "q2": 0.86, "q3": 0.85, "q4": 0.85}
    lp_b = {"q1": 0.63, "q2": 0.65, "q3": 0.66, "q4": 0.66}

    summary = paired_transfer_summary(lp_c, lp_b, qs, ss_c, ss_b)
    assert summary.n == 4
    assert math.isclose(summary.tau_static or 0.0, -0.075, abs_tol=1e-12)
    assert math.isclose(summary.tau_loop, 0.20, abs_tol=1e-12)
    assert math.isclose(summary.transfer_gap_g or 0.0, 0.275, abs_tol=1e-12)

    rt_only = paired_transfer_summary(lp_c, lp_b, qs, has_static_counterpart=False)
    assert rt_only.tau_static is None
    assert rt_only.transfer_gap_g is None


def test_composition_shift_decomposition_exact_algebraic_identity():
    rng = random.Random(2027)
    all_qs = [f"task_{i:02d}" for i in range(18)]
    lp_c = {q: rng.uniform(0.2, 1.0) for q in all_qs}
    lp_b = {q: rng.uniform(0.1, 0.9) for q in all_qs}
    ss_c = {q: rng.uniform(0.1, 0.8) for q in all_qs}
    ss_b = {q: rng.uniform(0.1, 0.8) for q in all_qs}

    # Simulate timeout/crash dropout creating distinct marginal populations across arms
    target_fixed = all_qs[:12]
    res = composition_shift_decomposition(
        target_set=target_fixed,
        loop_treatment=lp_c,
        loop_comparator=lp_b,
        static_treatment=ss_c,
        static_comparator=ss_b,
        set_loop_treatment=all_qs[:15],
        set_loop_comparator=all_qs[2:17],
        set_static_treatment=all_qs,
        set_static_comparator=all_qs[:16],
    )
    assert res.residual < 1e-12
    assert math.isclose(res.g_marginal - res.g_fixed, res.sigma_d, rel_tol=0.0, abs_tol=1e-12)


def test_exact_sign_flip_dp_matches_brute_force_enumeration():
    int_diffs = [12, -3, 8, 0, 15, -2, 9]
    p_dp = exact_sign_flip_pvalue(int_diffs)
    obs = abs(sum(int_diffs))
    p_brute = sum(
        1
        for signs in itertools.product((-1, 1), repeat=len(int_diffs))
        if abs(sum(s * d for s, d in zip(signs, int_diffs))) >= obs
    ) / (2 ** len(int_diffs))
    assert math.isclose(p_dp, p_brute, rel_tol=0.0, abs_tol=1e-15)

    float_diffs = [0.25, 0.50, -0.10, 0.35, 0.0, 0.40]
    p_float_dp = exact_sign_flip_pvalue(float_diffs)
    obs_f = abs(round(sum(float_diffs) * 10_000))
    scaled_f = [round(x * 10_000) for x in float_diffs]
    p_float_brute = sum(
        1
        for signs in itertools.product((-1, 1), repeat=len(scaled_f))
        if abs(sum(s * d for s, d in zip(signs, scaled_f))) >= obs_f
    ) / (2 ** len(scaled_f))
    assert math.isclose(p_float_dp, p_float_brute, rel_tol=0.0, abs_tol=1e-15)
    assert exact_sign_flip_pvalue([0.0, 0.0, 0.0]) == 1.0


def test_holm_step_down_supports_sequence_and_mapping():
    raw_seq = [0.04, 0.005, 0.20]
    adj_seq = holm_step_down(raw_seq)
    assert adj_seq == [pytest.approx(0.08), pytest.approx(0.015), pytest.approx(0.20)]

    adj_map = holm_step_down({"m1": 0.04, "m2": 0.005, "m3": 0.20})
    assert adj_map["m2"] == pytest.approx(0.015)
    assert adj_map["m1"] == pytest.approx(0.08)
    assert adj_map["m3"] == pytest.approx(0.20)


def test_bootstrap_ci_and_sensitivity_utilities():
    diffs = [0.20, 0.25, 0.30, 0.15, 0.35, 0.22]
    lo, hi = paired_bootstrap_ci(diffs, n_resamples=2_000, seed=7)
    assert 0.15 <= lo <= hi <= 0.35

    loo_lo, loo_hi = leave_one_out_bounds(diffs)
    assert loo_lo < sum(diffs) / len(diffs) < loo_hi

    sub_lo, sub_hi = balanced_subset_bounds(diffs, subset_size=3)
    assert sub_lo < sub_hi

    picked_a = select_balanced_primary_ids([f"id_{i}" for i in range(20)], repo="django/django", target_n=8)
    picked_b = select_balanced_primary_ids([f"id_{i}" for i in reversed(range(20))], repo="django/django", target_n=8)
    assert picked_a == picked_b
    assert len(picked_a) == 8


def test_compare_trace_suites_on_builtin_swebench_cohort():
    candidates, baselines = build_builtin_paired_cohort()
    report = compare_trace_suites(candidates, baselines)

    assert report.n_paired_tasks == 6
    assert report.gate_passed is True
    assert report.transfer_analysis.tau_loop > 0.15
    assert report.transfer_analysis.tau_static is not None
    assert report.transfer_analysis.transfer_gap_g is not None
    assert report.transfer_analysis.transfer_gap_g > report.transfer_analysis.tau_loop
    assert report.transfer_analysis.composition_shift is not None
    assert report.transfer_analysis.composition_shift["residual"] < 1e-12

    by_metric = {c.metric: c for c in report.contrasts}
    assert by_metric["pass_rate"].paired_delta > 0
    assert by_metric["prefix_cache_hit_rate"].paired_delta > 0.25
    assert by_metric["dead_context_ratio"].paired_delta < 0
    assert "### TraceLab Paired Suite Regression Report" in report.markdown_summary
    assert report.resolved_failure_counts.get("prefix_cache_invalidation", 0) >= 3


def test_compare_trace_suites_triggers_regression_gate_when_swapped():
    candidates, baselines = build_builtin_paired_cohort()
    # Swapping baseline as candidate must trigger the regression gate!
    regressed = compare_trace_suites(baselines, candidates, min_pass_rate_delta=-0.02)
    assert regressed.gate_passed is False
    assert any("pass_rate delta" in r for r in regressed.gate_reasons)


def test_compare_trace_suites_handles_unpaired_dropout_composition_shift():
    candidates, baselines = build_builtin_paired_cohort()
    # Drop 1 hard task from candidate to create genuine marginal vs fixed composition shift
    partial_candidates = candidates[:-1]
    report = compare_trace_suites(partial_candidates, baselines)

    assert report.n_paired_tasks == 5
    assert len(report.unpaired_baseline_tasks) == 1
    cs = report.transfer_analysis.composition_shift
    assert cs is not None
    assert cs["residual"] < 1e-12
    assert cs["g_marginal"] != cs["g_fixed"]
