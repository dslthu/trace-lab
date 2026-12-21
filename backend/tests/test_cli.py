import json

from backend.app.cli import main as cli_main
from backend.app.swebench_cohort import materialize_cohort_to_dir


def test_cli_compare_gate_pass_and_fail_exit_codes(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    materialize_cohort_to_dir(tmp_path)

    md_out = tmp_path / "pr_report.md"
    rc_pass = cli_main(["compare", "--markdown", "--output", str(md_out)])
    assert rc_pass == 0
    assert md_out.exists()
    assert "### TraceLab Paired Suite Regression Report" in md_out.read_text(encoding="utf-8")

    # Setting an unreachable min_pass_rate_delta (+0.99) must trigger exit code 1
    json_out = tmp_path / "report.json"
    rc_fail = cli_main(
        [
            "compare",
            "--min-pass-rate-delta",
            "0.99",
            "--json",
            "--output",
            str(json_out),
        ]
    )
    assert rc_fail == 1
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["gate_passed"] is False


def test_cli_export_grpo_and_static_demo_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    materialize_cohort_to_dir(tmp_path)

    grpo_out = tmp_path / "grpo.jsonl"
    rc_grpo = cli_main(["export-grpo", "--output", str(grpo_out)])
    assert rc_grpo == 0
    lines = [json.loads(line) for line in grpo_out.read_text(encoding="utf-8").strip().splitlines()]
    assert len(lines) == 12
    assert all("segment_loss_masks" in item for item in lines)

    demo_out = tmp_path / "demo-data.json"
    rc_demo = cli_main(["export-static-demo", "--output", str(demo_out)])
    assert rc_demo == 0
    bundle = json.loads(demo_out.read_text(encoding="utf-8"))
    assert bundle["version"]["app_version"] == "2.0.0"
    assert len(bundle["runs"]) == 12
    assert bundle["suite_comparison"]["n_paired_tasks"] == 6
    assert len(bundle["grpo_rollouts"]) == 12
