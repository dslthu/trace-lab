from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IMPORTS_DIR = PROJECT_ROOT / "examples" / "sample_imports"


def test_health_version_scenarios_and_adapters():
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/version").json()["app_name"] == "trace-lab"

    scenarios_resp = client.get("/scenarios")
    assert scenarios_resp.status_code == 200
    assert len(scenarios_resp.json()) >= 5

    adapters_resp = client.get("/adapters")
    assert adapters_resp.status_code == 200
    assert any(a["id"] == "openhands" for a in adapters_resp.json()["adapters"])
    assert len(adapters_resp.json()["samples"]) >= 2


def test_mock_run_and_read_endpoints(tmp_path, monkeypatch, buggy_toy_repo):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    client = TestClient(app)

    run_response = client.post("/runs/mock")
    trace = run_response.json()
    trace_id = trace["trace_id"]

    assert run_response.status_code == 200
    assert trace["steps"]
    assert trace["metrics"]["success"] is True

    runs_response = client.get("/runs")
    assert runs_response.status_code == 200
    assert any(run["trace_id"] == trace_id for run in runs_response.json())

    get_response = client.get(f"/runs/{trace_id}")
    assert get_response.status_code == 200
    assert get_response.json()["trace_id"] == trace_id

    steps_response = client.get(f"/runs/{trace_id}/steps")
    assert steps_response.status_code == 200
    assert len(steps_response.json()) == len(trace["steps"])

    metrics_response = client.get(f"/runs/{trace_id}/metrics")
    assert metrics_response.status_code == 200
    assert metrics_response.json()["success"] is True

    failure_tags_response = client.get(f"/runs/{trace_id}/failure-tags")
    assert failure_tags_response.status_code == 200

    rollout_response = client.get(f"/runs/{trace_id}/rollout")
    assert rollout_response.status_code == 200
    assert len(rollout_response.json()["transitions"]) == len(trace["steps"])

    jsonl_response = client.get(f"/runs/{trace_id}/rollout.jsonl")
    assert jsonl_response.status_code == 200
    assert len(jsonl_response.text.strip().splitlines()) == len(trace["steps"])

    delete_response = client.delete(f"/runs/{trace_id}")
    assert delete_response.status_code == 200
    assert client.get(f"/runs/{trace_id}").status_code == 404


def test_scenario_query_and_invalid_scenario(tmp_path, monkeypatch, buggy_toy_repo):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    client = TestClient(app)

    failed_run = client.post("/runs/mock?scenario=edit_before_read")
    assert failed_run.status_code == 200
    assert failed_run.json()["metrics"]["success"] is False
    assert "no_file_read_before_edit" in failed_run.json()["metrics"]["failure_tags"]

    bad_run = client.post("/runs/mock?scenario=bad_name")
    assert bad_run.status_code == 400


def test_ingest_endpoint_accepts_openhands_and_rejects_bad_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    client = TestClient(app)

    payload = (SAMPLE_IMPORTS_DIR / "openhands_url_parser_fix.jsonl").read_text(encoding="utf-8")
    resp = client.post("/runs/ingest", json={"format": "auto", "payload": payload})
    assert resp.status_code == 200
    trace_id = resp.json()["trace_id"]
    assert client.get(f"/runs/{trace_id}").status_code == 200

    bad_resp = client.post("/runs/ingest", json={"format": "auto", "payload": "{broken"})
    assert bad_resp.status_code == 400


def test_missing_and_invalid_trace_id_responses(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    client = TestClient(app)

    assert client.get("/runs/trace_missing").status_code == 404
    assert client.get("/runs/.invalid_id").status_code == 400
