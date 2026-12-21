from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import sqlite3
import time

import pytest

from backend.app import trace_store
from backend.app.evaluator import evaluate_trace
from backend.app.schemas import AgentStep, StepStatus, StepType, now_utc

from conftest import make_step, make_trace


def test_save_load_and_delete_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    trace = make_trace([make_step(1, StepType.test_run, observation={"passed": True})])
    trace.metrics = evaluate_trace(trace)

    path = trace_store.save_trace(trace)
    loaded = trace_store.load_trace(trace.trace_id)

    assert path.exists()
    assert loaded.trace_id == trace.trace_id
    assert loaded.metrics and loaded.metrics.success is True

    trace_store.delete_trace(trace.trace_id)
    assert not path.exists()


def test_list_traces_sorts_chronologically_descending(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    older = make_trace([make_step(1, StepType.test_run, observation={"passed": True})])
    older.trace_id = "trace_zzz_older"
    older.runtime.started_at = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    older.metrics = evaluate_trace(older)

    newer = make_trace([make_step(1, StepType.test_run, observation={"passed": True})])
    newer.trace_id = "trace_aaa_newer"
    newer.runtime.started_at = older.runtime.started_at + timedelta(hours=1)
    newer.metrics = evaluate_trace(newer)

    trace_store.save_trace(older)
    trace_store.save_trace(newer)

    summaries = trace_store.list_traces()

    assert [s["trace_id"] for s in summaries] == ["trace_aaa_newer", "trace_zzz_older"]


def test_sqlite_wal_mode_and_cold_blob_separation(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    trace = make_trace([make_step(1, StepType.test_run, observation={"passed": True})])
    trace_store.save_trace(trace)

    db_file = tmp_path / trace_store.INDEX_DB_FILENAME
    assert db_file.exists()

    conn = sqlite3.connect(str(db_file))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"
        summary_cnt = conn.execute("SELECT COUNT(*) FROM trace_summaries").fetchone()[0]
        blob_cnt = conn.execute("SELECT COUNT(*) FROM trace_blobs").fetchone()[0]
        assert summary_cnt == 1
        assert blob_cnt == 1
    finally:
        conn.close()


def test_batch_index_listing_speed_and_sql_analytics(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    ts = now_utc()
    batch = []
    for i in range(300):
        tr = make_trace(
            [
                AgentStep(
                    step_id=1,
                    step_type=StepType.test_run,
                    timestamp=ts,
                    status=StepStatus.ok,
                    observation={"passed": i % 2 == 0},
                    input_tokens=2000,
                    output_tokens=100,
                    cached_input_tokens=1500,
                    latency_ms=50,
                )
            ]
        )
        tr.trace_id = f"trace_bulk_{i:04d}"
        tr.task.dataset = "bulk_bench"
        batch.append(tr)

    inserted = trace_store.save_traces_batch(batch, write_json_mirror=False)
    assert inserted == 300

    t0 = time.perf_counter()
    summaries = trace_store.list_traces(dataset="bulk_bench")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(summaries) == 300
    assert elapsed_ms < 120.0

    analytics = trace_store.query_trace_analytics(dataset="bulk_bench")
    assert analytics["total_runs"] == 300
    assert analytics["solve_rate"] == 0.5
    assert analytics["avg_prefix_cache_hit_rate"] == 0.75


def test_concurrent_multithreaded_saves_are_atomic(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))

    def worker(idx: int) -> str:
        tr = make_trace([make_step(1, StepType.test_run, observation={"passed": idx % 3 == 0})])
        tr.trace_id = f"trace_concurrent_{idx:02d}"
        trace_store.save_trace(tr)
        return tr.trace_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(worker, range(24)))

    summaries = trace_store.list_traces()
    assert len(summaries) == 24
    for tid in ids:
        loaded = trace_store.load_trace(tid)
        assert loaded.trace_id == tid


def test_auto_migrates_unindexed_raw_json_files(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))
    raw_trace = make_trace([make_step(1, StepType.test_run, observation={"passed": True})])
    raw_trace.trace_id = "trace_dropped_json"
    (tmp_path / "trace_dropped_json.json").write_text(raw_trace.model_dump_json(indent=2), encoding="utf-8")

    summaries = trace_store.list_traces()
    assert len(summaries) == 1
    assert summaries[0]["trace_id"] == "trace_dropped_json"
    assert summaries[0]["success"] is True


def test_load_missing_trace_raises_file_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError):
        trace_store.load_trace("trace_missing")


@pytest.mark.parametrize("unsafe_id", ["../secret", "foo/bar", ".hidden", "trace with spaces"])
def test_invalid_trace_id_rejected(tmp_path, monkeypatch, unsafe_id):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))

    with pytest.raises(ValueError):
        trace_store.load_trace(unsafe_id)
