from datetime import datetime, timedelta, timezone

import pytest

from backend.app import trace_store
from backend.app.evaluator import evaluate_trace
from backend.app.schemas import StepType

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


def test_load_missing_trace_raises_file_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError):
        trace_store.load_trace("trace_missing")


@pytest.mark.parametrize("unsafe_id", ["../secret", "foo/bar", ".hidden", "trace with spaces"])
def test_invalid_trace_id_rejected(tmp_path, monkeypatch, unsafe_id):
    monkeypatch.setenv("TRACE_LAB_TRACE_DIR", str(tmp_path))

    with pytest.raises(ValueError):
        trace_store.load_trace(unsafe_id)
