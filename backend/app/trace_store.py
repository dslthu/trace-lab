from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any
import zlib

from .evaluator import evaluate_trace
from .schemas import AgentTrace

SAFE_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
INDEX_DB_FILENAME = ".tracelab_index.sqlite3"


def validate_trace_id(trace_id: str) -> str:
    if not SAFE_TRACE_ID_RE.match(trace_id):
        raise ValueError(f"Invalid trace_id format: '{trace_id}'")
    return trace_id


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_trace_dir() -> Path:
    override = os.getenv("TRACE_LAB_TRACE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return get_project_root() / "examples" / "traces"


def _db_path(trace_dir: Path) -> Path:
    return trace_dir / INDEX_DB_FILENAME


def _connect_db(trace_dir: Path) -> sqlite3.Connection:
    trace_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_db_path(trace_dir)), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS trace_summaries (
            trace_id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            dataset TEXT NOT NULL,
            repo_name TEXT NOT NULL,
            prompt TEXT NOT NULL,
            model TEXT NOT NULL,
            scaffold TEXT NOT NULL,
            git_commit TEXT,
            success INTEGER,
            pass_rate REAL,
            failure_tags_json TEXT NOT NULL,
            total_tokens INTEGER,
            cached_input_tokens INTEGER,
            prefix_cache_hit_rate REAL,
            token_amplification_factor REAL,
            dead_context_ratio REAL,
            prefix_break_count INTEGER NOT NULL DEFAULT 0,
            total_latency_ms INTEGER,
            step_count INTEGER NOT NULL,
            started_at_ts REAL NOT NULL,
            started_at_iso TEXT NOT NULL,
            ended_at_iso TEXT,
            source_mtime_ns INTEGER
        );

        CREATE INDEX IF NOT EXISTS idx_traces_started_desc
            ON trace_summaries (started_at_ts DESC, trace_id DESC);

        CREATE INDEX IF NOT EXISTS idx_traces_task_id
            ON trace_summaries (task_id);

        CREATE INDEX IF NOT EXISTS idx_traces_dataset_model
            ON trace_summaries (dataset, model);

        CREATE TABLE IF NOT EXISTS trace_blobs (
            trace_id TEXT PRIMARY KEY REFERENCES trace_summaries(trace_id) ON DELETE CASCADE,
            payload_zlib BLOB NOT NULL,
            uncompressed_bytes INTEGER NOT NULL
        );
        """
    )
    return conn


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _upsert_trace_in_conn(
    conn: sqlite3.Connection,
    trace: AgentTrace,
    raw_json: str,
    source_mtime_ns: int | None,
) -> None:
    if trace.metrics is None:
        trace.metrics = evaluate_trace(trace)
        raw_json = trace.model_dump_json(indent=2)

    m = trace.metrics
    started_dt = trace.runtime.started_at
    if started_dt.tzinfo is None:
        started_dt = started_dt.replace(tzinfo=timezone.utc)
    ended_dt = trace.runtime.ended_at
    if ended_dt is not None and ended_dt.tzinfo is None:
        ended_dt = ended_dt.replace(tzinfo=timezone.utc)

    raw_bytes = raw_json.encode("utf-8")
    compressed = zlib.compress(raw_bytes, level=6)

    conn.execute(
        """
        INSERT INTO trace_summaries (
            trace_id, task_id, dataset, repo_name, prompt, model, scaffold, git_commit,
            success, pass_rate, failure_tags_json, total_tokens, cached_input_tokens,
            prefix_cache_hit_rate, token_amplification_factor, dead_context_ratio,
            prefix_break_count, total_latency_ms, step_count, started_at_ts,
            started_at_iso, ended_at_iso, source_mtime_ns
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(trace_id) DO UPDATE SET
            task_id=excluded.task_id,
            dataset=excluded.dataset,
            repo_name=excluded.repo_name,
            prompt=excluded.prompt,
            model=excluded.model,
            scaffold=excluded.scaffold,
            git_commit=excluded.git_commit,
            success=excluded.success,
            pass_rate=excluded.pass_rate,
            failure_tags_json=excluded.failure_tags_json,
            total_tokens=excluded.total_tokens,
            cached_input_tokens=excluded.cached_input_tokens,
            prefix_cache_hit_rate=excluded.prefix_cache_hit_rate,
            token_amplification_factor=excluded.token_amplification_factor,
            dead_context_ratio=excluded.dead_context_ratio,
            prefix_break_count=excluded.prefix_break_count,
            total_latency_ms=excluded.total_latency_ms,
            step_count=excluded.step_count,
            started_at_ts=excluded.started_at_ts,
            started_at_iso=excluded.started_at_iso,
            ended_at_iso=excluded.ended_at_iso,
            source_mtime_ns=excluded.source_mtime_ns
        """,
        (
            trace.trace_id,
            trace.task.task_id,
            trace.task.dataset,
            trace.task.repo_name,
            trace.task.prompt,
            trace.runtime.model,
            trace.runtime.scaffold,
            trace.runtime.git_commit,
            None if m is None else (1 if m.success else 0),
            None if m is None else m.pass_rate,
            json.dumps(m.failure_tags if m else []),
            None if m is None else m.total_tokens,
            None if m is None else m.cached_input_tokens,
            None if m is None else m.prefix_cache_hit_rate,
            None if m is None else m.token_amplification_factor,
            None if m is None else m.dead_context_ratio,
            0 if m is None else len(m.prefix_break_events),
            None if m is None else m.total_latency_ms,
            len(trace.steps),
            started_dt.timestamp(),
            started_dt.isoformat(),
            ended_dt.isoformat() if ended_dt else None,
            source_mtime_ns,
        ),
    )
    conn.execute(
        """
        INSERT INTO trace_blobs (trace_id, payload_zlib, uncompressed_bytes)
        VALUES (?, ?, ?)
        ON CONFLICT(trace_id) DO UPDATE SET
            payload_zlib=excluded.payload_zlib,
            uncompressed_bytes=excluded.uncompressed_bytes
        """,
        (trace.trace_id, sqlite3.Binary(compressed), len(raw_bytes)),
    )


def _sync_json_files(conn: sqlite3.Connection, trace_dir: Path) -> None:
    """Incrementally index any new or modified *.json fixtures without re-parsing indexed blobs."""
    if not trace_dir.exists():
        return

    indexed_mtimes: dict[str, int | None] = {
        row["trace_id"]: row["source_mtime_ns"]
        for row in conn.execute("SELECT trace_id, source_mtime_ns FROM trace_summaries")
    }

    pending_imports: list[tuple[Path, int]] = []
    with os.scandir(trace_dir) as it:
        for entry in it:
            if not entry.is_file() or not entry.name.endswith(".json"):
                continue
            stem = entry.name[:-5]
            if not SAFE_TRACE_ID_RE.match(stem):
                continue
            stat_res = entry.stat()
            if stem not in indexed_mtimes or (
                indexed_mtimes[stem] is not None and indexed_mtimes[stem] != stat_res.st_mtime_ns
            ):
                pending_imports.append((Path(entry.path), stat_res.st_mtime_ns))

    if not pending_imports:
        return

    with conn:
        for json_path, mtime_ns in pending_imports:
            try:
                raw_text = json_path.read_text(encoding="utf-8")
                trace = AgentTrace.model_validate_json(raw_text)
                # Always ensure v2.0 metrics fields are populated on imported legacy JSON traces
                trace.metrics = evaluate_trace(trace)
                _upsert_trace_in_conn(conn, trace, trace.model_dump_json(indent=2), mtime_ns)
            except Exception:
                continue


def _atomic_write_text(target: Path, content: str) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
        os.replace(tmp_path, target)
        return target.stat().st_mtime_ns
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def save_trace(trace: AgentTrace, write_json_mirror: bool = True) -> Path:
    validate_trace_id(trace.trace_id)
    if trace.metrics is None:
        trace.metrics = evaluate_trace(trace)

    trace_dir = get_trace_dir()
    trace_dir.mkdir(parents=True, exist_ok=True)
    json_path = trace_dir / f"{trace.trace_id}.json"
    serialized = trace.model_dump_json(indent=2)

    mtime_ns: int | None = None
    if write_json_mirror:
        mtime_ns = _atomic_write_text(json_path, serialized)

    conn = _connect_db(trace_dir)
    try:
        with conn:
            _upsert_trace_in_conn(conn, trace, serialized, mtime_ns)
    finally:
        conn.close()

    return json_path if write_json_mirror else _db_path(trace_dir)


def save_traces_batch(traces: list[AgentTrace], write_json_mirror: bool = False) -> int:
    """High-throughput transactional batch ingestion into SQLite WAL store."""
    if not traces:
        return 0
    trace_dir = get_trace_dir()
    conn = _connect_db(trace_dir)
    try:
        with conn:
            for trace in traces:
                validate_trace_id(trace.trace_id)
                if trace.metrics is None:
                    trace.metrics = evaluate_trace(trace)
                serialized = trace.model_dump_json(indent=2)
                mtime_ns = None
                if write_json_mirror:
                    mtime_ns = _atomic_write_text(trace_dir / f"{trace.trace_id}.json", serialized)
                _upsert_trace_in_conn(conn, trace, serialized, mtime_ns)
    finally:
        conn.close()
    return len(traces)


def load_trace(trace_id: str) -> AgentTrace:
    validate_trace_id(trace_id)
    trace_dir = get_trace_dir()
    if not trace_dir.exists():
        raise FileNotFoundError(f"Trace not found: {trace_id}")

    conn = _connect_db(trace_dir)
    try:
        row = conn.execute(
            "SELECT payload_zlib FROM trace_blobs WHERE trace_id = ?",
            (trace_id,),
        ).fetchone()
        if row is None:
            json_path = trace_dir / f"{trace_id}.json"
            if json_path.exists():
                _sync_json_files(conn, trace_dir)
                row = conn.execute(
                    "SELECT payload_zlib FROM trace_blobs WHERE trace_id = ?",
                    (trace_id,),
                ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Trace not found: {trace_id}")
        raw_json = zlib.decompress(bytes(row["payload_zlib"])).decode("utf-8")
        return AgentTrace.model_validate_json(raw_json)
    finally:
        conn.close()


def delete_trace(trace_id: str) -> None:
    validate_trace_id(trace_id)
    trace_dir = get_trace_dir()
    json_path = trace_dir / f"{trace_id}.json"
    existed_on_disk = json_path.exists()

    deleted_rows = 0
    if trace_dir.exists() and (_db_path(trace_dir).exists() or existed_on_disk):
        conn = _connect_db(trace_dir)
        try:
            with conn:
                cur = conn.execute("DELETE FROM trace_summaries WHERE trace_id = ?", (trace_id,))
                deleted_rows = cur.rowcount
        finally:
            conn.close()

    if existed_on_disk:
        json_path.unlink(missing_ok=True)

    if deleted_rows == 0 and not existed_on_disk:
        raise FileNotFoundError(f"Trace not found: {trace_id}")


def _row_to_summary(row: sqlite3.Row) -> dict[str, Any]:
    success_col = row["success"]
    return {
        "trace_id": row["trace_id"],
        "task_id": row["task_id"],
        "dataset": row["dataset"],
        "repo_name": row["repo_name"],
        "prompt": row["prompt"],
        "model": row["model"],
        "scaffold": row["scaffold"],
        "git_commit": row["git_commit"],
        "success": None if success_col is None else bool(success_col),
        "pass_rate": row["pass_rate"],
        "failure_tags": json.loads(row["failure_tags_json"]),
        "total_tokens": row["total_tokens"],
        "cached_input_tokens": row["cached_input_tokens"],
        "prefix_cache_hit_rate": row["prefix_cache_hit_rate"],
        "token_amplification_factor": row["token_amplification_factor"],
        "dead_context_ratio": row["dead_context_ratio"],
        "prefix_break_count": row["prefix_break_count"],
        "total_latency_ms": row["total_latency_ms"],
        "step_count": row["step_count"],
        "started_at": _parse_iso_datetime(row["started_at_iso"]),
        "ended_at": _parse_iso_datetime(row["ended_at_iso"]),
    }


def list_traces(
    dataset: str | None = None,
    model: str | None = None,
    task_id: str | None = None,
) -> list[dict[str, Any]]:
    trace_dir = get_trace_dir()
    if not trace_dir.exists():
        return []

    conn = _connect_db(trace_dir)
    try:
        _sync_json_files(conn, trace_dir)
        clauses: list[str] = []
        params: list[Any] = []
        if dataset:
            clauses.append("dataset = ?")
            params.append(dataset)
        if model:
            clauses.append("model = ?")
            params.append(model)
        if task_id:
            clauses.append("task_id = ?")
            params.append(task_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"""
            SELECT *
            FROM trace_summaries
            {where_sql}
            ORDER BY started_at_ts DESC, trace_id DESC
            """,
            params,
        ).fetchall()
        return [_row_to_summary(row) for row in rows]
    finally:
        conn.close()


def query_trace_analytics(dataset: str | None = None) -> dict[str, Any]:
    """Sub-millisecond SQL analytical rollup over indexed trajectory summaries."""
    trace_dir = get_trace_dir()
    if not trace_dir.exists():
        return {
            "total_runs": 0,
            "solve_rate": 0.0,
            "avg_tokens": 0.0,
            "avg_latency_ms": 0.0,
            "avg_prefix_cache_hit_rate": None,
            "avg_token_amplification": 1.0,
            "avg_dead_context_ratio": 0.0,
            "total_prefix_breaks": 0,
            "by_model": [],
            "failure_tag_counts": {},
        }

    conn = _connect_db(trace_dir)
    try:
        _sync_json_files(conn, trace_dir)
        where_sql = "WHERE dataset = ?" if dataset else ""
        params: tuple[Any, ...] = (dataset,) if dataset else ()

        agg = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_runs,
                AVG(CASE WHEN success = 1 THEN 1.0 ELSE 0.0 END) AS solve_rate,
                AVG(total_tokens) AS avg_tokens,
                AVG(total_latency_ms) AS avg_latency_ms,
                AVG(prefix_cache_hit_rate) AS avg_prefix_cache_hit_rate,
                AVG(token_amplification_factor) AS avg_token_amplification,
                AVG(dead_context_ratio) AS avg_dead_context_ratio,
                COALESCE(SUM(prefix_break_count), 0) AS total_prefix_breaks
            FROM trace_summaries
            {where_sql}
            """,
            params,
        ).fetchone()

        model_rows = conn.execute(
            f"""
            SELECT
                model,
                scaffold,
                COUNT(*) AS runs,
                ROUND(AVG(CASE WHEN success = 1 THEN 1.0 ELSE 0.0 END), 4) AS solve_rate,
                ROUND(AVG(pass_rate), 4) AS avg_pass_rate,
                ROUND(AVG(total_tokens), 1) AS avg_tokens,
                ROUND(AVG(prefix_cache_hit_rate), 4) AS avg_prefix_cache_hit_rate
            FROM trace_summaries
            {where_sql}
            GROUP BY model, scaffold
            ORDER BY solve_rate DESC, avg_tokens ASC
            """,
            params,
        ).fetchall()

        tag_counter: Counter[str] = Counter()
        for row in conn.execute(
            f"SELECT failure_tags_json FROM trace_summaries {where_sql}",
            params,
        ):
            tag_counter.update(json.loads(row["failure_tags_json"]))

        total_runs = int(agg["total_runs"] or 0)
        return {
            "total_runs": total_runs,
            "solve_rate": round(float(agg["solve_rate"] or 0.0), 4),
            "avg_tokens": round(float(agg["avg_tokens"] or 0.0), 1),
            "avg_latency_ms": round(float(agg["avg_latency_ms"] or 0.0), 1),
            "avg_prefix_cache_hit_rate": (
                round(float(agg["avg_prefix_cache_hit_rate"]), 4)
                if agg["avg_prefix_cache_hit_rate"] is not None
                else None
            ),
            "avg_token_amplification": round(float(agg["avg_token_amplification"] or 1.0), 4),
            "avg_dead_context_ratio": round(float(agg["avg_dead_context_ratio"] or 0.0), 4),
            "total_prefix_breaks": int(agg["total_prefix_breaks"] or 0),
            "by_model": [dict(r) for r in model_rows],
            "failure_tag_counts": dict(tag_counter.most_common()),
        }
    finally:
        conn.close()
