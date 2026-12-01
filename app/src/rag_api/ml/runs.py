"""Training runs (docs/ML.md "Run now"), in rag_ml_runs: the weekly CronJob rag-ml's, and those
asked for with POST /ml/run. rag-api only records a request; CronJob rag-ml-requests (`python -m
rag_api.ml --requested`, every minute) runs it in its own pod. No Kubernetes API, no right to
create Jobs: the request is a database row.

One run at a time: a run holds RUN_LOCK (a session advisory lock) from start to finish. The weekly
run waits for it; a requested run that finds it taken leaves the request waiting for the next
minute. Whoever holds the lock may mark `running` rows failed: their runner stopped (a pod killed,
say) without finishing.
"""

from __future__ import annotations

import json
import os
from typing import Any

from rag_api.db import MIGRATION_LOCK

RUN_LOCK = MIGRATION_LOCK + 1  # pg advisory lock key: one training run at a time
COLUMNS = (
    "id, requested_at, requested_by, kinds, status, started_at, finished_at, runner, summary, error"
)


def row_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    keys = [c.strip() for c in COLUMNS.split(",")]
    out = dict(zip(keys, row, strict=True))
    for key in ("requested_at", "started_at", "finished_at"):
        if out[key] is not None:
            out[key] = out[key].isoformat()
    out["kinds"] = list(out["kinds"] or [])
    return out


async def request(conn: Any, requested_by: str, kinds: list[str]) -> tuple[dict[str, Any], bool]:
    """Queue a run (`kinds` empty = every kind). Returns it and whether it is new: while a request
    already waits, that one is returned instead (its kinds unchanged)."""
    cur = await conn.execute(
        f"insert into rag_ml_runs (requested_by, kinds) values (%s, %s) "  # noqa: S608
        f"on conflict (status) where status = 'requested' do nothing returning {COLUMNS}",
        (requested_by, kinds),
    )
    row = await cur.fetchone()
    if row is not None:
        return row_dict(row), True
    cur = await conn.execute(
        f"select {COLUMNS} from rag_ml_runs where status = 'requested'"  # noqa: S608
    )
    waiting = await cur.fetchone()
    if waiting is None:  # it started between the two statements: ask again
        return await request(conn, requested_by, kinds)
    return row_dict(waiting), False


async def recent(conn: Any, limit: int = 10) -> list[dict[str, Any]]:
    cur = await conn.execute(
        f"select {COLUMNS} from rag_ml_runs order by requested_at desc, id desc limit %s",  # noqa: S608
        (limit,),
    )
    return [row_dict(r) for r in await cur.fetchall()]


async def lock(conn: Any, *, wait: bool) -> bool:
    """RUN_LOCK for this session: wait for it (the weekly run) or only try (a requested run)."""
    if wait:
        await conn.execute("select pg_advisory_lock(%s)", (RUN_LOCK,))
        return True
    cur = await conn.execute("select pg_try_advisory_lock(%s)", (RUN_LOCK,))
    row = await cur.fetchone()
    return bool(row and row[0])


async def unlock(conn: Any) -> None:
    await conn.execute("select pg_advisory_unlock(%s)", (RUN_LOCK,))


async def mark_orphans(conn: Any) -> int:
    """With RUN_LOCK held: `running` rows are runs whose runner stopped without finishing."""
    cur = await conn.execute(
        "update rag_ml_runs set status = 'failed', finished_at = now(), "
        "error = 'its runner stopped before finishing' where status = 'running'"
    )
    return cur.rowcount or 0


async def claim(conn: Any) -> dict[str, Any] | None:
    """With RUN_LOCK held: the waiting request, now running in this pod; None when none waits."""
    cur = await conn.execute(
        f"update rag_ml_runs set status = 'running', started_at = now(), runner = %s "  # noqa: S608
        f"where status = 'requested' returning {COLUMNS}",
        (runner(),),
    )
    row = await cur.fetchone()
    return row_dict(row) if row else None


async def start_scheduled(conn: Any, kinds: list[str]) -> dict[str, Any]:
    """With RUN_LOCK held: the weekly run's row, running."""
    cur = await conn.execute(
        f"insert into rag_ml_runs (requested_by, kinds, status, started_at, runner) "  # noqa: S608
        f"values ('schedule', %s, 'running', now(), %s) returning {COLUMNS}",
        (kinds, runner()),
    )
    row = await cur.fetchone()
    return row_dict(row)


async def finish(conn: Any, run_id: int, report: dict[str, Any] | None, error: str | None) -> None:
    failed = error is not None or bool((report or {}).get("failed"))
    await conn.execute(
        "update rag_ml_runs set status = %s, finished_at = now(), summary = %s::jsonb, error = %s "
        "where id = %s",
        (
            "failed" if failed else "finished",
            json.dumps(report, default=str) if report is not None else None,
            error,
            run_id,
        ),
    )


def runner() -> str:
    return os.environ.get("HOSTNAME") or "local"
