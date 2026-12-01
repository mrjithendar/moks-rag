"""moks-rag's own PostgreSQL database `rag` on the shared CloudNativePG cluster: what the ML layer
records.

DATABASE_URL is the `uri` of Secret rag/postgres-rag-credentials, which k8s-deployments' Terraform
writes (through PgBouncer, session mode). Empty means no database: searches work exactly as before,
nothing is recorded, POST /feedback answers 503, and the eval job prints its report without storing
it.

The database is never in a search's way. A query log row is written by a background task after the
answer; a failed write is counted (rag_api_db_writes_total{outcome="error"}) and logged once per
change of state, never raised. rag-api starts and serves while the database is down.

Migrations: the numbered SQL files in rag_api/migrations/, applied in order, once each, recorded in
rag_schema_migrations, in one transaction under a transaction-level advisory lock (so it also works
through PgBouncer), by whoever connects first: rag-api at start-up (in the background, retried until
it succeeds), the eval job before it stores a run, or `python -m rag_api.db migrate`.

    python -m rag_api.db migrate      # needs DATABASE_URL
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rag_api import metrics
from rag_api.config import Settings
from rag_api.errors import UpstreamError
from rag_api.logs import emit

logger = logging.getLogger("rag_api.db")

DEPENDENCY = "postgres"
MIGRATIONS = Path(__file__).resolve().parent / "migrations"
# pg_advisory_xact_lock key: any constant that only moks-rag's migrations use.
MIGRATION_LOCK = 7_244_116_031
# Connection pool for the background writes and POST /feedback: two connections are plenty for one
# rag-api replica's log inserts; a write waits at most POOL_WAIT_S for one, then counts as failed
# (the search was answered long ago).
POOL_MAX = 2
POOL_WAIT_S = 5.0
MIGRATE_RETRY_S = 30.0  # while the database does not answer at start-up
RETENTION_EVERY_S = 86_400.0  # QUERY_LOG_RETENTION_DAYS is applied at start-up and then daily
FEEDBACK_GRADES = {"relevant": 2, "partly_relevant": 1, "not_relevant": 0}


def migration_files() -> list[tuple[str, str]]:
    """(version, SQL) of every migration, in order."""
    return [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(MIGRATIONS.glob("[0-9]*.sql"))]


async def migrate(conn: Any) -> list[str]:
    """Apply the migrations this database lacks (an autocommit psycopg AsyncConnection); returns
    those applied."""
    applied: list[str] = []
    async with conn.transaction():
        await conn.execute("select pg_advisory_xact_lock(%s)", (MIGRATION_LOCK,))
        await conn.execute(
            "create table if not exists rag_schema_migrations "
            "(version text primary key, applied_at timestamptz not null default now())"
        )
        cur = await conn.execute("select version from rag_schema_migrations")
        done = {row[0] for row in await cur.fetchall()}
        for version, sql in migration_files():
            if version in done:
                continue
            await conn.execute(sql)
            await conn.execute(
                "insert into rag_schema_migrations (version) values (%s)", (version,)
            )
            applied.append(version)
    return applied


def _json(value: Any) -> str:
    return json.dumps(value, default=str)


class Records:
    """rag-api's writes: the query log (background), feedback (awaited), retention. One per
    process."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pool: Any = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._loops: list[asyncio.Task[Any]] = []
        self.migrated = False
        self._healthy: bool | None = None

    async def start(self) -> None:
        from psycopg_pool import AsyncConnectionPool

        self._pool = AsyncConnectionPool(
            self._settings.database_url,
            min_size=1,
            max_size=POOL_MAX,
            timeout=POOL_WAIT_S,
            kwargs={"autocommit": True},
            open=False,
        )
        # Connects in the background: start-up never waits for PostgreSQL.
        await self._pool.open(wait=False)
        self._loops.append(asyncio.create_task(self._migrate_until_done()))
        if self._settings.query_log_retention_days is not None:
            self._loops.append(asyncio.create_task(self._retention_loop()))

    @property
    def pool(self) -> Any:
        """The connection pool (the model registry reads through it)."""
        return self._pool

    async def close(self) -> None:
        for task in self._loops:
            task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks, timeout=POOL_WAIT_S)
        if self._pool is not None:
            await self._pool.close()

    # --- state -----------------------------------------------------------------------------------

    def _state(self, healthy: bool, error: BaseException | None = None) -> None:
        """Log only when writing starts or stops working, not once per failed row."""
        if healthy != self._healthy:
            self._healthy = healthy
            if healthy:
                emit(logger, "db_writes_ok")
            else:
                emit(logger, "db_writes_failing", level=logging.WARNING, error=type(error).__name__)

    async def _migrate_until_done(self) -> None:
        while True:
            try:
                async with self._pool.connection() as conn:
                    applied = await migrate(conn)
                self.migrated = True
                emit(logger, "db_migrated", applied=applied)
                return
            except Exception as exc:  # noqa: BLE001 - the database may come later
                emit(logger, "db_migrate_deferred", level=logging.WARNING, error=type(exc).__name__)
                await asyncio.sleep(MIGRATE_RETRY_S)

    async def apply_retention(self) -> dict[str, int]:
        """Delete query log and feedback rows older than QUERY_LOG_RETENTION_DAYS; rows deleted."""
        days = self._settings.query_log_retention_days
        deleted: dict[str, int] = {}
        if days is None:
            return deleted
        async with self._pool.connection() as conn:
            for table in ("rag_query_log", "rag_feedback"):
                cur = await conn.execute(
                    f"delete from {table} where at < now() - make_interval(secs => %s)",  # noqa: S608
                    (float(days) * 86_400,),
                )
                deleted[table] = cur.rowcount
        emit(logger, "db_retention", days=days, deleted=deleted)
        return deleted

    async def _retention_loop(self) -> None:
        while True:
            try:
                await self.apply_retention()
            except Exception as exc:  # noqa: BLE001 - tried again tomorrow
                emit(logger, "db_retention_failed", level=logging.WARNING, error=type(exc).__name__)
            await asyncio.sleep(RETENTION_EVERY_S)

    # --- query log -------------------------------------------------------------------------------

    def log_query(self, row: dict[str, Any]) -> None:
        """Write one search in the background; returns at once."""
        task = asyncio.create_task(self._insert_query(row))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _insert_query(self, row: dict[str, Any]) -> None:
        try:
            async with self._pool.connection() as conn:
                await conn.execute(
                    "insert into rag_query_log (request_id, service, endpoint, collection, query, "
                    "top_k, min_dense_score, filters, decisions, results, timings) values "
                    "(%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb)",
                    (
                        row["request_id"],
                        row["service"],
                        row["endpoint"],
                        row["collection"],
                        row["query"],
                        row["top_k"],
                        row.get("min_dense_score"),
                        _json(row["filters"]) if row.get("filters") else None,
                        _json(row.get("decisions") or {}),
                        _json(row.get("results") or []),
                        _json(row.get("timings") or {}),
                    ),
                )
        except Exception as exc:  # noqa: BLE001 - never raised: the search was already answered
            metrics.DB_WRITES.labels(table="rag_query_log", outcome="error").inc()
            self._state(False, exc)
            return
        metrics.DB_WRITES.labels(table="rag_query_log", outcome="ok").inc()
        self._state(True)

    # --- feedback --------------------------------------------------------------------------------

    async def add_feedback(self, row: dict[str, Any]) -> int:
        """Store (or replace) one judgement; raises UpstreamError when the database fails."""
        try:
            async with self._pool.connection() as conn:
                cur = await conn.execute(
                    "insert into rag_feedback (request_id, service, collection, doc_id, chunk_id, "
                    "grade, source, note) values (%s, %s, %s, %s, %s, %s, %s, %s) "
                    "on conflict (request_id, service, doc_id, source) do update set at = now(), "
                    "collection = excluded.collection, chunk_id = excluded.chunk_id, "
                    "grade = excluded.grade, note = excluded.note returning id",
                    (
                        row["request_id"],
                        row["service"],
                        row["collection"],
                        row["doc_id"],
                        row.get("chunk_id"),
                        row["grade"],
                        row["source"],
                        row.get("note"),
                    ),
                )
                found = await cur.fetchone()
        except Exception as exc:
            import psycopg

            metrics.DB_WRITES.labels(table="rag_feedback", outcome="error").inc()
            self._state(False, exc)
            # Not reachable (or no free connection in time: PoolTimeout is one too) -> 503.
            kind = "unavailable" if isinstance(exc, psycopg.OperationalError) else "error"
            raise UpstreamError(
                DEPENDENCY, f"could not store feedback ({type(exc).__name__})", kind=kind
            ) from exc
        metrics.DB_WRITES.labels(table="rag_feedback", outcome="ok").inc()
        self._state(True)
        return int(found[0])


# --- metrics read from the database at scrape time ----------------------------------------------


class EvalMetricsCollector:
    """Exports the eval runs' results on every Prometheus scrape of rag-api, read from
    rag_eval_runs (the eval job is a CronJob: its pods end before any scrape). A short synchronous
    query in the metrics thread; when PostgreSQL does not answer, only rag_api_db_up 0 is exported.

    - rag_eval_recall_at_3{collection}: Recall@3 of the latest "live" run (what searches get with
      rag-api's settings)
    - rag_eval_last_run_timestamp_seconds{collection}: when that run finished
    - rag_eval_recall_at_3_floor{collection}: EVAL_RECALL_FLOORS, the owner's alert floor (absent =
      no alert)
    - rag_api_db_up: 1 when the query ran (also before the first migration), 0 when the database did
      not answer
    - rag_ml_last_run_timestamp_seconds{status}: when the latest training run of each outcome
      (finished, failed) ended (rag_ml_runs; docs/ML.md "Run now")
    - rag_ml_runs_waiting: runs asked for (POST /ml/run) and not started yet
    """

    CONNECT_TIMEOUT_S = 3

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._runs: tuple[list[tuple[str, float]], int] = ([], 0)

    def latest_live(self) -> list[tuple[str, float | None, float]] | None:
        """(collection, Recall@3, finished at in epoch seconds) of the latest live run per
        collection; None when the database does not answer, [] before the table exists."""
        import psycopg
        from psycopg import errors

        try:
            with psycopg.connect(
                self._settings.database_url,
                connect_timeout=self.CONNECT_TIMEOUT_S,
                autocommit=True,
            ) as conn:
                try:
                    rows = conn.execute(
                        "select distinct on (collection) collection, "
                        "(metrics -> 'all' ->> 'recall@3')::float8, extract(epoch from at)::float8 "
                        "from rag_eval_runs where config = 'live' order by collection, at desc"
                    ).fetchall()
                except errors.UndefinedTable:
                    return []
                try:  # its own table (migration 0003): eval metrics do not wait for it
                    ended = conn.execute(
                        "select status, extract(epoch from max(finished_at))::float8 "
                        "from rag_ml_runs where finished_at is not null group by status"
                    ).fetchall()
                    waiting = conn.execute(
                        "select count(*) from rag_ml_runs where status = 'requested'"
                    ).fetchone()
                    self._runs = ([(str(st), float(t)) for st, t in ended], int(waiting[0]))
                except errors.UndefinedTable:
                    self._runs = ([], 0)
        except Exception:  # noqa: BLE001 - exported as rag_api_db_up 0
            return None
        return [(str(c), r, float(t)) for c, r, t in rows]

    def describe(self) -> Iterator[Any]:
        """The metric names, without samples: registering the collector never queries the database
        (without describe(), prometheus_client would call collect() at registration)."""
        from prometheus_client.core import GaugeMetricFamily

        yield GaugeMetricFamily("rag_api_db_up", "")
        yield GaugeMetricFamily("rag_ml_last_run_timestamp_seconds", "", labels=["status"])
        yield GaugeMetricFamily("rag_ml_runs_waiting", "")
        for name in (
            "rag_eval_recall_at_3",
            "rag_eval_last_run_timestamp_seconds",
            "rag_eval_recall_at_3_floor",
        ):
            yield GaugeMetricFamily(name, "", labels=["collection"])

    def collect(self) -> Iterator[Any]:
        from prometheus_client.core import GaugeMetricFamily

        up = GaugeMetricFamily("rag_api_db_up", "1 when rag-api's database answered this scrape")
        latest = self.latest_live()
        up.add_metric([], 0 if latest is None else 1)
        yield up
        recall = GaugeMetricFamily(
            "rag_eval_recall_at_3",
            "Recall@3 of the latest live eval run (rag_eval_runs)",
            labels=["collection"],
        )
        finished = GaugeMetricFamily(
            "rag_eval_last_run_timestamp_seconds",
            "When the latest live eval run finished",
            labels=["collection"],
        )
        for collection, r3, at in latest or []:
            if r3 is not None:
                recall.add_metric([collection], r3)
            finished.add_metric([collection], at)
        yield recall
        yield finished
        floors = GaugeMetricFamily(
            "rag_eval_recall_at_3_floor",
            "The owner's Recall@3 alert floor (EVAL_RECALL_FLOORS)",
            labels=["collection"],
        )
        for collection, floor in sorted(self._settings.eval_recall_floors.items()):
            floors.add_metric([collection], floor)
        yield floors
        ended, waiting = self._runs if latest is not None else ([], 0)
        last = GaugeMetricFamily(
            "rag_ml_last_run_timestamp_seconds",
            "When the latest training run of each outcome ended (rag_ml_runs)",
            labels=["status"],
        )
        for outcome, at in ended:
            last.add_metric([outcome], at)
        yield last
        if latest is not None:
            queued = GaugeMetricFamily(
                "rag_ml_runs_waiting", "Training runs asked for (POST /ml/run), not started yet"
            )
            queued.add_metric([], waiting)
            yield queued


@contextlib.contextmanager
def registered(collector: Any) -> Iterator[None]:
    """Register a collector with the default registry for the duration (one app at a time; tests
    build many)."""
    from prometheus_client import REGISTRY

    REGISTRY.register(collector)
    try:
        yield
    finally:
        REGISTRY.unregister(collector)


async def _migrate_cli(url: str) -> list[str]:
    import psycopg

    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        return await migrate(conn)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args != ["migrate"]:
        print("usage: python -m rag_api.db migrate   (DATABASE_URL)", file=sys.stderr)
        return 2
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        print("set DATABASE_URL", file=sys.stderr)
        return 2
    applied = asyncio.run(_migrate_cli(url))
    print(json.dumps({"applied": applied}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
