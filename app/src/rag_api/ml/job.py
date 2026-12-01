"""The training job: python -m rag_api.ml [--kind K ...] (CronJob rag-ml, the rag-ml image), and
python -m rag_api.ml --requested (CronJob rag-ml-requests, every minute): the run POST /ml/run asked
for, if one waits (ml/runs.py). Each run is a rag_ml_runs row; one runs at a time.

Runs every registered trainer, one after the other; each trains its model per collection, evaluates
it and the rule on held-out data, and stores the result with train.register(), which decides what is
active. A trainer that fails does not stop the others; the job then ends with exit status 1. Nothing
here runs in rag-api: rag-api only loads the stored versions (registry.py).

Environment: DATABASE_URL (Secret postgres-rag-credentials; required), RAG_URL and RAG_ML_TOKEN
(service rag-ml: reads every collection, "eval") for trainers that ask rag-api, e.g. to embed the
eval questions or run them. The report is one JSON document on stdout, a summary on stderr.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from rag_api.config import Settings


@dataclass
class JobContext:
    conn: Any  # psycopg AsyncConnection, autocommit, migrations applied
    settings: Settings
    rag: httpx.AsyncClient | None  # rag-api as service rag-ml, when RAG_ML_TOKEN is set


Trainer = Callable[[JobContext], Awaitable[list[dict[str, Any]]]]  # register() results
TRAINERS: dict[str, Trainer] = {}


def register_trainer(kind: str, trainer: Trainer) -> Trainer:
    if kind in TRAINERS and TRAINERS[kind] is not trainer:
        raise ValueError(f"a trainer for {kind!r} is registered twice")
    TRAINERS[kind] = trainer
    return trainer


async def run_trainers(ctx: JobContext, kinds: list[str] | None = None) -> dict[str, Any]:
    unknown = sorted(set(kinds or []) - set(TRAINERS))
    if unknown:
        raise SystemExit(f"no trainer for {unknown} (implemented: {sorted(TRAINERS)})")
    report: dict[str, Any] = {"trainers": {}, "failed": []}
    for name, trainer in TRAINERS.items():
        if kinds and name not in kinds:
            continue
        started = time.perf_counter()
        try:
            results = await trainer(ctx)
            report["trainers"][name] = {"results": results}
        except Exception as exc:  # noqa: BLE001 - the other trainers still run
            report["failed"].append(name)
            report["trainers"][name] = {"error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        report["trainers"][name]["seconds"] = round(time.perf_counter() - started, 2)
    if not TRAINERS:
        report["note"] = "no model kind is implemented yet: nothing to train"
    return report


async def run(
    kinds: list[str] | None, database_url: str, *, requested: bool = False
) -> dict[str, Any]:
    """One run. Scheduled (requested=False): waits for any run in progress, then trains `kinds`
    (None = all). Requested: only when no run is in progress and one waits in rag_ml_runs; its
    kinds. The report says `idle` when there was nothing to do."""
    import psycopg

    import rag_api.ml.models  # noqa: F401 - registers the kinds and their trainers
    from rag_api.db import migrate
    from rag_api.ml import runs

    settings = Settings(database_url=database_url)
    token = os.environ.get("RAG_ML_TOKEN", "")
    url = os.environ.get("RAG_URL", "http://rag-api.rag.svc.cluster.local:8000")
    async with await psycopg.AsyncConnection.connect(database_url, autocommit=True) as conn:
        applied = await migrate(conn)
        if not await runs.lock(conn, wait=not requested):
            return {"idle": "a training run is in progress; the request waits", "failed": []}
        try:
            stopped = await runs.mark_orphans(conn)
            if requested:
                row = await runs.claim(conn)
                if row is None:
                    return {"idle": "no run requested", "failed": []}
                kinds = row["kinds"] or None
            else:
                row = await runs.start_scheduled(conn, kinds or [])
            rag = (
                httpx.AsyncClient(
                    base_url=url.rstrip("/"),
                    headers={"Authorization": f"Bearer {token}", "X-Service-Name": "rag-ml"},
                    timeout=60,
                )
                if token
                else None
            )
            try:
                report = await run_trainers(JobContext(conn, settings, rag), kinds)
            except BaseException as exc:
                await runs.finish(conn, row["id"], None, f"{type(exc).__name__}: {exc}"[:500])
                raise
            finally:
                if rag is not None:
                    await rag.aclose()
            report["migrations_applied"] = applied
            report["run"] = {"id": row["id"], "requested_by": row["requested_by"]}
            if stopped:
                report["orphans_marked_failed"] = stopped
            await runs.finish(conn, row["id"], report, None)
            return report
        finally:
            await runs.unlock(conn)


def summary(report: dict[str, Any]) -> list[str]:
    lines = [report["note"]] if report.get("note") else []
    for name, outcome in report.get("trainers", {}).items():
        if "error" in outcome:
            lines.append(f"{name}: FAILED: {outcome['error']}")
            continue
        for r in outcome.get("results", []):
            lines.append(f"{name} {r['collection']}: {r['version']} {r['status']}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kind", action="append", help="only this model kind (repeatable)")
    parser.add_argument(
        "--requested", action="store_true", help="the run POST /ml/run asked for, if one waits"
    )
    args = parser.parse_args(argv)
    database_url = os.environ.get("DATABASE_URL", "")
    if not database_url:
        print("rag-ml: set DATABASE_URL (Secret rag/postgres-rag-credentials)", file=sys.stderr)
        return 2
    report = asyncio.run(run(args.kind, database_url, requested=args.requested))
    if "idle" in report:  # every minute: one line, not a report
        print(f"rag-ml: {report['idle']}", file=sys.stderr)
        return 0
    print(json.dumps(report, indent=2, default=str))
    for line in summary(report):
        print(line, file=sys.stderr)
    return 1 if report["failed"] else 0
