-- Training runs (docs/ML.md "Run now"): the weekly CronJob rag-ml's, and those asked for with POST /ml/run, which
-- CronJob rag-ml-requests picks up within a minute. rag-api never starts a run itself; it only records the request.
-- status: requested (waiting), running, finished (every trainer ran), failed (a trainer failed, or the run stopped
-- before finishing: its runner died; the next run marks it). kinds: empty = every kind.
create table rag_ml_runs (
    id bigserial primary key,
    requested_at timestamptz not null default now(),
    requested_by text not null,
    kinds text[] not null default '{}',
    status text not null default 'requested' check (status in ('requested', 'running', 'finished', 'failed')),
    started_at timestamptz,
    finished_at timestamptz,
    runner text,
    summary jsonb,
    error text
);
create index rag_ml_runs_requested_at on rag_ml_runs (requested_at desc);
-- At most one request waits: asking again while one waits returns that one.
create unique index rag_ml_runs_one_waiting on rag_ml_runs (status) where status = 'requested';
