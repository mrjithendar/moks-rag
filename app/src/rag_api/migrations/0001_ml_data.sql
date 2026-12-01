-- moks-rag's ML data (docs/ML.md "Data"). Applied once by rag_api.db.migrate; never edit after release, add a file.

-- One row per search rag-api answered (POST /query, chat), when QUERY_LOG_ENABLED: what was asked, what came back
-- with the scores serving saw, and which rule or model decided each step. Training reads these features as they
-- were at query time, never recomputed later. request_id is the caller's X-Request-ID or rag-api's own: not unique.
create table rag_query_log (
    id bigserial primary key,
    at timestamptz not null default now(),
    request_id text not null,
    service text not null,
    endpoint text not null,
    collection text not null,
    query text not null,
    top_k integer not null,
    min_dense_score real,
    filters jsonb,
    decisions jsonb not null default '{}',
    results jsonb not null default '[]',
    timings jsonb not null default '{}'
);
create index rag_query_log_at on rag_query_log (at);
create index rag_query_log_request on rag_query_log (request_id);
create index rag_query_log_collection_at on rag_query_log (collection, at);

-- Relevance judgements (POST /feedback): grade 2 relevant, 1 partly relevant, 0 not relevant. Training joins them to
-- rag_query_log on request_id, service and collection; feedback for a search that was not logged is never used.
create table rag_feedback (
    id bigserial primary key,
    at timestamptz not null default now(),
    request_id text not null,
    service text not null,
    collection text not null,
    doc_id text not null,
    chunk_id text,
    grade smallint not null check (grade between 0 and 2),
    source text not null,
    note text,
    unique (request_id, service, doc_id, source)
);
create index rag_feedback_at on rag_feedback (at);

-- Every trained version of every model, with its held-out metrics and the rule's on the same rows. A version is
-- active only if it beat the rule; at most one active version per kind and collection.
create table rag_ml_models (
    id bigserial primary key,
    kind text not null,
    collection text not null,
    version text not null,
    trained_at timestamptz not null default now(),
    validated_at timestamptz,
    n_samples integer not null default 0,
    metrics jsonb not null default '{}',
    rule_metrics jsonb not null default '{}',
    beats_rule boolean not null default false,
    active boolean not null default false,
    status text not null default 'trained',
    eval_set text,
    eval_set_sha256 text,
    image text,
    artifact bytea,
    artifact_sha256 text,
    notes text,
    reviewed_by text,
    reviewed_at timestamptz,
    unique (kind, collection, version)
);
create unique index rag_ml_models_one_active on rag_ml_models (kind, collection) where active;

-- The owner's override per model: auto (the activation rule), rule, model. collection '*' = every collection; a row
-- for one collection wins over it.
create table rag_ml_overrides (
    kind text not null,
    collection text not null default '*',
    mode text not null check (mode in ('auto', 'rule', 'model')),
    updated_by text not null,
    updated_at timestamptz not null default now(),
    primary key (kind, collection)
);

-- One row per pass of rag_api.eval --store (CronJob rag-eval): config "live" is what searches get now (rag-api's
-- own settings); rerank-off / rerank-on[@N] are the reranker comparison, with its verdict on the on-passes. rag-api
-- exports the latest live Recall@3 per collection as rag_eval_recall_at_3.
create table rag_eval_runs (
    id bigserial primary key,
    run_id uuid not null,
    at timestamptz not null default now(),
    collection text not null,
    eval_set text not null,
    eval_set_sha256 text not null,
    config text not null,
    k integer[] not null,
    top_k integer not null,
    metrics jsonb not null,
    verdict jsonb,
    server jsonb,
    model_check jsonb,
    job text
);
create index rag_eval_runs_latest on rag_eval_runs (collection, config, at desc);
