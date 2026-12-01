# ML in moks-rag

Four model kinds can each take over one step of a search from its rule, the behaviour rag-api had before: which chunks
are close enough to count (`min_dense_score`), how the dense and sparse lists are fused (`fusion_weights`), which
collection a search that names none reads (`router`), and the order of the results (`ranker`). A model is used only
while it beats its rule on held-out data. This document is how that is decided, from what data, and how to run, read,
override and watch it. The rest of rag-api (API contract, access, observability) is in the [README](../README.md).

## Rules

moks-rag's models follow the rules of moks-cms's (seo-agent `app/seo_ml/`, its docs/seo/ML.md):

- Every model has a **rule fallback**. A version is **active only if it beat its rule on held-out data**, and only for a
  collection that has its own confirmed eval set ([Eval sets](#eval-sets)).
- **Stale means the rule**: a version older than 14 days (two weekly runs) is not used.
- You **override** each model live: `auto` (the activation rule), `rule`, `model`.
- **No training in a request or in rag-api**: CronJob `rag-ml` trains, rag-api only loads.
- Models are **numpy arrays** (npz loaded with `allow_pickle=False`), never pickle.
- **A search never fails because of a model**: it falls back to the rule and says why.

What each kind needs before a version can activate (`GET /ml/models` says, per kind and collection, what it waits for
in the newest version's `notes`):

| Kind | Needs |
| --- | --- |
| `min_dense_score`, `fusion_weights` | the collection's own confirmed eval set ([Eval sets](#eval-sets)), and the collection indexed |
| `router` | confirmed eval sets for two collections or more, and 40 queries per collection in the query log that Haiku attributes to it |
| `ranker` | the collection's confirmed eval set, and 100 `POST /feedback` labels on its logged searches, over more than one day |

## Models

**Model kinds.** Each is a module in `app/src/rag_api/ml/models/` that registers its name, collections, rule and
loader (`ml/kinds.py`) and its trainer (`ml/job.py`). Every kind is judged against its rule the same way
(`ml/judge.py`).

| Kind | Decides | Rule | Trained on |
| --- | --- | --- | --- |
| `min_dense_score` | a cosine floor per collection: chunks less similar than it are dropped, so a question the collection cannot answer gets nothing convincing | no floor (`POST /query`), `DEFAULT_MIN_DENSE_SCORE` (chat) | the collection's eval set ([below](#min_dense_score)) |
| `fusion_weights` | how much the dense list (bge-m3 cosine) and the sparse list (lexical) count when hybrid search fuses them, per collection | plain RRF, both alike | the collection's eval set ([below](#fusion_weights)) |
| `router` (one model, `"*"`) | which collection a search without one (`"auto"`) reads | every collection the caller may read, merged by dense score | the query log labelled by Haiku; judged on every confirmed eval set ([below](#router)) |
| `ranker` | the order of a search's results, per collection | the order the search gave (fused, then reranked) | `POST /feedback` joined to the query log, from 100 labels ([below](#ranker)) |

A request's own value always wins over the model and the rule (`min_dense_score` in the request, `-1` = no floor;
`fusion_weights`, for services with `"eval"`, `[1, 1]` = plain RRF). Every `POST /query` answer says what decided each
step in `ml` (`{"min_dense_score": "model v2", "fusion_weights": "rule"}`; also `"rule (stale model)"`, `"request"`,
`"rule (model failed)"`), the floor it applied in `min_dense_score` and the weights in `fusion_weights`; the query log
stores the same (`decisions`).

### min_dense_score

The trainer asks every question of the collection's eval set (`app/src/rag_api/eval_sets/<collection>.yaml`)
through rag-api as service `rag-ml`, with no floor (`min_dense_score: -1`, never an active model's) and the reranker
off. An answerable question gives the best dense score of its expected documents' chunks; a no-answer question the top
dense score of everything returned. A floor keeps an answer when its score is at least the floor, and rejects a
no-answer question when its top score is under it (nothing comes back).

- **Calibration**, no number chosen by the code: the lowest answer score minus the gap between the two lowest, rounded
  down to 0.01. A floor at the lowest score seen would lose the next answer that scores a little lower; the spacing of
  the two smallest values estimates how far below the smallest the next one may fall.
- **Held out**: leave-one-out, each question judged with the floor calibrated on the others. It **beats the rule** when
  it loses no answer the rule finds (the rule, no floor, loses none) and rejects more no-answer questions than the rule.
  Strict on purpose: one lost answer keeps the rule.
- **Needs** a confirmed eval set of at least 40 questions with at least 6 no-answer ones (moks-cms's rule for its set)
  and two answers found. Collections without one get a `collecting_data` row that says why; today only `cms_content`
  has one (95 questions, 11 no-answer).
- **Metrics** (`GET /ml/models`): the floor, held-out and whole-set counts (answers found and lost, no-answer
  questions rejected, which ones), and `tradeoff`: for each floor between the observed scores, what it would lose and
  reject on the whole set, to choose `DEFAULT_MIN_DENSE_SCORE` by hand if you prefer.

Once active and fresh, every search on that collection without its own floor drops chunks under it, in `POST /query`
and chat alike (in chat the model replaces `DEFAULT_MIN_DENSE_SCORE`). The weekly eval's `live` pass runs with it, so
`rag_eval_recall_at_3` shows its effect. To stop it: `PUT /ml/models/min_dense_score` `{"override": "rule"}`.

### fusion_weights

Hybrid search fuses two candidate lists, dense (bge-m3 cosine) and sparse (lexical), by reciprocal rank fusion. The
rule is plain RRF, both lists alike. The model is Qdrant's weighted RRF (`Rrf` weights, still one query): the candidate
at rank r of a list with weight w scores 1 / (r / w + 1), summed over the lists it is in; weights 1 and 1 are plain
RRF. A weight above 1 lifts its list and flattens its curve, so both weights matter, not only their ratio.

- **Data**: every answerable question of the collection's eval set, asked once through rag-api as `rag-ml` with plain
  RRF (`fusion_weights: [1, 1]`), no floor, the reranker off and `include_fusion_lists`: the dense and sparse lists as
  fused. Fusion is replayed offline for each weight pair; documents are ranked by their best chunk among the top 20
  fused chunks, as `rag_api.eval` ranks them.
- **Replay check**: replaying plain RRF must give every chunk the score Qdrant gave it, and the chosen weights, asked
  of rag-api once more, must give the replayed scores too. Otherwise the job fails and registers nothing: the numbers
  would describe a fusion that is not the one served.
- **Search**: dense and sparse weights each from 1/8 to 8 in powers of two (49 pairs, plain RRF one of them). The best
  pair finds the most questions in the top 3, then has the highest MRR, then lies closest to plain RRF.
- **Held out**: leave-one-out, each question ranked with the pair chosen on the others. It **beats the rule** when,
  held out, it finds more questions in the top 3 than plain RRF by more than chance (McNemar's exact test, one-sided,
  p < 0.05, on the questions only one of the two finds there) and its MRR is not lower. Weights that fit the whole set
  but not each question held out (half the questions need dense, half sparse) keep the rule.
- **Needs** a confirmed eval set, as `min_dense_score` (40 questions, 6 no-answer); today only `cms_content`.
- **Metrics** (`GET /ml/models`): the weights; held-out Recall@1/3/5 and MRR, the McNemar counts and p, which
  questions it gained and lost, the pairs the held-out folds chose; the same on the whole set (in sample); and `grid`,
  Recall@3 and MRR of every pair on the whole set.

Once active and fresh, every search on that collection without weights of its own is fused with them, `POST /query`
and chat alike (`"fusion_weights": [d, s]` in the answer, `"ml": {"fusion_weights": "model v1"}`). If Qdrant refuses
the weights, the search runs with plain RRF and says `"rule (model failed)"`; rag-api logs `ml_fallback` and counts
`rag_api_ml_fallbacks_total`. A query without sparse terms has one list and nothing to weigh. To stop it:
`PUT /ml/models/fusion_weights` `{"override": "rule"}`.

### router

`POST /query` with `"collection": "auto"` names no collection. The rule searches every collection the caller may read,
each with its own floor and fusion, and merges the hits by dense score (a fused score only orders one collection's).
The model is one multinomial logistic regression for every collection (`"*"`) on the query's bge-m3 vector, the one
the search computes anyway: no LLM call and no second embedding per search. When its likeliest collection reaches the
threshold it was trained with (and the caller may read it), only that collection is searched, exactly as a search
naming it; otherwise the rule. Nothing calls `"auto"` yet: it is there for callers that do not know where the answer is.

- **Teacher**: `FAST_LLM_MODEL` (Haiku), asked through rag-api (`POST /eval/route-labels`) which collection answers each
  distinct query of the query log (`rag_query_log`, POST /query and chat): the queries callers really ask, sent to the
  same provider that answers chats. Each is labelled once: `rag_ml_labels` keeps the label under the text's sha256,
  never the text. Queries labelled `none`, or with a collection that has no confirmed eval set, are left out; so are
  texts equal to an eval question.
- **Student**: scikit-learn's `LogisticRegression`, C chosen on its default grid by 5-fold stratified cross-validation
  (no shuffling) on log loss (the probabilities decide the routing), on vectors from `POST /eval/embed`. Stored as
  numpy arrays; rag-api computes the softmax itself, and the trainer stops if it differs from scikit-learn's.
- **Held out**: the answerable questions of the confirmed eval sets, never trained on, each asked of every collection
  (`route: "all"`, the rule) and of the router's likeliest collection only. The threshold comes from leave-one-out:
  each question judged with the threshold chosen on the others, among 0, the midpoints between their probabilities
  and "never" (most questions in the top 3, then the highest MRR, then the highest threshold). It beats the rule as
  every kind does ([fusion_weights](#fusion_weights)): McNemar p < 0.05 on hits at 3, MRR not lower.
- **Needs** confirmed eval sets for at least two collections ([Eval sets](#eval-sets); today only `cms_content`) and
  at least 40 teacher-labelled queries for each of them. Until then a `collecting_data` row says what is missing.
- **Metrics** (`GET /ml/models`): classes, threshold, training queries per collection, how many were labelled this
  run, the student's C, cross-validated log loss and agreement with the teacher, routing accuracy on the eval
  questions, held-out Recall@k, MRR, McNemar, the share of questions routed.

A router that fails (a vector of another size, say) is the rule, `"rule (model failed)"`, counted in
`rag_api_ml_fallbacks_total{kind="router"}`. To stop it: `PUT /ml/models/router` `{"override": "rule"}`.

### ranker

LightGBM's lambdarank, per collection, reorders the results of a search that names its collection (`POST /query` and
chat; not `"auto"`), from features each returned chunk already has: its place, fused, dense and rerank scores, the gap
to the best dense score, its place in its document, how many chunks of its document came back, and the query's length
(`FEATURES`). It never brings back a chunk the search did not return; equal scores keep the search's order, so a model
that learned nothing is the rule. Each source then carries `ranker_score`, and the query log keeps each chunk's place
before the ranker (`position`): the features the next training reads.

- **Data**: `POST /feedback` grades (2 relevant, 1 partly, 0 not) joined to the search they judge in the query log
  (`request_id`, service, collection; a `request_id` logged twice is ambiguous and left out). A document's grade is its
  latest judgement; its chunks in the list carry it. Only judged chunks train, with LightGBM's defaults
  (deterministic).
- **Held out, in time**: forward chaining by day: each search judged by a model trained only on the days before it,
  once those days hold 100 labels (no split ratio is chosen). Metric: NDCG@5 over the search's judged documents, in
  the order of their first chunk (unjudged ones are left out, not counted as irrelevant). It **beats the rule** when
  its NDCG@5 is higher on more searches than chance explains (sign test, one-sided, p < 0.05, `judge.sign_test`) and
  its mean is not lower.
- **Needs** the collection's own confirmed eval set ([Eval sets](#eval-sets)) and at least 100 labels on documents its
  logged searches returned (the ML plan), and judgements on a later day than the first 100. Until then a
  `collecting_data` row says how many there are.
- **Serving**: the trees are stored as numpy arrays and scored in numpy (rag-api's image has no LightGBM), deciding
  every split as LightGBM does, missing values included; the trainer stops if the scores differ from LightGBM's.
- **Metrics** (`GET /ml/models`): held-out NDCG@5 and the rule's, the sign test (better, worse, p), searches, labels,
  days, trees, and each feature's split count.

Nothing sends feedback yet (Open WebUI's thumbs never reach rag-api), so it stays `collecting_data` until a caller does.
A ranker that fails is the rule, `"rule (model failed)"`, counted in `rag_api_ml_fallbacks_total{kind="ranker"}`. To
stop it: `PUT /ml/models/ranker` `{"override": "rule"}`.

## Model or rule (`ml/registry.py`)

Per kind and collection, the same decision as moks-cms's `mlDecision`:

| Override | The model is used when… | Otherwise |
| --- | --- | --- |
| `auto` (no row) | a version is **active** and **fresh** (trained within 14 days) | rule |
| `rule` | never | rule |
| `model` | its newest version with an artifact is fresh, even if it never beat the rule | rule (stale model) |

A collection's own override wins over the kind's `"*"` row. A version whose artifact does not load (checksum, format,
the kind's own checks) is never used: the rule, labelled `rule (model failed to load)`. Without a database every
decision is the rule.

rag-api reads the registry at start-up and then every `ML_REFRESH_SECONDS` (30 s): a cheap query notices new versions,
activations and overrides, and only then are the rows read and the usable versions (active, and the newest one for
`model` overrides) loaded, never during a search. An override set through the API applies at once.

## Eval sets

A collection's eval set is `app/src/rag_api/eval_sets/<collection>.yaml` (format in `rag_api/eval.py`'s docstring):
questions, the documents that answer each (`expected`, any one counts), and no-answer questions the collection must
not answer convincingly. Models learn and are judged on it, so **a set counts only once you confirmed it**:
`status: confirmed` in the file. A draft (`status: draft`) or a file without `status` trains nothing: every model
kind registers `collecting_data` for that collection, saying why (`ml/evalset.py`). A confirmed set also needs at least
40 questions with at least 6 no-answer (moks-cms's rule).

| Collection | Set | Written by | Status |
| --- | --- | --- | --- |
| `cms_content` | `cms_content.yaml`, 95 questions, 11 no-answer | by hand in moks-cms (copied, header says from where) | confirmed |
| `github_repos` | none yet | to draft once repo-index has indexed (its first night on Contabo) | - |
| `seo_intel` | none yet | to draft once seo-agent has synced it | - |
| `sre_knowledge` | none yet | to draft once MOKS SRE writes it again (not deployed on Contabo) | - |

**Drafting** (`python -m rag_api.eval_draft`, CronJob `rag-eval-draft`, suspended). For each collection without a
confirmed set that holds documents, `FAST_LLM_MODEL` (Haiku) drafts the questions through `POST /eval/draft`; rag-api
makes the LLM call with its own LiteLLM key (`rag_api_llm_tokens_total{purpose="eval_draft"}`):

- **answerable**: one question per document, from one chunk of it (chunks chosen by sha256 of the doc_id, not at
  random), worded as a reader would ask and not copied from the passage; `expected` is that document,
  `drafted_from` the chunk. With fewer documents than questions, each document's next chunk in turn.
- **no-answer**: one call shown every doc_id of the collection, asking for near misses on its subject.
- **pool**: each question searched once (no floor, reranker off), its first 5 distinct documents: what you review it
  against. rag-eval's searches are never in the query log.

The counts are yours: `EVAL_DRAFT_ANSWERABLE` and `EVAL_DRAFT_NO_ANSWER` in `deploy/k8s/rag-eval/rag-eval-draft.yaml`
(empty: the job refuses). Draft more than 40 and 6, since review drops some. Run it, then read the log: it is the YAML,
one file per collection after a `# file:` comment.

```bash
kubectl -n rag create job --from=cronjob/rag-eval-draft rag-eval-draft-$(date +%s)   # or Argo CD: Create Job
kubectl -n rag logs job/rag-eval-draft-<n> > drafts.yaml
# by hand, against a port-forwarded rag-api, into the repository:
RAG_EVAL_TOKEN=... python -m rag_api.eval_draft --collection github_repos --answerable 48 --no-answer 8 \
  --out app/src/rag_api/eval_sets
```

**Reviewing** (the rules are on top of every draft): an answerable question stays only if its `expected` document
answers it, and any `pool` document that answers it too joins `expected`; a no-answer question stays only if no
document answers it. Never drop or reword a question because the search misses it: the set measures the search and
must not be tuned to it (pooling the top documents is how the expected answers are completed, not a filter). Then set
`status: confirmed`, `confirmed_by`, `confirmed_at`, and commit the file in a PR. From the next `rag-ml` run on, the
model kinds train and are judged on that collection.

## Data

What the ML layer learns from and is judged by lives in moks-rag's own database **`rag`** on the shared CloudNativePG
cluster (`postgres-db/postgres-cluster`, through PgBouncer in session mode). k8s-deployments creates it, with its own
login role and Secret `rag/postgres-rag-credentials` (`postgres_databases.rag` in `vars/contabo-k3s.tfvars`, with
`secret_name`, because namespace `rag` already holds LiteLLM's `postgres-db-credentials`), when its **Create Contabo
k3s** workflow runs (infrastructure only). rag-api and CronJob rag-eval read `DATABASE_URL` from that Secret's `uri`.
It is optional: without it rag-api runs as before and records nothing.

The database is never in a search's way. rag-api starts and serves while PostgreSQL is down; a search's log row is
written by a background task after the answer, and a failed write is counted (`rag_api_db_writes_total{outcome="error"}`)
and logged once when writing starts or stops working, never raised. Only `POST /feedback` waits for the database, and
answers 503 (`dependency: postgres`) when it does not answer.

| Table | Written by | What |
| --- | --- | --- |
| `rag_query_log` | rag-api, every search (`POST /query`, chat) while `QUERY_LOG_ENABLED`, except `QUERY_LOG_EXCLUDE_SERVICES` | `request_id`, service (the token's owner), endpoint, collection, the query (chat: the standalone search query), `top_k`, floor, filters; `results`: per returned chunk its rank, its place before the ranker (`position`), `doc_id`, collection, chunk, fused, dense, rerank and ranker scores; `decisions` (reranker outcome, forced or not, candidates, what decided the floor, fusion and, for `"auto"`, the route); `timings` |
| `rag_feedback` | `POST /feedback` | grade 2 relevant, 1 partly, 0 not relevant, per search (`request_id`), service, document and `source` |
| `rag_eval_runs` | `rag_api.eval --store` (CronJob rag-eval, weekly) | one row per pass: `live` (rag-api's settings), `rerank-off`, `rerank-on[@N]` with the verdict; metrics, the server's reranker status, the model check |
| `rag_ml_models`, `rag_ml_overrides` | the training job (CronJob rag-ml) and `PUT /ml/models/{kind}` | every trained version with its held-out metrics and the rule's, and the owner's overrides ([ML models](#models)) |
| `rag_ml_labels` | the training job | teacher labels (the router's: which collection answers a query), keyed by the text's sha256, never the text, so no text is labelled twice; delete a kind's rows to label again |

**Training reads features as serving saw them.** A search's scores are stored with it and never recomputed, so a model
trained later learns from what was known at query time. Feedback counts only together with its logged search (same
`request_id`, service and collection): judge your own searches. A judgement of a search that was not logged (query log
off, excluded, past retention) is kept but never used. The eval and training jobs' searches are excluded
(`["rag-eval", "rag-ml"]`): their questions must not become training data.

**Privacy.** `rag_query_log` holds query text: what moks-cms, seo-agent and moks-sre search, and the searches behind
Open WebUI chats. `QUERY_LOG_ENABLED` is `"true"` in `deploy/k8s/rag-api/rag-api.yaml`; `QUERY_LOG_RETENTION_DAYS` is
empty, so rows are kept until you set a number (then rows of both tables older than that are deleted at start-up and
daily). The shared cluster has no backups yet (k8s-deployments `postgres_backups` unset).

**Migrations** are the numbered files in `app/src/rag_api/migrations/`, applied in order, once each
(`rag_schema_migrations`), in one transaction under an advisory lock, by whoever connects first: rag-api at start-up (in
the background, retried until the database answers), the eval job before it stores, or by hand:
`DATABASE_URL=... python -m rag_api.db migrate`. Never edit a released file; add the next number.

**Metrics and alerts.** CronJob pods end before Prometheus scrapes them, so rag-api reads the latest stored live run at
each scrape and exports `rag_eval_recall_at_3{collection}` and `rag_eval_last_run_timestamp_seconds{collection}`, plus
`rag_api_db_up` and your floors (`EVAL_RECALL_FLOORS`) as `rag_eval_recall_at_3_floor{collection}`. Alerts (k8s-deployments
`deploy/minikube/observability/prometheus/files/alerts.yml`, group `rag-data`):

| Alert | When |
| --- | --- |
| `RagEvalNotRunning` | no live eval run stored for 14 days (twice the weekly schedule) |
| `RagEvalRecallBelowFloor` | the latest live Recall@3 is under your floor; never without `EVAL_RECALL_FLOORS` |
| `RagDatabaseUnreachable` | rag-api has a `DATABASE_URL` but the database has not answered its scrapes for 15 minutes |
| `RagDataLayerFailing` | rows of a table failed to be written in the last hour |

**Reading it:** pgAdmin (`https://jithendar.com/postgres/`, database `rag`), or

```bash
kubectl -n postgres-db exec -it "$(kubectl -n postgres-db get cluster postgres-cluster -o jsonpath='{.status.currentPrimary}')" \
  -c postgres -- psql -d rag -c "select at, collection, config, metrics->'all'->>'recall@3' as r3, verdict->'verdict'->>'decision' as verdict from rag_eval_runs order by at desc limit 12"
```

## Training (CronJob `rag-ml`)

`python -m rag_api.ml` in the **rag-ml image** (Dockerfile target `ml`: rag-api's image plus scikit-learn and LightGBM,
with LightGBM's OpenMP runtime `libgomp1`; tag `<sha>-ml` in the `moks-rag-api` package). It runs every Sunday at
06:17 UTC, an hour after rag-eval, and applies pending migrations first. Each trainer trains per collection, evaluates
the model and its rule on held-out data, and stores the version with `train.register()`, which applies the rule in one
place:

| Status (`rag_ml_models.status`) | Meaning |
| --- | --- |
| `activated` | beat the rule, has an artifact and the collection has an eval set: searches use it |
| `rule_kept` | did not beat the rule |
| `fallback_to_rule` | did not activate while a previous version was active: that one is switched off at once |
| `collecting_data` | too little data to train (the version's `notes` say how much) |
| `no_eval_set` | beat the rule, but the collection has no eval set of its own |

A trainer that fails does not stop the others; the job then exits 1. Needs `DATABASE_URL` (exits 2 without) and, for
trainers that ask rag-api, the token of service `rag-ml` (`scripts/issue-service-token.sh rag-ml`). Run it now:
Argo CD → `moks-rag-ml` → CronJob `rag-ml` → ⋮ → Create Job, or
`kubectl -n rag create job --from=cronjob/rag-ml rag-ml-$(date +%s)`.

To run it at once from the API instead: [Run now](#run-now).

## Run now

`POST /ml/run` (a service with `"ml"`, or rag-admin) asks for a training run without waiting for Sunday:

```bash
curl -s -X POST -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"kinds": ["fusion_weights"]}' http://127.0.0.1:8000/ml/run     # {} = every kind
```

rag-api only records the request (`rag_ml_runs`, status `requested`) and answers 202: it never trains, and nothing in
it may create Jobs. CronJob `rag-ml-requests` (`deploy/k8s/rag-ml/rag-ml-requests.yaml`, every minute, the rag-ml
image) takes it: when no run is in progress, it marks it `running` and trains the kinds asked for in its own pod, then
`finished` or `failed`, with the job's report in `summary`. With nothing waiting, its pod prints one line and ends.

- While a request waits, asking again returns that one (`queued: false`), its kinds unchanged.
- One run at a time (a PostgreSQL advisory lock): the weekly run waits for a requested one; a request waits for the
  weekly one, a minute at a time.
- The weekly run (CronJob `rag-ml`) is recorded too, `requested_by: schedule`.
- A run whose pod died stays `running` until the next run marks it `failed` ("its runner stopped before finishing").
- `GET /ml/models` lists the latest ten runs in `runs`. Suspend `rag-ml-requests` to stop serving requests; they are
  still recorded.

## Reading and overriding

With the rag-admin token, or a service whose access rule has `"ml": true`:

```bash
kubectl -n rag port-forward svc/rag-api 8000:8000 &
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/ml/models | python3 -m json.tool
curl -s -X PUT -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"override": "rule", "collection": "*"}' http://127.0.0.1:8000/ml/models/<kind>
```

`GET` lists every kind and collection: the decision (`mode`, `label`, `version`, `reason`), the override and who set
it, the newest version and the last eight with their metrics and the rule's. Kinds found in the database that this
rag-api does not know are listed as `unknown_kinds`, never used. Everything ML at once: suspend CronJob `rag-ml`; after
14 days every model is stale and every search uses its rule.

moks-cms shows the same in Settings → AI & models → ML & retrieval (the moks-rag card): each model's decision and why,
its override, the latest runs and Run now. Its token's access rule has `"ml"`.

## Metrics and alerts

rag-api exports, on its metrics port (Prometheus job `rag-api`):

| Metric | Meaning |
| --- | --- |
| `rag_ml_model_in_use{model,collection}` | 1 when searches use the model, 0 when they use its rule |
| `rag_ml_metric{model,collection,metric}` | the held-out metrics of the version in use (or the newest): `held_out_<name>` (`recall@3`, `mrr`, `ndcg@5`, `mcnemar_p`, ...) and its rule's, `rule_held_out_<name>` |
| `rag_ml_version_age_seconds{model,collection}` | the age of that version (stale at 14 days) |
| `rag_ml_fallback{model,collection,reason}` | 1 while a model that should be used is not: `stale`, `load_failed`, `no_longer_beats_rule` (a run switched the active version off). Absent when you chose the rule |
| `rag_api_ml_decisions_total{kind,collection,mode}` | searches, by what decided each step: `model`, `rule`, `request` |
| `rag_api_ml_fallbacks_total{kind,collection}` | searches where a model failed at search time and the rule answered |
| `rag_ml_last_run_timestamp_seconds{status}`, `rag_ml_runs_waiting` | when the latest `finished` and `failed` runs ended; requests not started yet |

The first four come from the registry rag-api holds in memory, so a scrape never waits for the database; the last two
are read from the database at each scrape, like `rag_eval_*`.

Alerts (k8s-deployments, `deploy/minikube/observability/prometheus/files/alerts.yml`, group `rag-ml`):

| Alert | Fires when |
| --- | --- |
| `RagMlModelFallback` | `rag_ml_fallback` is 1 for an hour: a model that beat its rule is not used |
| `RagMlSearchFallbacks` | a model failed during searches in the last hour (`rag_api_ml_fallbacks_total`) |
| `RagMlRunFailed` | the latest training run failed (newer than the latest finished one) |

## When an alert fires

- **RagMlModelFallback, `stale`**: the weekly run has not refreshed the model for 14 days. `kubectl -n rag get jobs
  -l app=rag-ml` and the latest runs (`GET /ml/models` → `runs`); fix what failed, then `POST /ml/run`.
- **RagMlModelFallback, `load_failed`**: the version's artifact does not load in this rag-api (its `decision.reason`
  says why: checksum, format, the kind's checks). `POST /ml/run` trains a new one; until then the rule answers.
- **RagMlModelFallback, `no_longer_beats_rule`**: the latest run trained a version that did not beat the rule, so the
  previous one was switched off. Read that version's `notes` and metrics. If the rule is what you want, set the override
  to `rule` and the alert stops.
- **RagMlSearchFallbacks**: rag-api's log has an `ml_fallback` event per failed search with the reason
  (`kubectl -n rag logs deploy/rag-api -c rag-api | grep ml_fallback`). `PUT /ml/models/<kind> {"override": "rule"}`
  stops the model at once.
- **RagMlRunFailed**: the run's `error` or the failed trainer in its `summary` (`GET /ml/models` → `runs[0]`), and its
  pod's log (`kubectl -n rag logs job/<job>`; the job of a requested run is `rag-ml-requests-<n>`).
