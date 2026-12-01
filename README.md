# `moks-rag` — Hybrid RAG Platform for Hetzner k3s

Production, CPU-only Hybrid RAG platform deployed in the `rag` namespace for `jithendar.com`, on the Contabo k3s cluster (amd64) and, until it is retired, mk4 on Hetzner k3s (arm64 CAX nodes), managed via GitHub Actions, ArgoCD, and Istio (`STRICT` mTLS).

## Architecture

All components run in the `rag` namespace and communicate over internal Kubernetes DNS (`*.rag.svc.cluster.local`). Only `rag-api` (`https://jithendar.com/rag`), `open-webui` (`https://jithendar.com/chat`), Qdrant's REST port with its Web UI (`https://jithendar.com/qdrant`, behind Qdrant's API key, see [Browsing Qdrant](#browsing-qdrant)) and LiteLLM with its Admin UI (`https://jithendar.com/llm`, behind LiteLLM's own keys and sign-in, see [LiteLLM Admin UI](#litellm-admin-ui)) are exposed through the Istio ingress gateway (`istio-ingress/public`); every other backend service is strictly `ClusterIP`-only.

| Component | Image / Chart | Internal Endpoint | Purpose |
| --- | --- | --- | --- |
| `bge-m3` | `ollama/ollama:0.40.16` (`bge-m3:567m`) | `http://bge-m3.rag.svc.cluster.local:8001` (and `:11434`) | 1024-dim dense embeddings on CPU (amd64 or arm64; migrated from `embeddings` namespace) |
| `qdrant` | Helm `qdrant/qdrant` chart `1.20.2` (ArgoCD multi-source) | `http://qdrant.rag.svc.cluster.local:6333` | Vector store (`15Gi` PVC; 3 aliases over versioned dense+sparse collections, see [Index versions](#index-versions)) |
| `docling-serve` | `ghcr.io/docling-project/docling-serve-cpu` 1.39.0, pinned by digest | `http://docling-serve.rag.svc.cluster.local:5001` | Document parsing (PDF/DOCX/HTML -> Markdown via its async API, 2–4Gi RAM); Web UI at `jithendar.com/docling` behind the gateway's login |
| `litellm` | `ghcr.io/berriai/litellm` 1.112.0.dev2, pinned by digest | `http://litellm.rag.svc.cluster.local:4000/v1` | OpenAI-compatible proxy: `claude-sonnet-5-5` & `claude-haiku-5-5` (rag-api), `cms-claude-sonnet-latest`, `ops-claude-haiku-latest` (jithendar.com's gateway, moks-cms D-109) and UI-added models, all database models (PostgreSQL `litellm` on the shared CloudNativePG cluster); counters and model-change broadcast on the shared Valkey (database 8); Admin UI at `jithendar.com/llm/ui` |
| `rag-api` | `ghcr.io/mrjithendar/moks-rag-api:<sha>` | `http://rag-api.rag.svc.cluster.local:8000` (metrics `:9464`) | Custom FastAPI orchestrator (`root_path="/rag"`) |
| `open-webui` | `ghcr.io/open-webui/open-webui`, pinned by digest | `http://open-webui.rag.svc.cluster.local:80` | Chat UI (`2Gi` PVC) pointing at `rag-api` `/v1` |

### Collections & Virtual Models

| Open WebUI Virtual Model | Qdrant Collection | Vectors | Intended Consumer |
| --- | --- | --- | --- |
| `moks-sre` | `sre_knowledge` | `dense` (1024 cosine) + `sparse` (BM25/IDF) | `moks-sre` runbooks & incidents |
| `moks-cms` | `cms_content` | `dense` (1024 cosine) + `sparse` (BM25/IDF) | `moks-cms` articles & webhook sync |
| `moks-seo-agent` | `seo_intel` | `dense` (1024 cosine) + `sparse` (BM25/IDF) | `moks-seo-agent` audits & SERP intel |
| `mrjithendar-repos` | `github_repos` | `dense` (1024 cosine) + `sparse` (BM25/IDF) | the GitHub repositories' documentation, nightly ([Indexing the GitHub repositories](#indexing-the-github-repositories)) |

---

## Repository Layout

```text
moks-rag/
├── app/                                 # FastAPI rag-api service, Dockerfile, pytest suite
│   ├── src/rag_api/
│   │   ├── main.py        # endpoints, error mapping
│   │   ├── auth.py        # per-service tokens, access rules, access log
│   │   ├── store.py       # Qdrant: aliases, index versions, document replacement, hybrid search
│   │   ├── indexer.py     # chunk -> embed -> write, unchanged skip, rebuilds
│   │   ├── chunking.py    # Markdown-section chunks with heading paths
│   │   ├── sparse.py      # Unicode + stemmed BM25-style sparse terms
│   │   ├── embeddings.py  # bge-m3 (Ollama /api/embed)
│   │   ├── docling.py     # docling-serve async conversion
│   │   ├── llm.py         # LiteLLM, streams checked before answering
│   │   ├── prompts.py     # fixed system prompt, documents as data in the user turn
│   │   ├── rerank.py      # optional int8 cross-encoder (off), switchable per search for the eval
│   │   ├── rerank_check.py        # python -m rag_api.rerank_check: int8 file vs fp32 scores on this CPU
│   │   ├── rerank_reference.json  # the fp32 scores it compares with (scripts/rerank_reference.py)
│   │   ├── metrics.py     # Prometheus
│   │   ├── repo_index.py  # python -m rag_api.repo_index (CronJob repo-index)
│   │   ├── playground/    # Docling Playground: API, conversion jobs, web page (static/)
│   │   ├── eval.py        # python -m rag_api.eval (CronJob rag-eval)
│   │   ├── eval_draft.py  # python -m rag_api.eval_draft: eval-set drafts (CronJob rag-eval-draft)
│   │   ├── drafting.py    # what POST /eval/draft asks FAST_LLM_MODEL, and how its reply is read
│   │   ├── eval_sets/     # question sets shipped in the image (cms_content.yaml); README "Eval sets"
│   │   ├── db.py          # database rag: migrations, query log, feedback, eval metrics (README "ML data")
│   │   ├── migrations/    # numbered SQL files, applied once each
│   │   └── ml/            # models (README "ML models"): registry (rag-api), train + job (python -m rag_api.ml)
│   ├── scripts/           # rerank_reference.py (by hand, when the reranker model changes)
│   ├── tests/             # unit and API tests; e2e/ (browser), frontend/ (node), integration/ (live docling)
│   ├── Dockerfile          # targets runtime (rag-api, the default) and ml (the rag-ml image)
│   ├── pyproject.toml
│   ├── requirements.txt
│   └── requirements-ml.txt # the rag-ml image's extra: scikit-learn, LightGBM
├── deploy/
│   ├── k8s/                             # one Kustomize folder per component, each its own Argo CD Application
│   │   ├── kustomization.yaml   # all folders in one render: what mk4's moks-rag-stack syncs
│   │   ├── namespace/           # the rag namespace + namespace-wide mesh policies (mesh.yaml)
│   │   ├── bge-m3/
│   │   ├── docling-serve/       # docling-serve.yaml + routing.yaml (/docling)
│   │   ├── litellm/             # LiteLLM (no config models: every model is added in the UI) + routing.yaml (/llm)
│   │   ├── rag-api/             # rag-api.yaml + routing.yaml (/rag)
│   │   ├── rag-api-image/       # the rag-api image tag (Kustomize Component), bumped by CI, used by rag-api and repo-index
│   │   ├── open-webui/          # open-webui.yaml + routing.yaml (/chat)
│   │   ├── qdrant/              # Qdrant's routing.yaml (/qdrant); Qdrant itself is the Helm chart in moks-rag-qdrant
│   │   ├── repo-index/          # what to index from GitHub + the nightly CronJob
│   │   ├── rag-eval/            # the retrieval evaluation CronJob (weekly; also started by hand)
│   │   ├── rag-ml/              # the training CronJob (rag-ml image, weekly)
│   │   ├── rag-secrets.sealed-secret.yaml.template
│   │   └── rag-secrets.external-secret.yaml.template
│   ├── k8s-contabo/
│   │   ├── bge-m3/                      # deploy/k8s/bge-m3 with Contabo's StorageClass (local-path)
│   │   └── kustomization.yaml           # retired with moks-rag-stack on Contabo; delete once that run is done
│   └── argocd/                          # ArgoCD AppProject + one Application per component + Qdrant Helm values
│       ├── ci-rbac.yaml
│       ├── project.yaml
│       ├── check_apps.py                # CI: every object of deploy/k8s in exactly one Application
│       ├── namespace-app.yaml, bge-m3-app.yaml, docling-serve-app.yaml, litellm-app.yaml,
│       │   rag-api-app.yaml, repo-index-app.yaml, rag-eval-app.yaml, rag-ml-app.yaml, open-webui-app.yaml
│       ├── qdrant-app.yaml
│       ├── qdrant-values.yaml
│       └── qdrant-values-contabo.yaml  # local-path instead of hcloud-volumes
├── scripts/
│   └── issue-service-token.sh           # give one caller its own token (README "Access")
└── .github/workflows/
    ├── build-and-deploy.yaml            # Lint/test (+ image build on PRs) -> multi-arch GHCR push -> Kustomize tag bump
    └── deploy-argocd-apps.yaml          # Validate & apply ArgoCD AppProject/Applications to k3s
```

---

## Step-by-Step Bootstrap on Hetzner k3s

Set your kubeconfig first:

```bash
export KUBECONFIG=/path/to/kubeconfig-hetzner
```

### 1. Create the `rag` Namespace & `rag-secrets`

Never commit plaintext secrets. Choose **one** option below:

**Option A — Out-of-band `kubectl` Secret (fastest bootstrap):**

```bash
kubectl apply -f deploy/k8s/namespace/namespace.yaml

export ANTHROPIC_API_KEY="sk-ant-..."
export QDRANT_API_KEY="$(openssl rand -hex 32)"
export LITELLM_MASTER_KEY="sk-litellm-$(openssl rand -hex 24)"
export LITELLM_SALT_KEY="sk-$(openssl rand -hex 32)"      # never change it later (LiteLLM Admin UI > Operational warnings)
export LITELLM_UI_USERNAME="<your admin name, not admin>"
export LITELLM_UI_PASSWORD="$(openssl rand -hex 24)"
export RAG_BEARER_TOKEN="$(openssl rand -hex 32)"
export WEBUI_SECRET_KEY="$(openssl rand -hex 32)"

kubectl -n rag create secret generic rag-secrets \
  --from-literal=ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY}" \
  --from-literal=QDRANT_API_KEY="${QDRANT_API_KEY}" \
  --from-literal=LITELLM_MASTER_KEY="${LITELLM_MASTER_KEY}" \
  --from-literal=LITELLM_SALT_KEY="${LITELLM_SALT_KEY}" \
  --from-literal=LITELLM_UI_USERNAME="${LITELLM_UI_USERNAME}" \
  --from-literal=LITELLM_UI_PASSWORD="${LITELLM_UI_PASSWORD}" \
  --from-literal=RAG_BEARER_TOKEN="${RAG_BEARER_TOKEN}" \
  --from-literal=WEBUI_SECRET_KEY="${WEBUI_SECRET_KEY}" \
  --dry-run=client -o yaml | kubectl apply -f -
```

Two optional keys are added later by `scripts/issue-service-token.sh` (see [Access](#access-per-service-tokens)):
`RAG_SERVICE_TOKENS` (JSON, one token per calling service) and `OPEN_WEBUI_RAG_TOKEN`. LiteLLM's database URL is not in
`rag-secrets`: k8s-deployments' Terraform writes Secret `rag/postgres-db-credentials` ([First deployment](#first-deployment)).

**Option B — GitOps with SealedSecrets / External Secrets Operator:**

- Use `deploy/k8s/rag-secrets.sealed-secret.yaml.template` with `kubeseal`, or `deploy/k8s/rag-secrets.external-secret.yaml.template` with Vault ESO, then put the generated file in `deploy/k8s/namespace/` and list it in `deploy/k8s/namespace/kustomization.yaml`.

### 2. Wire `jithendar.com/rag` and `jithendar.com/chat` in the Edge Gateway

In your cluster edge chart (`k8s-deployments/deploy/minikube/istio/edge/values.yaml`), add five delegates under `root.delegates` so the shared `istio-ingress/jithendar-com` root VirtualService delegates `/rag`, `/chat`, `/qdrant`, `/docling` and `/llm`, and a gateway login for `/docling` (see [Browsing docling-serve](#browsing-docling-serve)):

```yaml
root:
  delegates:
    - {name: rag, prefix: /rag, to: rag/rag-api}     # <-- add
    - {name: chat, prefix: /chat, to: rag/open-webui} # <-- add
    - {name: qdrant, prefix: /qdrant, to: rag/qdrant} # <-- add
    - {name: docling, prefix: /docling, to: rag/docling-serve} # <-- add
    - {name: llm, prefix: /llm, to: rag/litellm}     # <-- add
basicAuth:
  - {name: docling, prefix: /docling, from: rag/docling-ui-auth} # <-- add
```

> **Open WebUI under `/chat`:** its prebuilt SvelteKit frontend assumes `/`. `deploy/k8s/open-webui/open-webui.yaml`'s `patch_subpath.py` rewrites it at start-up and then verifies the result: if a new Open WebUI build no longer matches, the container refuses to start (visible in Argo CD) instead of serving a `/chat` that loads nothing. The image is pinned by digest for that reason.

### 3. Apply ArgoCD `AppProject` and `Application`s (Manual or via GitHub Actions)

**Option A — Automated via `.github/workflows/deploy-argocd-apps.yaml`:**

The workflow deploys to the Contabo k3s cluster. Its API only answers the administrators' addresses, so the job reaches
it through an SSH tunnel (`.github/actions/contabo-k3s-api`). The tunnel logs in as user `kube-tunnel`, which can only
forward to the API. The job then signs in as the least-privilege ServiceAccount `argocd/github-rag-argocd-deployer`
(`deploy/argocd/ci-rbac.yaml`). Nothing is set by hand: mrjithendar/k8s-deployments → Actions → **Contabo k3s CI
access** (`contabo-k3s/ci-access.yml` there) applies `ci-rbac.yaml` and writes the secrets `CONTABO_K3S_SSH_KEY`,
`CONTABO_K3S_SSH_HOST`, `CONTABO_K3S_CA_DATA` and `CONTABO_K3S_ARGOCD_TOKEN` here. Run it again after the cluster's
control plane is rebuilt.

Pushing changes under `deploy/argocd/**` to `main` (or triggering `Deploy ArgoCD Applications` via `workflow_dispatch`) validates and applies `project.yaml` and every `deploy/argocd/*-app.yaml`, refreshes ArgoCD, and checks `Synced`/`Healthy` status.

Each component is its own Application: `moks-rag-namespace` (the namespace and its mesh policies), `moks-rag-bge-m3`,
`moks-rag-docling-serve`, `moks-rag-litellm`, `moks-rag-api`, `moks-rag-repo-index`, `moks-rag-eval` (the
retrieval evaluation, [below](#retrieval-evaluation)), `moks-rag-ml` (the training job, [ML models](#ml-models)),
`moks-rag-open-webui` and `moks-rag-qdrant` (the Helm chart plus
`deploy/k8s/qdrant`, its route). They replaced the single `moks-rag-stack`: the
workflow deletes that one first, after removing its finalizer, so nothing it ran is deleted and the new Applications
adopt the running objects. The delete needs the rule in `ci-rbac.yaml` that allows deleting `moks-rag-stack` (and no
other Application): run **Contabo k3s CI access** once after this change reaches `main`, then this workflow. mk4 keeps its
own `moks-rag-stack`, which syncs `deploy/k8s` (all folders in one render); `deploy/argocd/check_apps.py` fails CI when
that render and the Applications' renders hold different objects.

Deleting a component's Application deletes what it runs, except the `rag` Namespace and Open WebUI's claim
`open-webui-data`, which carry `argocd.argoproj.io/sync-options: Delete=false`.

**Option B — Manual `kubectl apply`:**

```bash
kubectl apply -f deploy/argocd/project.yaml
for f in deploy/argocd/*-app.yaml; do kubectl apply -f "$f"; done
```

On a cluster that still has `moks-rag-stack`, retire it first, without deleting what it runs:

```bash
kubectl -n argocd patch application moks-rag-stack --type merge -p '{"metadata":{"finalizers":null}}'
kubectl -n argocd delete application moks-rag-stack
```

Watch the ArgoCD Applications sync and all pods become `Ready`:

```bash
kubectl -n argocd get applications | grep -E '^(NAME|moks-rag-)'
kubectl -n rag get pods,svc,pvc -w
```

*(First boot note: `bge-m3`'s `fetch-model` initContainer downloads the 1.16 GB `bge-m3:567m` weights once onto its `10Gi` PVC (`local-path` on Contabo through `deploy/k8s-contabo/bge-m3`, `hcloud-volumes` on mk4) and verifies the pinned SHA-256 digest.)*

### 4. Migrate `bge-m3` from `embeddings` Namespace & Clean Up

Follow this safe zero-downtime cutover checklist:

1. **Verify `bge-m3` in `rag` is healthy and returning 1024-dim vectors:**
   ```bash
   kubectl -n rag logs deploy/bge-m3 -c fetch-model
   kubectl -n rag rollout status deploy/bge-m3
   kubectl -n rag port-forward svc/bge-m3 8001:8001 &
   PF_PID=$!
   curl -s http://127.0.0.1:8001/v1/embeddings \
     -H "Content-Type: application/json" \
     -d '{"model":"bge-m3:567m","input":["health check"]}' \
     | python3 -c 'import json,sys; v=json.load(sys.stdin)["data"][0]["embedding"]; print("dim:", len(v))'
   kill $PF_PID
   ```
2. **Update existing cluster callers** (`moks-sre` and `jithendar/seo-agent`) from `http://bge-m3.embeddings:11434` to `http://bge-m3.rag.svc.cluster.local:11434` (or `:8001`) and update their egress `NetworkPolicy` from namespace `embeddings` to `rag`.
3. **Confirm zero remaining traffic to `embeddings/bge-m3`:**
   ```bash
   kubectl -n embeddings logs deploy/bge-m3 -c ollama --since=15m
   ```
4. **Remove the legacy `embeddings` Helm release (if present) and namespace:**
   ```bash
   helm -n embeddings uninstall bge-m3 || true
   kubectl -n embeddings delete pvc bge-m3-models --ignore-not-found
   kubectl delete namespace embeddings
   ```
   *(If Terraform in `k8s-deployments/minikube-infrastructure` previously managed `embeddings`, remove or update that release so Terraform does not recreate it.)*

### 5. Verify External Endpoints & Hybrid RAG Pipeline

**Health check (public edge, no auth required):**

```bash
curl -fsS https://jithendar.com/rag/health
```

**List OpenAI-compatible virtual models:**

```bash
curl -fsS https://jithendar.com/rag/v1/models \
  -H "Authorization: Bearer ${RAG_BEARER_TOKEN}" \
  -H "X-Service-Name: smoke-test"
```

**Ingest a document, query with hybrid RRF + Claude, and delete by `doc_id`:**

```bash
# 1) Ingest JSON text
curl -fsS -X POST https://jithendar.com/rag/ingest \
  -H "Authorization: Bearer ${RAG_BEARER_TOKEN}" \
  -H "X-Service-Name: moks-cms" \
  -H "Content-Type: application/json" \
  -d '{
    "collection": "cms_content",
    "doc_id": "smoke-doc-1",
    "title": "Hetzner k3s RAG Smoke Test",
    "text": "moks-rag runs bge-m3, Qdrant hybrid RRF, docling-serve, LiteLLM, and Open WebUI in namespace rag."
  }'

# 2) Hybrid query (dense + sparse RRF -> LiteLLM)
curl -fsS -X POST https://jithendar.com/rag/query \
  -H "Authorization: Bearer ${RAG_BEARER_TOKEN}" \
  -H "X-Service-Name: moks-cms" \
  -H "Content-Type: application/json" \
  -d '{
    "collection": "cms_content",
    "query": "What components run in the rag namespace?",
    "top_k": 4
  }'

# 3) Delete document (moks-cms webhook sync)
curl -fsS -X DELETE "https://jithendar.com/rag/documents/smoke-doc-1?collection=cms_content" \
  -H "Authorization: Bearer ${RAG_BEARER_TOKEN}" \
  -H "X-Service-Name: moks-cms"
```

**Verify Open WebUI:**

```bash
curl -fsSI https://jithendar.com/chat/health
```

Open `https://jithendar.com/chat/` in your browser, sign in (the first registered admin account is created on initial setup; `ENABLE_SIGNUP=false` prevents further public signups), and select **`moks-sre`**, **`moks-cms`**, or **`moks-seo-agent`** from the model selector.

---

## Browsing Qdrant

Qdrant's own Web UI is at **https://jithendar.com/qdrant/dashboard** (`/qdrant` redirects there). It lists the collections (the `__v2` physical collections; `cms_content`, `seo_intel` and `sre_knowledge` are aliases of them) and pages through their points: one point per chunk, with its payload (`doc_id`, `title`, `heading_path`, `text`, ...; chunk 0 also holds the source document). Filter by a payload field (`doc_id:blog:...`) or look a point up by id.

The UI asks for an API key and keeps it in the browser's localStorage. jithendar.com is one origin for the site and every admin tool, so any script on the site can read that key. Give the UI a **read-only key**, which can browse and search but not change or delete anything:

```bash
kubectl -n rag patch secret rag-secrets --type merge \
  -p "{\"stringData\":{\"QDRANT_READ_ONLY_API_KEY\":\"$(openssl rand -hex 32)\"}}"
kubectl -n rag rollout restart statefulset qdrant     # Qdrant reads its keys at start-up
kubectl -n rag get secret rag-secrets -o jsonpath='{.data.QDRANT_READ_ONLY_API_KEY}' | base64 -d | pbcopy
```

Paste it in the UI (key icon, top right). The full `QDRANT_API_KEY` works too, but then the UI can delete collections.

How `/qdrant` works: the `qdrant` VirtualService in `deploy/k8s/qdrant/routing.yaml` strips the prefix and sets `Cache-Control: no-store` on everything except the UI's hashed files, so Cloudflare never keeps an API answer; the `qdrant-ingress` AuthorizationPolicy lets the gateway reach port 6333 only. This Qdrant build's UI loads its files from `/dashboard/...` and its API client ignores the path of its URL, so start-up copies the UI and patches it for `/qdrant` (`args` in `deploy/argocd/qdrant-values.yaml`). After a chart upgrade, check Qdrant's log for `dashboard-ui: Web UI patched for /qdrant/dashboard`; a `WARNING` there means only the UI under `/qdrant` broke, and the patch needs updating.

## Browsing docling-serve

docling-serve's own Web UI is at **https://jithendar.com/docling** (redirects to `/docling/ui/`). Drop a file or give a URL, pick the output formats and options, press Convert, then read or download the result (Markdown, HTML, JSON, the `.dclx` archive, or open it in the viewer). It is the same service rag-api sends files to, so it shows what `POST /ingest` gets back for a PDF or DOCX. The API reference is at `/docling/docs` (ReDoc) and `/docling/swagger`.

docling-serve has no API key here, so the **gateway asks for a login** before anything under `/docling` (edge chart `basicAuth` entry `docling`). Create that login once, from `k8s-deployments`:

```bash
kubectl -n rag create secret generic docling-ui-auth --type=kubernetes.io/basic-auth \
  --from-literal=username=docling --from-literal=password="$(openssl rand -hex 20)"
kubectl -n rag get secret docling-ui-auth -o jsonpath='{.data.password}' | base64 -d | pbcopy
python3 scripts/istio/gateway-basic-auth.py   # rebuilds istio-ingress/gateway-basic-auth, then terraform apply
```

Until that Secret exists, the gateway keeps `/docling` locked (Terraform refuses to plan without the line), never open. Rerun the script and the apply after changing the password.

To try extraction on files from the GitHub repositories, compare results and index them, use the [Docling Playground](#docling-playground) instead.

Mind what the UI can do: a conversion takes up to the pod's 2 CPUs and 4Gi, so a large PDF slows rag-api's file ingests while it runs; and **URL** sources are fetched from inside the cluster.

How `/docling` works: the `docling-serve` VirtualService in `deploy/k8s/docling-serve/routing.yaml` strips the prefix and sets `Cache-Control: no-store` on everything except the UI's hashed files, so Cloudflare never keeps a converted document; the `docling-serve-ingress` AuthorizationPolicy lets the gateway reach port 5001 only. The UI takes its API address from its own URL (everything before `/ui`), including the status WebSocket, so it needs no patch. `UVICORN_ROOT_PATH=/docling` only fixes the links FastAPI writes (the API docs, the `/ui` redirect); requests still arrive without the prefix, so rag-api's calls are unchanged. CORS is limited to `https://jithendar.com`.

---

## Docling Playground

**https://jithendar.com/rag/playground/** converts files from the connected GitHub repositories with docling-serve, shows what was extracted, and can index it. It is part of rag-api (`app/src/rag_api/playground/`).

**Workflow:** Repository (search, pick a branch) → Files (browse folders, filter by type or name, select one, many or all filtered) → Convert (options) → Results.

| Action | What it does |
| --- | --- |
| **Test conversion** | Converts and shows the result. Indexes nothing. |
| **Convert & index** | Converts, then sends each fully converted file through the ingest pipeline into `github_repos`. Default branch only, at its current head, and never with a page range (either would replace the file's entry with something else). |

**Results:** per file the original's metadata, Markdown (rendered or source), JSON, tables (with merged cells; copy or download CSV), pages and sections, pictures, and the conversion log; duration, progress and errors; Compare puts two results side by side, from one run or two (the same file with OCR on and off, say). Copy and download for every output.

**Options:** OCR on / forced / off; table extraction accurate / fast / off; Markdown and/or JSON output; picture extraction; page range (PDF only).

**Formats:** PDF, DOCX, PPTX, XLSX (and their template/macro variants), HTML, PNG, JPEG, TIFF, BMP, WebP, GIF, Markdown and text, AsciiDoc, CSV, ODT/ODS/ODP, EPUB, EML, WebVTT, LaTeX: what docling-serve 1.39.0 converted when tried here. Legacy Office (.doc, .xls, .ppt), RTF, audio and video are not offered. A file must be what its name says (checked before it is sent to docling).

### Which repositories

The [nightly indexer's](#indexing-the-github-repositories): ConfigMap `repo-index` (`orgs` + `extra_repos` − `exclude_repos`, archived ones left out) and its `GITHUB_TOKEN` (Secret `rag/repo-index-github`). A config change applies without a restart; the repository list is otherwise kept until **Refresh list**. Nothing is cloned: a branch's file listing, and the selected files' contents, through the GitHub API. **Set the token**: without it only public repositories are visible and GitHub allows 60 requests an hour, shared with the indexer.

```bash
# A fine-grained token with read-only "Contents" on the repositories (needed for private ones).
kubectl -n rag create secret generic repo-index-github --from-literal=GITHUB_TOKEN=<token>
kubectl -n rag rollout restart deploy/rag-api
```

### Signing in

```bash
scripts/issue-service-token.sh rag-playground      # Secret rag/rag-playground-token; restarts rag-api
kubectl -n rag get secret rag-playground-token -o jsonpath='{.data.token}' | base64 -d | pbcopy
```

Paste the token on the playground's sign-in page. `rag-admin` and the shared token may sign in too; any other service needs `"playground": true` in the access policy (ConfigMap `rag-api-access`), and `"repos": ["mrjithendar/moks-*"]` limits which repositories it sees (empty = every connected one). Indexing also needs write on `github_repos`. Scripts may call `/playground/api/…` with `Authorization: Bearer <token>` instead of a session.

The browser gets an HttpOnly, Secure, SameSite=Strict cookie for `/rag/playground` only, signed with a key derived from the token: the token is not stored in the browser, and rotating it ends its sessions. Every answer is `Cache-Control: no-store` (Cloudflare caches by URL alone) with a strict Content-Security-Policy. Extracted text is untrusted: it is shown as text, never as HTML, and remote pictures are not loaded. GitHub and docling-serve are only ever called by rag-api. Note that jithendar.com is one origin shared with other tools: a script injected into any of them could use an open playground session.

### What indexing stores, and the nightly run

One document per file, with the indexer's own `doc_id` (`owner/name/path`), title and URL, so a file is never stored twice. Metadata: `repo`, `path`, `branch`, `commit_sha`, `blob_sha`, `url`, `filename`, `mime`, `size_bytes`, `pages`, `converter`, `conversion_ocr`, `conversion_tables`, `conversion_id`, `indexed_via: "playground"`. Indexing the same file content with the same options again embeds nothing (`unchanged`); the file list shows `indexed` or `changed since indexed`.

The nightly run **keeps** a playground conversion while the file is unchanged on the default branch, even if its globs do not match the file (or it is over `max_file_bytes`). When the file changes, the run converts it again its usual way (default docling options, not the ones chosen in the playground; index it again from the playground to apply those). When the file is removed, or its repository leaves the config, the entry is deleted. `repo_index_repo` log lines count `kept`.

### Limits, clean-up and operation

Set these in `deploy/k8s/rag-api/rag-api.yaml`; empty means no limit. The page states which are in force.

| Variable | Meaning |
| --- | --- |
| `PLAYGROUND_MAX_FILE_BYTES` | larger files are listed apart and refused. GitHub's API itself stops at 100 MB. |
| `PLAYGROUND_CONVERSION_TIMEOUT_SECONDS` | one conversion (also sent to docling as its `document_timeout`); empty = `DOCLING_TIMEOUT_SECONDS` |
| `PLAYGROUND_CONCURRENCY` | files converted at once; empty = one at a time |
| `PLAYGROUND_RETENTION_HOURS` | results removed this long after their job finishes; empty = until deleted by hand or the pod is replaced |
| `PLAYGROUND_SESSION_HOURS` | how long a sign-in lasts; empty = until the browser closes |
| `PLAYGROUND_DIR` | where results are kept; empty turns the playground off |

- **Memory:** rag-api holds a file while it is sent and its whole result while it is read, inside its 768Mi limit, beside chat and ingests. A large document with pictures could get the pod OOM-killed: set `PLAYGROUND_MAX_FILE_BYTES` before converting big files. Not measured.
- Source files are never written to disk. Results live in an `emptyDir`; issuing a token or a deploy replaces the pod, and with it the results.
- rag-api runs **one replica**; jobs belong to its process. A job cut off by a restart shows as `interrupted`.
- Cancel stops waiting for docling; docling-serve still finishes the file it already has.

---

## LiteLLM Admin UI

LiteLLM is at **https://jithendar.com/llm**: the Admin UI at `/llm/ui/` (`/llm` redirects there), Swagger at `/llm/docs` (`/llm/openapi.json`), and the OpenAI-compatible API at `/llm/v1/...`. In the cluster, callers keep using `http://litellm.rag.svc.cluster.local:4000/v1` (no `/llm`).

Models, provider credentials and virtual keys live in PostgreSQL: database `litellm` on the shared CloudNativePG cluster (`postgres-db/postgres-cluster`, through PgBouncer), with its own login role. Changes made in the UI take effect without restarting LiteLLM or its callers.

Every model is added by hand in the Admin UI (**Models + Endpoints → Add Model**) and kept in PostgreSQL. Nothing in Git defines or creates one: `litellm_config.yaml` has no `model_list`, and there is no seed Job. The callers ask for fixed names, so these must exist (the *Public Model Name*), or their calls fail with "Invalid model name":

| Public model name | Caller | Set in |
| --- | --- | --- |
| `claude-sonnet-5-5`, `claude-haiku-5-5` | rag-api (`DEFAULT_LLM_MODEL` / `FAST_LLM_MODEL`) | `deploy/k8s/rag-api/rag-api.yaml` |
| `cms-claude-sonnet-latest`, `ops-claude-haiku-latest` | jithendar.com (team `jithendar.com`, below) | moks-cms `LITELLM_MODEL` / `LITELLM_MODEL_FAST`, and the team's allowed models |
| `moks-cms-quality` | jithendar.com: crews the site gives the Opus tier (`SEO_CREW_MODELS`), and every Opus id moks-cms had stored (its migration 0045) | jithendar.com `kubernetes/seo-agent-40-seo-agent.yaml` |
| `moks-cms-visibility-claude`, `-chatgpt`, `-perplexity`, `-gemini` | jithendar.com's AI visibility, only for the assistants switched on: each must point at that assistant's model with web search | moks-cms Settings → AI & drafts → AI visibility |
| `moks-cms-image`, `moks-cms-video` | jithendar.com's image and video generation (moks-cms D-112, docs/MEDIA_GENERATION.md): an `image_generation` and a `video_generation` model; video only if wanted | moks-cms `LITELLM_MODEL_IMAGE` / `LITELLM_MODEL_VIDEO`, and the team's and `jithendar-web` key's allowed models |

To use other names, change the caller's setting (and the team's models) first. Never give two models the same name: LiteLLM would serve both under that name, in turn.

### First deployment

Order matters. Each step leaves the running LiteLLM untouched until the last one.

1. **Database** (k8s-deployments): merge the `postgres_databases.litellm = { namespace = "rag" }` entry in `minikube-infrastructure/vars/mk4.tfvars` (with the `/llm` edge delegate). Terraform creates database and role `litellm`, and Secret `rag/postgres-db-credentials`:
   ```bash
   kubectl -n postgres-db get database postgres-cluster-litellm          # APPLIED true
   kubectl -n rag get secret postgres-db-credentials -o jsonpath='{.data}' | python3 -c 'import json,sys; print(sorted(json.load(sys.stdin)))'
   ```
2. **Secrets**: add LiteLLM's three new keys to `rag-secrets`. Values go through stdin, never the command line:
   ```bash
   read -r -p "LiteLLM admin user name (not 'admin'): " UIUSER
   SALT="sk-$(openssl rand -hex 32)"; PASS="$(openssl rand -hex 24)"
   kubectl -n rag patch secret rag-secrets --type merge --patch-file /dev/stdin <<EOF
   {"stringData": {"LITELLM_SALT_KEY": "$SALT", "LITELLM_UI_USERNAME": "$UIUSER", "LITELLM_UI_PASSWORD": "$PASS"}}
   EOF
   unset SALT PASS UIUSER
   ```
   Then copy `LITELLM_SALT_KEY` into your password manager (`kubectl -n rag get secret rag-secrets -o jsonpath='{.data.LITELLM_SALT_KEY}' | base64 -d | pbcopy`). The salt key is the only way to read what LiteLLM stores; a database backup is useless without it.
3. **Merge this repository's change.** Argo CD rolls LiteLLM: the new pod applies the database migrations (`prisma migrate deploy`, about 260 on an empty database) before serving, while the old pod keeps serving. Then create the first admin ("Accessing the Admin UI" below: the empty-database case) and add the models in the UI (above):
   ```bash
   kubectl -n rag rollout status deploy/litellm --timeout=10m
   ```

Until steps 1 and 2 are done, the new LiteLLM pod waits for its Secret keys (`CreateContainerConfigError`) and the old pod keeps serving rag-api.

### Accessing the Admin UI

Open **https://jithendar.com/llm/ui/** and sign in with **your own email and password**: a LiteLLM user with the role Admin (`proxy_admin`). A session lasts 24 hours (`LITELLM_UI_SESSION_DURATION` shortens it).

`LITELLM_UI_USERNAME` / `LITELLM_UI_PASSWORD` from `rag-secrets` no longer sign in, and neither does the master key: `general_settings.disable_env_credential_login: true` in `litellm_config.yaml` switched off that shared static secret, which made whoever held it a proxy admin (the red **Environment-credential login is enabled** banner). The Secret keys stay, so that removing the setting would bring back `UI_PASSWORD`, not the master key, as that password.

**Adding an admin** (someone already signed in as an admin does this; the first one was made while the environment sign-in still worked):

1. **Internal Users → Invite User**: the email, global proxy role **Admin**. *Create* shows an invitation link, `https://jithendar.com/llm/ui/onboarding?invitation_id=…`.
2. Open it (in a private window if you are signed in as someone else) and set the password. LiteLLM's rules: at least 12 characters, with an upper-case and a lower-case letter, a digit and a special character. It also checks the password against Have I Been Pwned (only the first five characters of its SHA-1 leave the pod; when HIBP does not answer, the password is accepted).
3. Sign in with that **email** (not a user name) and the password.

An invitation link works once and expires after a week.

On an empty database there is no admin to invite anyone: create the first one with the master key (`POST /llm/user/new` with `{"user_email": "…", "user_role": "proxy_admin", "auto_create_key": false}`), then give it a temporary password as below.

**Lost password, or no admin can sign in:** the master key still works over the API. Set a temporary password for the user:

```bash
MASTER="$(kubectl -n rag get secret rag-secrets -o jsonpath='{.data.LITELLM_MASTER_KEY}' | base64 -d)"
curl -s https://jithendar.com/llm/user/list -H "Authorization: Bearer $MASTER" \
  | python3 -c 'import json,sys; [print(u["user_id"], u.get("user_email"), u.get("user_role")) for u in json.load(sys.stdin)["users"]]'
```

```bash
TEMP="Aa1-$(openssl rand -hex 12)"
curl -s -o /dev/null -w '%{http_code}\n' -X POST https://jithendar.com/llm/user/update \
  -H "Authorization: Bearer $MASTER" -H 'Content-Type: application/json' -d @- <<EOF
{"user_id": "<user_id from the list>", "password": "$TEMP"}
EOF
printf %s "$TEMP" | pbcopy
unset MASTER TEMP
```

Expect `200`. Sign in with the email and the temporary password (on the clipboard); LiteLLM then requires a new one (`/llm/ui/change-password`) before the session can do anything else.

The master key (`LITELLM_MASTER_KEY`) is for administration over the API only. Applications get virtual keys.

### Adding a provider and model

1. *Models + Endpoints* → **LLM Credentials**: add one for the provider (pick it, paste its API key, name it, e.g. `openai`). LiteLLM encrypts it with `LITELLM_SALT_KEY` before storing it.
2. *Models + Endpoints* → **Add Model**: provider, the provider's model (e.g. `openai/gpt-...`), the **public model name** callers will use, and the credential from step 1 (*Existing credentials*), or a key typed in directly.
3. *Add Model* saves it to PostgreSQL. It is served within seconds (at once by the pod that saved it; the others reload from the database every 30 s).
4. Test it: the model's page → **Test Connection**, or *Playground*, or over the API with a key allowed that model:
   ```bash
   curl -s https://jithendar.com/llm/v1/chat/completions -H "Authorization: Bearer $KEY" \
     -H 'Content-Type: application/json' -d '{"model":"<public name>","messages":[{"role":"user","content":"ping"}]}'
   ```

### LiteLLM as jithendar.com's gateway (moks-cms D-109, D-110)

Every model call of jithendar.com goes through LiteLLM, the only gateway since moks-cms D-110 (moks-cms
`docs/LLM_GATEWAY.md`): the SEO agent's flows and crews, Ask the Blog, the web app's drafts, enrichment and AI visibility,
and the Python practice tutor. moks-cms keeps no provider, model, key or budget of its own, and calls no model without
LiteLLM. It asks for the aliases in the table above: `cms-claude-sonnet-latest` (drafting, crews),
`ops-claude-haiku-latest` (classifying, Ask the Blog, enrichment, the tutor), `moks-cms-quality` (the Opus tier), and
the AI visibility ones that are switched on. Add them in the Admin UI (above) before the moks-cms release with D-110. The budgets are LiteLLM's: the
team `jithendar.com` and one virtual key per caller.

1. **Keys.** Create the team and the keys, and write them into the site's Secrets:
   ```bash
   scripts/issue-litellm-keys.sh            # KUBE_CONTEXT=<name> to refuse any other context
   ```
   | Key | Secret (namespace jithendar) | Read by |
   |---|---|---|
   | `jithendar-agent` | `seo-agent-env` `LITELLM_API_KEY` | the SEO agent's flows and crews |
   | `jithendar-ask` | `seo-agent-env` `LITELLM_ASK_API_KEY` | Ask the Blog (readers) |
   | `jithendar-web` | `jithendar-com-env` `LITELLM_API_KEY` | the web app's drafts, keyword intents, enrichment, image and video generation |
   | `jithendar-practice` | `jithendar-com-env` `LITELLM_PRACTICE_API_KEY` | the Python practice tutor |

   The team and each key may use only moks-cms's aliases (the table above). For a team or key that exists, the script
   names the aliases it lacks instead of changing it: add them in the Admin UI (Teams / Virtual Keys → Edit). The script never prints a key. It keeps a key that exists (its value cannot be
   read back), and `--rotate` replaces every key: the old ones stop working at once.
2. **Wiring** (jithendar.com). The manifests set `LITELLM_BASE_URL=http://litellm.rag.svc.cluster.local:4000/v1` on
   both containers, and the NetworkPolicy allows egress to `rag`/`app=litellm` port 4000. The `litellm-callers`
   AuthorizationPolicy here already admits namespace `jithendar`. Restart: `kubectl -n jithendar rollout restart
   deploy/jithendar-com`.
3. **Budgets.** Set them in the Admin UI. *Teams* → `jithendar.com` takes the budget for everything together (for
   example per 30 days). *Virtual Keys* take one per caller: Ask the Blog's at least, since readers start it. Rate
   limits (RPM/TPM) are optional. Nothing is preset: empty is no limit. A call over a budget is refused with HTTP 422
   `budget_exceeded`, and moks-cms pauses the flow or shows the reader that the assistant is unavailable.
4. **Check.** Settings → AI & models → LiteLLM on the site shows, for the web app and for the SEO agent, whether each
   reaches LiteLLM and which aliases it lacks, then the team's and each key's spend, budget and reset, read with the
   keys.

A key is not the master key, and must never be: a leaked master key can create keys and change every model and
credential.

**Moving from `moks-cms-default` and `moks-cms-fast` (moks-cms D-111).** Add `cms-claude-sonnet-latest` and
`ops-claude-haiku-latest` in the Admin UI, then add both to the team's models and to each of the four keys' (*Teams* /
*Virtual Keys* → Edit). Keep the old names until the release with D-111 runs, then delete them.

### Switching the model live

The callers' model names stay `cms-claude-sonnet-latest` and `ops-claude-haiku-latest`; only what they point at changes.

1. Open https://jithendar.com/llm/ui/ → **Models + Endpoints**.
2. Click the model ID of `cms-claude-sonnet-latest` (its *Model Information* shows the current provider model).
3. **Edit Settings** → change **LiteLLM Model Name** (e.g. `anthropic/claude-sonnet-5-5` → `anthropic/claude-haiku-5-5`). For another provider, also set its credential with **Re-use Credentials** or **Update API Key**.
4. **Save** (the UI sends `PATCH /llm/model/<id>/update`; LiteLLM writes PostgreSQL and reloads that model at once).
5. Check the alias from the API:
   ```bash
   curl -s https://jithendar.com/llm/model/info -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
     | python3 -c 'import json,sys; [print(m["model_name"], "->", m["litellm_params"]["model"]) for m in json.load(sys.stdin)["data"]]'
   ```
6. Send a request with the moks-cms virtual key; the response headers name the model that answered:
   ```bash
   curl -s -D - -o /dev/null https://jithendar.com/llm/v1/chat/completions -H "Authorization: Bearer $MOKS_CMS_KEY" \
     -H 'Content-Type: application/json' -d '{"model":"cms-claude-sonnet-latest","messages":[{"role":"user","content":"ping"}]}' \
     | grep -i -E 'x-litellm-model-(group|name)'
   # x-litellm-model-name: anthropic/claude-haiku-5-5
   # x-litellm-model-group: cms-claude-sonnet-latest
   ```
7. Every later request uses the new model. Neither LiteLLM nor moks-cms restarts (`kubectl -n rag get pod -l app=litellm` shows the same pod and restart count).

With more than one LiteLLM pod, the others pick the change up from PostgreSQL within 30 s. A sync of `moks-rag-litellm` (on mk4, `moks-rag-stack`) never undoes the switch: Git holds no models.

rag-api's `claude-sonnet-5-5` and `claude-haiku-5-5` switch the same way (with the master key in step 6). What still needs Git and a restart: `general_settings` / `litellm_settings` in `litellm_config.yaml`, and the environment (`SERVER_ROOT_PATH`, keys). For a `litellm_config.yaml` change, also change the pod annotation `rag.jithendar.com/litellm-config` in `deploy/k8s/litellm/litellm.yaml` in the same commit: Argo CD then rolls LiteLLM once by itself (a ConfigMap change alone restarts nothing). Before deleting a name in the UI, move its callers to another name.

### Redis (Valkey)

LiteLLM uses database **8** of the shared Valkey (`redis/valkey-master`) as ACL user `litellm`, which can open no other database and run no admin command. k8s-deployments (`redis_tenants.litellm` in `vars/mk4.tfvars`) writes Secret `rag/redis-litellm-credentials`; its `uri` is LiteLLM's `REDIS_URL`.

What goes there: the virtual keys' rate-limit and spend counters (so limits hold across pods and restarts), the broadcast that tells every pod at once that a model changed (channel `litellm_proxy.config_change`; without Redis the other pods notice within 30 s), and a few small config-cache keys. Counters are keyed by a hash of the virtual key, never the key itself. **No response cache:** `litellm_settings.cache` stays off, so prompts and answers never reach Valkey. Turning it on is a separate decision: they would sit in the shared Valkey, where RedisInsight's console login reads every database. Give it its own database number if you do.

Valkey is optional for LiteLLM. If it does not answer when LiteLLM starts, LiteLLM runs on in-memory counters until its next restart; if it goes away later, requests go on. Tried on 1.112.0.dev2 with an ACL user like the tenant's (`-@admin -flushall -swapdb`): only `SELECT 8`, no refused command, chat answered with Redis stopped and when started without it.

Check it:
```bash
kubectl -n rag logs deploy/litellm -c litellm | grep -i "stays in-memory"   # nothing = LiteLLM is on Valkey
```
and in RedisInsight (https://jithendar.com/redis/, database 8): `litellm_config:param:*` and, after traffic, `{api_key:<hash>}:tokens`.

### Operational warnings

- **`LITELLM_SALT_KEY` must never change.** It encrypts every model parameter and credential LiteLLM stores. With another salt key LiteLLM starts, but every UI-added model and credential silently disappears (they cannot be decrypted; tried on 1.112.0.dev2: `cms-claude-sonnet-latest` became "Invalid model name"). Virtual keys survive (they are hashed, not encrypted). Putting the old salt key back restores everything. Keep a copy outside the cluster; losing it means re-entering every model and credential.
- **Rotating secrets:** `LITELLM_MASTER_KEY` signs UI sessions and is rag-api's LiteLLM key today, so rotating it signs everyone out and needs rag-api's restart too (`kubectl -n rag rollout restart deploy/litellm deploy/rag-api`). `LITELLM_UI_PASSWORD` no longer signs in (environment sign-in is off), so it needs no rotation. A UI user's password: they change it in the UI, or it is reset ("Accessing the Admin UI"). A virtual key: create a new one with the same models, patch the caller's Secret, then delete the old key. The database password belongs to Terraform (k8s-deployments); LiteLLM reads it at start.
- **Backups:** the shared cluster has **no backups yet** (`postgres_backups` unset in k8s-deployments: no ScheduledBackup, the replica is not a backup). Until then, dump before upgrades and now and then:
  ```bash
  kubectl -n postgres-db exec postgres-cluster-1 -c postgres -- pg_dump -Fc -d litellm > litellm-$(date +%F).dump
  ```
  (run it on the current primary: `kubectl -n postgres-db get cluster postgres-cluster -o jsonpath='{.status.currentPrimary}'`). Restore: `kubectl -n rag scale deploy/litellm --replicas=0`, then `kubectl -n postgres-db exec -i <primary> -c postgres -- pg_restore --clean --if-exists --no-owner --role=litellm -d litellm < litellm-<date>.dump`, then scale back to 1. What it restores is only readable with the same `LITELLM_SALT_KEY`.
- **Storage:** the data sits on the cluster's two 10Gi `local-path` volumes (one per instance, pinned to its node), shared with every tenant. LiteLLM's share is small: no per-request rows (`disable_spend_logs: true`), only models, keys, users and daily spend totals.
- **Upgrading LiteLLM:** change the image digest. Each start runs `prisma migrate deploy`; the schema only moves forward, so going back to an older image after a migration is not supported: dump first, and roll back by restoring the dump with the old image. During the rolling update the old pod keeps serving on the migrated schema; LiteLLM's default (v2) migration resolver is meant for exactly that overlap. Watch `kubectl -n rag logs deploy/litellm | grep -i migrat`.
- **Database down = LiteLLM unready.** `/health/readiness` answers 503 while PostgreSQL cannot be reached (virtual keys cannot be checked), so rag-api's answers stop too. LiteLLM's `allow_requests_on_db_unavailable` would keep serving, but would also stop checking keys; it stays off because `/llm` is public. The cluster fails over to its replica on its own.
- **Memory:** 1.16 GiB working set before the database; requests 1Gi, limit 2Gi. The previous 1.5 GiB limit killed the container when a second process (the prisma CLI) started beside it. A rollout runs a second LiteLLM pod until the new one is ready, and starting is the expensive part: on 2026-11-28 two LiteLLM pods starting on worker1 at once (a pending rollout plus a `rollout restart`) used up that node's memory, which was already ~80% used against ~69% requested; the node went NotReady for 11 minutes and the kernel killed docling-serve. Before `kubectl -n rag rollout restart deploy/litellm`, wait for any rollout in progress and look at `kubectl top nodes`.

### Shared origin: the UI's session cookie

LiteLLM keeps the UI session in a cookie named `token`, on path `/` of jithendar.com, readable by JavaScript (the UI reads it, so it cannot be HttpOnly). It is a signed JWT that **contains a proxy-admin API key**, valid for the session (24 h). jithendar.com is one origin for the site and every admin tool, so any script running on any jithendar.com page, including the site's third-party scripts, can read it while you are signed in. Also, Open WebUI (`/chat`) uses a cookie of the same name and path: signing in to one replaces the other's.

Until the UI moves to its own host name (e.g. `llm.jithendar.com`, the lasting fix), sign out of the LiteLLM UI when done, use a private window for it, or shorten sessions with `LITELLM_UI_SESSION_DURATION`. Cloudflare Access (edge `cloudflare.access.prefixes` lists `/llm`) guards who reaches `/llm`, not the cookie.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| Pod `CreateContainerConfigError` | `kubectl -n rag describe pod -l app=litellm`: Secret `postgres-db-credentials` (k8s-deployments not applied) or a `rag-secrets` key missing |
| Pod not Ready, `/health/readiness` 503 `"db":"disconnected"` | `kubectl -n postgres-db get cluster,pooler`; `kubectl -n postgres-db get database postgres-cluster-litellm`; LiteLLM's log for `P1001` (cannot reach) or `P1000` (password) |
| Start-up exits after "Database migration cannot proceed" | `kubectl -n rag logs deploy/litellm --previous`; usually permissions: the role must own database `litellm` |
| Sign-in says invalid credentials | sign in with the user's **email**, not a user name, and their own password; `LITELLM_UI_USERNAME`/`PASSWORD` no longer work (`disable_env_credential_login`). Forgotten password: reset in "Accessing the Admin UI". Repeated failures block that user name for a while (HTTP 429) |
| UI blank, or `/llm/ui/` shows the site's 404 | `curl -sI https://jithendar.com/llm/ui/` must carry `cache-control: no-store, no-transform` (set by the `litellm` VirtualService); if not, the edge delegate `llm` (k8s-deployments) is missing. LiteLLM's log must not say `Cannot apply server_root_path replacements` |
| A model added in the UI is missing | `kubectl -n rag logs deploy/litellm | grep -i decrypt` (salt key changed?); two models with the same name? |
| A caller gets "Invalid model name" | the name it asks for is not in **Models + Endpoints** (table above): add it in the UI |
| Log says `cross-pod coordination stays in-memory` | Valkey did not answer at start-up, or Secret `redis-litellm-credentials` is missing (`kubectl -n rag get secret redis-litellm-credentials`): fix that, then restart LiteLLM (see Memory above) |

How `/llm` works: the `litellm` VirtualService in `deploy/k8s/litellm/routing.yaml` keeps the prefix (LiteLLM runs with `SERVER_ROOT_PATH=/llm` and rewrites its UI files for it at start-up), redirects `/llm`, `/llm/` and `/llm/ui` to `/llm/ui/`, and sets `Cache-Control: no-store` on everything except the UI's hashed files under `/llm/_next/static/`. It matches only `/llm` and `/llm/...`, so the site keeps `/llms.txt`. `PROXY_BASE_URL=https://jithendar.com/llm` gives the UI its API base; `FORWARDED_ALLOW_IPS=127.0.0.6` (the sidecar) lets LiteLLM's own redirects say `https://`. The `litellm-callers` AuthorizationPolicy admits the gateway and namespace `jithendar` on port 4000. Two of the UI's requests leave `/llm` and get the site's 404 (`/get_favicon`, `/ui/litellm-runtime-config.json`); the UI does not need them.

## Indexing the GitHub repositories

The chat model **`mrjithendar-repos`** answers from the documentation of the GitHub repositories (collection `github_repos`). CronJob `repo-index` (`deploy/k8s/repo-index/repo-index.yaml`) fills it every night at 02:00 UTC with `python -m rag_api.repo_index` from the rag-api image:

1. It lists every repository of `mrjithendar` that is not archived (one GitHub API call), so **a new repository is indexed by the next run without any change**.
2. For each, it downloads the default branch as one tarball and takes the files that match `include` and no `exclude` glob in the config: Markdown, MDX, reStructuredText, text, PDF, DOCX and PPTX, without `jithendar.com/content/` (the blog posts: moks-cms indexes them into `cms_content`), test fixtures, diagram captions, `node_modules` and the like.
3. Each file is one document, `doc_id` `owner/name/path`, sent to rag-api one at a time: text as text, PDF/DOCX/PPTX as an upload that rag-api converts with docling-serve. Its metadata has `repo`, `path`, `branch`, `url` (the file on GitHub) and `blob_sha`, so an unchanged file is answered `unchanged` without embedding anything, and answers can link to the file.
4. Then it deletes what is gone: files removed from a repository or no longer matching, and every document of a repository that was deleted, archived or excluded. Nothing is deleted when listing GitHub failed or a repository could not be read.

Files indexed by hand in the [Docling Playground](#docling-playground) are an exception: their conversion is kept while the file is unchanged.

On 2026-11-26 that was 11 repositories, 419 files, 3.6 MB of text (one PDF); the first run embeds all of it, later runs only what changed.

**Adding or removing repositories and files:** edit the `config.json` in ConfigMap `repo-index` (PR, or `kubectl -n rag edit configmap repo-index`):

| Key | Meaning |
| --- | --- |
| `orgs` | every non-archived repository of these orgs |
| `extra_repos` | more repositories, `"owner/name"` (public, or reachable with `GITHUB_TOKEN`) |
| `exclude_repos` | `"owner/name"` never indexed |
| `include`, `exclude` | path globs: `**/` any directories (none included), `*` anything but `/`; `"owner/name:glob"` applies to one repository |
| `max_file_bytes` | skip larger files; `null` = no limit |

**Once, before the first run:**

```bash
scripts/issue-service-token.sh repo-indexer            # Secret rag/repo-indexer-rag; restarts rag-api
# optional, raises the GitHub API limit (60 calls an hour without it, shared by the cluster's address):
kubectl -n rag create secret generic repo-index-github --from-literal=GITHUB_TOKEN=<token, no scopes needed>
kubectl -n rag create job --from=cronjob/repo-index repo-index-first     # or wait for 02:00 UTC
kubectl -n rag logs -f job/repo-index-first -c repo-index
```

Each repository logs a `repo_index_repo` line (files, indexed, unchanged, rejected, failed, deleted) and the run ends with `repo_index_done`. The job fails (exit 1) when anything failed; the next run sends it again. `rejected` (rag-api answered 422: an empty file, a chunk too long, a PDF without text) is logged, not failed. In Open WebUI the model appears as `mrjithendar-repos`; if a user does not see it, check its visibility in Admin Panel → Settings → Models.

---

## API contract (0.2.0)

| Endpoint | Scope | Notes |
| --- | --- | --- |
| `POST /ingest` | write on `collection` | JSON or multipart (`file` via docling-serve). **`doc_id` is required**: sending the same `doc_id` again replaces the document. The answer has `unchanged: true` when the stored version was identical (nothing embedded or written). A chunk too long for bge-m3's context is refused with 422 instead of being embedded from its start only. A file docling-serve does not convert completely (a page it cannot parse, a document timeout) is refused with 422 too: nothing is indexed and a stored version stays. |
| `DELETE /documents/{doc_id}?collection=…` | write | **`collection` is required** (`all` = every collection the caller may write). `doc_id` may contain `/`. Also `DELETE /documents?doc_id=…&collection=…`. |
| `POST /documents/list` | read | `{collection, filters}` → `{doc_ids}`: every stored doc_id, or those whose metadata matches every filter exactly (a syncing caller finds what it no longer has). |
| `POST /query` | read | Each source has `score` (rank fusion: orders one answer only), **`dense_score`** (cosine similarity, comparable across queries) and `rerank_score` when the reranker ran. `min_dense_score` drops chunks below a cosine floor. `filters` match payload fields exactly (not `text` or `document*`; the first filter on a field indexes it). `model` must be `DEFAULT_LLM_MODEL` or `FAST_LLM_MODEL`. `rerank`: `default` (the deployment's `RERANKER_ENABLED`), `off` (any reader), `on` (needs `"eval"`); `rerank_candidates` (needs `"eval"`) overrides `RERANKER_CANDIDATES` for the search. `fusion_weights` (needs `"eval"`), `[dense, sparse]`, fuses this search by weighted RRF (`[1, 1]` = plain RRF) and `include_fusion_lists` (needs `"eval"`) returns the two candidate lists that were fused. `collection: "auto"` searches without naming a collection: the router's one collection when it is confident, otherwise every collection the caller may read, merged by dense score ([router](#router)); `route` (needs `"eval"`) forces `all` or one collection. Every source says its `collection`, and `ranker_score` when the ranker ordered them. The answer says `reranker` (applied, off, unavailable, busy, timeout, error), `rerank_candidates` (how many it read), `timings_ms` (`embed_query`, `search`, and `rerank` when the model ran), `request_id` (the caller's `X-Request-ID` or rag-api's own; `POST /feedback` refers to it), `min_dense_score` (the floor applied), `fusion_weights` (the RRF weights applied; `null` = plain RRF), `fusion_lists` (when asked), for `"auto"` `collections`, `route` and `searched` (per collection: hits, floor, fusion), and `ml` (what decided each model-backed step, [ML models](#ml-models)). Without a `min_dense_score` or `fusion_weights` of its own, a search uses the model of that kind when it is active. |
| `GET /v1/models`, `POST /v1/chat/completions` | read on the model's collection | OpenAI-compatible, for Open WebUI. Follow-ups are rewritten into a standalone search query with `FAST_LLM_MODEL` (`CONDENSE_FOLLOWUPS`). Open WebUI's background tasks (title, tags, follow-ups: messages starting `### Task:`) skip retrieval and use `FAST_LLM_MODEL`. |
| `GET /admin/collections`, `POST /admin/collections/{name}/rebuild`, `…/promote`, `DELETE /admin/physical/{name}` | admin | [Index versions](#index-versions). |
| `POST /feedback` | read on `collection` | `{request_id, collection, doc_id, label: relevant\|partly_relevant\|not_relevant, chunk_id?, source?, note?}`: one judgement per search, document and `source` (sending it again replaces it). 503 without a database ([ML data](#ml-data)). |
| `POST /eval/embed`, `POST /eval/route-labels` | `"eval"` | The router's training data: `{texts: [...]}` → dense query vectors, computed as searches compute them; `{queries: [...]}` → `FAST_LLM_MODEL`'s label for each, the collection that answers it or `none` (502 when its reply is not the JSON asked for). |
| `POST /eval/draft` | read on `collection` and `"eval"` | `{collection, kind: answerable\|no-answer, doc_id?, pick?, count?}`: `FAST_LLM_MODEL` drafts eval questions from one stored passage of `doc_id` (answerable; `chunk_index` says which) or from the collection's doc_ids (no-answer). 404 for a missing document or an empty collection, 502 when the model's reply is not the JSON asked for ([Eval sets](#eval-sets)). |
| `GET /ml/models`, `PUT /ml/models/{kind}` | `"ml"` or admin | The model registry: per kind and collection what searches use (model or rule, and why), the override and the versions; set an override `{override: auto\|rule\|model, collection: "*"\|<collection>}`, live ([ML models](#ml-models)). |
| `GET /admin/reranker` | `"eval"` or admin | The reranker's switch, model (loaded, load error) and limits, and where rag-api runs: CPU architecture, int8 CPU features, container CPU limit, the node's CPUs ([Retrieval evaluation](#retrieval-evaluation)). |

Prompts: the system prompt is fixed per model; retrieved chunks go in the user turn inside `<documents><document doc_id=… title=… section=… url=…>` (`url` when the document's metadata has an `https://` one) and the system prompt says they are data, not instructions (retrieved text can come from third-party pages, e.g. `seo_intel`).

Errors name the dependency that failed: `503` unreachable, `504` too slow, `429` rate-limited (with `Retry-After`), `502` anything else, body `{"detail", "dependency", "kind", "request_id"}`. A stream that fails after it started ends with an SSE `{"error": …}` event and `[DONE]`.

## Access: per-service tokens

Every caller can get its own token, limited by the access policy in `deploy/k8s/rag-api/rag-api.yaml` (ConfigMap `rag-api-access`): `moks-cms` writes `cms_content`; `moks-seo-agent` writes `seo_intel` and reads `cms_content`; `moks-sre-agent` writes `sre_knowledge`; `repo-indexer` writes `github_repos`; `rag-playground` signs in to the Docling Playground and writes `github_repos`; `open-webui` reads everything; `rag-eval` (the evaluation job) reads everything and has `"eval"`: it may force the reranker on or off per search, read `GET /admin/reranker` and draft eval questions (`POST /eval/draft`); `rag-ml` (the training job) reads everything and has `"eval"` (it sets `fusion_weights` and an `"auto"` search's `route`, reads the fusion lists, embeds and labels queries); `rag-admin` may use `/admin/*` (admin implies `"eval"` and `"ml"`). `"ml": true` lets a service read the model registry and set overrides without index admin (moks-cms's ML card, later). With its own token, a caller's logs and metrics carry the token's service, whatever `X-Service-Name` says.

The 0.1.0 shared `RAG_BEARER_TOKEN` keeps full access while `RAG_SHARED_TOKEN_ENABLED` is `"true"`, so nothing breaks during the move. To move one caller (no code change in the caller: each one already reads its token from its own Secret):

```bash
scripts/issue-service-token.sh moks-cms         # Secret jithendar/jithendar-com-rag (key token)
scripts/issue-service-token.sh moks-seo-agent   # Secret jithendar/seo-agent-rag (RAG_BEARER_TOKEN)
scripts/issue-service-token.sh moks-sre-agent   # Secret moks-sre/moks-rag-client (RAG_BEARER_TOKEN)
scripts/issue-service-token.sh open-webui       # rag-secrets OPEN_WEBUI_RAG_TOKEN
scripts/issue-service-token.sh repo-indexer     # Secret rag/repo-indexer-rag (RAG_BEARER_TOKEN), for CronJob repo-index
scripts/issue-service-token.sh rag-playground   # Secret rag/rag-playground-token (key token), to sign in to the Docling Playground
scripts/issue-service-token.sh rag-eval         # Secret rag/rag-eval-rag (RAG_EVAL_TOKEN), for CronJob rag-eval
scripts/issue-service-token.sh rag-ml           # Secret rag/rag-ml-rag (RAG_ML_TOKEN), for CronJob rag-ml
```

Then restart the caller it names and check rag-api's log lines show `"auth": "service-token"` for it. When no request uses `"auth": "shared-token"` any more, set `RAG_SHARED_TOKEN_ENABLED` to `"false"` in `deploy/k8s/rag-api/rag-api.yaml`. Open WebUI keeps its connection key in its database once it was saved in Admin → Settings → Connections; then paste the new token there too.

## Index versions

Each logical collection is a Qdrant **alias** for a physical collection `<name>__<INDEX_VERSION>` (now `v2`). The index version covers everything that decides what a stored point looks like: chunking, the sparse encoder, the embedded text and the payload. On start-up rag-api creates the physical collections of its version and:

- replaces an **empty** 0.1.0 collection (a real collection named `cms_content` etc.) with the alias, at once;
- keeps a **non-empty** 0.1.0 collection in service (`mode: legacy`, writes also go to `__v2`) until `POST /admin/collections/{name}/promote?drop_legacy=true`, because 0.1.0 points do not carry their source document and only the callers can re-send them.

Every chunk 0 stores its source document, so a later version bump needs no caller: set `INDEX_VERSION`, deploy (writes now go to the old and the new version, reads stay on the old one), then

```bash
curl -X POST -H "Authorization: Bearer $ADMIN" "http://rag-api.rag.svc.cluster.local:8000/admin/collections/cms_content/rebuild?promote=true"
curl -H "Authorization: Bearer $ADMIN" http://rag-api.rag.svc.cluster.local:8000/admin/collections   # progress
curl -X DELETE -H "Authorization: Bearer $ADMIN" http://rag-api.rag.svc.cluster.local:8000/admin/physical/cms_content__v2   # later, the old version
```

Re-ingesting never deletes first: new chunks are written under new point ids, then older versions of the `doc_id` are removed, so a search never sees the document missing and a failed write keeps the previous version.

Ingests of one document (same collection and `doc_id`) take turns, in arrival order; different documents still run side by side. A caller that gives up before rag-api answers and sends the same document again therefore waits for the first send and then gets `"unchanged": true`, instead of embedding it a second time beside the first (that is how moks-cms's 10-second retries used to queue bge-m3 into 504s). The `rag_ingest` log line carries `waited_for_same_document_s`; `rag_api_ingests_waiting_for_document` counts the ones waiting.

## Limits and tuning

All of these are empty in `deploy/k8s/rag-api/rag-api.yaml`, which means **no limit**; set numbers there when you want one.

| Variable | What it bounds |
| --- | --- |
| `INGEST_MAX_CONCURRENCY` | ingests (parse + embed + write) running at once; queries never wait for a slot, so a bulk reindex cannot queue them behind it |
| `MAX_UPLOAD_BYTES` | largest `/ingest` body (413 above it) |
| `DOCLING_TIMEOUT_SECONDS` | one file conversion in docling-serve (rag-api polls its async API, so no single HTTP request waits for the whole conversion) |
| `MAX_HISTORY_MESSAGES` | earlier chat messages forwarded to the model |
| `DEFAULT_MIN_DENSE_SCORE` | cosine floor for chat retrieval (requests can send `min_dense_score`); an active `min_dense_score` model replaces it ([ML models](#ml-models)) |
| `QUERY_LOG_RETENTION_DAYS` | days query log and feedback rows are kept ([ML data](#ml-data)) |
| `EVAL_RECALL_FLOORS` | Recall@3 alert floor per collection, JSON `{"cms_content": <floor>}`: `RagEvalRecallBelowFloor` fires under it |
| `RERANKER_ENABLED`, `RERANKER_CANDIDATES`, `RERANKER_TIMEOUT_MS`, `RERANKER_MAX_CONCURRENT`, `RERANKER_THREADS` | the optional cross-encoder (`cross-encoder/ms-marco-MiniLM-L6-v2` int8, baked into the image, same model and pins as moks-seo-agent). Off; switch it on only when CronJob rag-eval's verdict passes ([Retrieval evaluation](#retrieval-evaluation)), measured with the values you will deploy. rag-api's CPU limit is 2 for it. With `RERANKER_THREADS` empty, ONNX Runtime picks its thread count from the node's CPUs, which can be more than the container's limit (`GET /admin/reranker` shows both). |

## Observability

rag-api serves Prometheus metrics on `:9464` (`METRICS_PORT`), never routed by the edge; Prometheus job `rag-api` finds the pods through the headless Service `rag-api-metrics`. Labels use the authenticated service (`shared-token` for the shared token), never a claimed name.

| Metric | Meaning |
| --- | --- |
| `rag_api_http_requests_total`, `rag_api_http_request_duration_seconds` | by route template; streams are timed to their last byte |
| `rag_api_stage_duration_seconds{stage}` | `embed_query`, `embed_documents`, `search`, `rerank`, `docling`, `llm`, `condense` |
| `rag_api_retrievals_total`, `rag_api_retrieval_zero_hits_total` | searches and empty results, by service and collection |
| `rag_api_llm_tokens_total{service,model,purpose,kind}` | tokens LiteLLM reported (`purpose`: answer, chat, condense, task), streamed answers included |
| `rag_api_ingests_total{outcome}`, `rag_api_ingest_chunks_total`, `rag_api_ingests_in_progress`, `rag_api_ingests_waiting`, `rag_api_ingests_waiting_for_document` | the write path |
| `rag_api_upstream_errors_total{dependency,kind}` | failed calls to bge-m3, qdrant, docling-serve, litellm |
| `rag_api_collection_info{collection,physical,mode}` | which physical collection each alias serves |
| `rag_api_reranks_total{outcome}` | reranker outcomes per search (applied, off, unavailable, busy, timeout, error) |
| `rag_api_ml_decisions_total{kind,collection,mode}` | searches that consulted a model kind, by what they used: `model`, `rule`, or `request` (their own value) |
| `rag_api_ml_fallbacks_total{kind,collection}` | searches where the model's (or the request's) value failed and the rule was used instead (`fusion_weights`: Qdrant refused the weights; `router`: the router could not route; `ranker`: it could not score) |
| `rag_api_db_writes_total{table,outcome}` | rows written to database `rag` ([ML data](#ml-data)); `error` never fails a search |
| `rag_api_db_up`, `rag_eval_recall_at_3{collection}`, `rag_eval_last_run_timestamp_seconds{collection}`, `rag_eval_recall_at_3_floor{collection}` | read from the database at each scrape (only with `DATABASE_URL`): it answered; the latest live eval run's Recall@3 and when it finished; your alert floor |

The stage histogram has a bucket boundary at 0.4 s, the reranker's activation limit, so whether live reranks stay under
400 ms is read exactly rather than interpolated. In Prometheus (job `rag-api`), once the reranker runs:

```promql
# share of reranks that took 400 ms or less over the last day (the p95 is under 400 ms when this is >= 0.95)
sum(increase(rag_api_stage_duration_seconds_bucket{stage="rerank", le="0.4"}[1d]))
  / sum(increase(rag_api_stage_duration_seconds_count{stage="rerank"}[1d]))
# p95 estimate (interpolated within a bucket)
histogram_quantile(0.95, sum by (le) (rate(rag_api_stage_duration_seconds_bucket{stage="rerank"}[1d])))
```

Every request writes one JSON `http_request` log line (request id, service, auth, path, status, duration) besides
uvicorn's access line. Kubernetes probes that succeed (`GET /health`, `GET /ready`) write nothing: no `http_request`,
no access line, no httpx line for the Qdrant call `/ready` makes. They are still counted in
`rag_api_http_requests_total`. A failing probe is logged: `readiness_failed` with the cause, then the access line and
`http_request` with its status.

## Retrieval evaluation

`python -m rag_api.eval` asks a running rag-api a question set (`POST /query` with `include_answer: false`, so no LLM
cost) and reports Recall@k, MRR, per type and tag, misses, what no-answer questions got back (with `dense_score`, to
calibrate `min_dense_score`), and the server-side time of each step. Question sets shipped in the image
(`app/src/rag_api/eval_sets/`, [Eval sets](#eval-sets)): **`cms_content`**, moks-seo-agent's 95-question blog set (11
no-answer), copied from moks-cms (`seo-agent/app/data/rag_eval.yaml` at e390cba, the file's header says how); copy it
again when it changes there. Run it before and after any retrieval change (chunking, reranker, floor) and compare. The
report's `eval_set_status` says whether the set is confirmed; a draft can be measured, but trains nothing.

### The reranker: measure, then decide

The reranker is switched on only when it is better by enough and fast enough, measured here: **+3 points of Recall@3
and a rerank p95 under 400 ms**. CronJob `rag-eval` (`deploy/k8s/rag-eval/rag-eval.yaml`, Application
`moks-rag-eval`) measures both on rag-api as it runs, with no restart: every question with the reranker off, then
forced on for those searches only (`"rerank": "on"`, allowed to its token by `"eval"`), one question at a time. Each
on-pass gets a verdict: **pass**, **fail**, or **inconclusive** when some searches were not reranked (timeout, busy,
unavailable). It runs every Sunday at 05:17 UTC (also the `live` pass, stored in [ML data](#ml-data)) and whenever you
start it.

Once, before the first run:

```bash
scripts/issue-service-token.sh rag-eval      # Secret rag/rag-eval-rag; restarts rag-api
```

and check that `cms_content` holds the posts (otherwise every recall is 0): Qdrant's UI (`/qdrant/dashboard`,
collection `cms_content__v2`, points), or `GET /admin/collections` with the rag-admin token. If it is empty: moks-cms
Admin → Integrations → Hybrid RAG → Reindex all posts.

**Run it:** Argo CD → Application `moks-rag-eval` → CronJob `rag-eval` → ⋮ → **Create Job**, then the job's pod →
Logs. Or:

```bash
kubectl -n rag create job --from=cronjob/rag-eval rag-eval-$(date +%s)
kubectl -n rag logs -f job/<that name>
```

The log ends with one line per pass and the verdicts; the JSON report is above them:

| Key | What |
| --- | --- |
| `model_check` | the int8 model against fp32 on the eval pod's CPU (below) |
| `server_before`, `server_after` | `GET /admin/reranker`: rag-api's switch, model (loaded, load error), limits, and its node (architecture, int8 CPU features, CPU limit) |
| `passes[]` | per pass: Recall@k, MRR, per type/tag, no-answer, misses; `latency_ms` (`client`, `embed_query`, `search`, `rerank`: p50, p95, max, nearest rank); `reranker` (outcomes, candidates read) |
| `compare{}` | per on-pass vs off: Recall@k gain in points, MRR, questions improved and worsened, `rerank_p95_ms`, `verdict` |

**Measure what you will deploy.** A forced search uses the server's other reranker settings (`RERANKER_THREADS`,
`RERANKER_TIMEOUT_MS`, `RERANKER_MAX_CONCURRENT`, the CPU limit, now 2): set them first. An on-pass reranks
max(top_k, candidates); each search asks for 20 chunks (4 × the largest k, to rank distinct documents), so it reranks
20, or `RERANKER_CANDIDATES` if larger. To compare counts, add `--rerank-candidates` and the counts to the CronJob's
`args`; for counts under 20 lower `--top-k` too (the report notes a pass that read more than it asked for). With 95
searches, the p95 is the 5th-slowest. The questions run one at a time beside rag-api's usual traffic: concurrent
searches would queue for the reranker. Forcing the reranker on loads the model in rag-api even while it is switched
off, and it stays loaded until rag-api restarts (memory not measured yet: `kubectl -n rag top pod -l app=rag-api`
before and after).

**When it passes:** set `RERANKER_ENABLED: "true"` and the values it was measured with in
`deploy/k8s/rag-api/rag-api.yaml`, then watch the live share under 400 ms ([Observability](#observability)).

**amd64.** The image bakes `onnx/model_qint8_arm64.onnx`; at the pinned revision that file is byte for byte the
repository's `model_qint8_avx512.onnx` and `model_qint8_avx512_vnni.onnx` too (same sha256), one signed-int8 export
that ONNX Runtime runs on both architectures with different int8 kernels. `python -m rag_api.rerank_check` scores fixed
cases (`rerank_reference.json`) and compares them with the fp32 export's scores: the same best passage, the same order
for passages at least 1 logit apart, no score more than 1.0 off (at most 0.43 when the reference was written, on an
Apple M-series Mac, arm64, onnxruntime 1.32.0). CI runs it in the image on both architectures (on GitHub's runners,
not the cluster's CPUs); rag-eval runs it on the cluster (`--check-model`). Its `host.int8_cpu_features` shows which
int8 instructions the node has (`avx512_vnni`, `avx_vnni`, `amx_int8`; with `avx2` alone ONNX Runtime uses slower
kernels). The eval pod and rag-api can land on different nodes: `server_after.host` is rag-api's. When the model in
`app/Dockerfile` changes, run `python scripts/rerank_reference.py` (it downloads the model) and commit the new
reference.

### By hand

```bash
kubectl -n rag port-forward svc/rag-api 8000:8000 &
RAG_EVAL_TOKEN=... python -m rag_api.eval --questions cms_content --k 1 3 5 --json report.json
RAG_EVAL_TOKEN=... python -m rag_api.eval --questions cms_content --compare-rerank \
  --min-recall3-gain 0.03 --max-p95-ms 400          # needs a token with "eval"
```

`--questions` also takes a file (`--doc-id-template 'blog:{slug}'` for one with `slugs`); `python -m rag_api.eval -h`
lists every option.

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

## ML data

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
| `rag_ml_models`, `rag_ml_overrides` | the training job (CronJob rag-ml) and `PUT /ml/models/{kind}` | every trained version with its held-out metrics and the rule's, and the owner's overrides ([ML models](#ml-models)) |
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

## ML models

moks-rag's models follow the rules of moks-cms's (seo-agent `app/seo_ml/`, its docs/seo/ML.md):

- Every model has a **rule fallback**. A version is **active only if it beat its rule on held-out data**, and only for a
  collection that has its own confirmed eval set ([Eval sets](#eval-sets)).
- **Stale means the rule**: a version older than 14 days (two weekly runs) is not used.
- You **override** each model live: `auto` (the activation rule), `rule`, `model`.
- **No training in a request or in rag-api**: CronJob `rag-ml` trains, rag-api only loads.
- Models are **numpy arrays** (npz loaded with `allow_pickle=False`), never pickle.
- **A search never fails because of a model**: it falls back to the rule and says why.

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

#### min_dense_score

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

#### fusion_weights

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

#### router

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

#### ranker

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

### Model or rule (`ml/registry.py`)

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

### Training (CronJob `rag-ml`)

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

### Reading and overriding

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

## Upgrading to 0.2.0

1. Deploy (merge). On start-up the empty 0.1.0 collections become aliases for `__v2` (on 2026-11-26 all three had 0 points). If one has points by then, it stays in service as `legacy`: re-send its documents from the caller (moks-cms Admin → Integrations → Hybrid RAG → Reindex all posts; seo-agent `seo_intel_sync_flow`; `moks shared-kb sync --all`), then `promote?drop_legacy=true`.
2. Callers need no change: they already send `doc_id` and `collection`, and keep the shared token until step 3.
3. Issue per-service tokens ([Access](#access-per-service-tokens)), then switch the shared token off.
4. Merge the Prometheus job `rag-api` (k8s-deployments) so the metrics are scraped.

**Rolling back to 0.1.0** after the aliases exist: 0.1.0 creates real collections named `sre_knowledge` etc. and cannot
while aliases of those names exist, so first remove the aliases (Qdrant `POST /collections/aliases` with
`delete_alias` for each), then deploy the old image; 0.1.0 starts with empty collections and the callers re-send.

---

## Local Development & CI/CD

```bash
cd app
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests
pytest -v
node --test tests/frontend/*.test.mjs    # the playground's JavaScript (no packages)
```

The playground's other tests:

```bash
pip install -e ".[dev,e2e]" && playwright install chromium   # or have Google Chrome installed
pytest tests/e2e                                             # the whole workflow in a browser, phone and desktop
kubectl -n rag port-forward deploy/docling-serve 15001:5001 &
DOCLING_IT_URL=http://127.0.0.1:15001 pytest tests/integration -s   # the sample documents on the real docling-serve
```

The sample documents (`tests/fixtures/documents`: text, scanned and complex-table PDFs, DOCX, PPTX, XLSX, HTML, PNG, JPEG) are written by `tests/integration/make_documents.py`; `tests/fixtures/docling` are real docling-serve 1.39.0 answers.

The tests run a real `QdrantStore` on qdrant-client's in-memory mode (no server). In-memory Qdrant ignores payload indexes, so index behaviour is only exercised on the cluster.

The trainers' libraries are an extra, `pip install -e ".[dev,ml]"` (LightGBM needs libomp on macOS: `brew install
libomp`); rag-api and its tests never import them.

The database tests (`tests/test_db.py`) need a PostgreSQL where the test role may create databases (each test gets its
own); without one they skip. CI runs them on a `postgres:18` service container. Locally, for example:

```bash
initdb -D /tmp/rag-pg -U postgres --auth=trust && pg_ctl -D /tmp/rag-pg -o "-p 55432" -w start
RAG_TEST_DATABASE_URL=postgresql://postgres@127.0.0.1:55432/postgres pytest tests/test_db.py
```

Pushing changes under `app/**` to `main` triggers `.github/workflows/build-and-deploy.yaml`:
1. Runs `ruff` and `pytest` on `app/`; on pull requests also builds the image for arm64 and amd64 (not pushed).
2. Builds each architecture natively (`ubuntu-24.04-arm`, `ubuntu-24.04`), pushes `<sha>-arm64` and `<sha>-amd64`, then joins them into one multi-arch tag `ghcr.io/<owner>/moks-rag-api:<sha>` (and `:latest`) and checks it holds both. The rag-ml image (Dockerfile target `ml`) goes the same way as `<sha>-ml`, in the same package.
3. Updates both `newTag`s in `deploy/k8s/rag-api-image/kustomization.yaml` and commits back to `main` (`[skip ci]`), triggering ArgoCD auto-sync of `moks-rag-api`, `moks-rag-repo-index`, `moks-rag-eval` and `moks-rag-ml`.
