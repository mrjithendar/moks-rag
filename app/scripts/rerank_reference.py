"""Write src/rag_api/rerank_reference.json: the reranker's fp32 scores on fixed (question, passage)
cases, which `python -m rag_api.rerank_check` compares the image's int8 file with on whatever CPU it
runs on (CI on arm64 and amd64, the rag-eval job on the cluster).

Run it by hand when the model in app/Dockerfile changes (needs network; downloads ~115 MB):

    cd app && python scripts/rerank_reference.py

It downloads, at the Dockerfile's pinned revision and checked by sha256, the fp32 export
(onnx/model.onnx), the int8 file the image bakes and the tokenizer, then scores CASES with both.
The int8 scores are stored too, labelled with the machine that computed them, for comparison only:
the check's criteria are against fp32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import urllib.request
from importlib import metadata
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "src"))

from rag_api.rerank import CrossEncoderReranker  # noqa: E402

REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"  # app/Dockerfile RERANKER_REV
FILES = {
    # name in the model directory: (file at the revision, sha256)
    "fp32.onnx": (
        "onnx/model.onnx",
        "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
    ),
    "int8.onnx": (  # app/Dockerfile RERANKER_FILE / RERANKER_SHA256
        "onnx/model_qint8_arm64.onnx",
        "3573b6b9593cb2f75987a31815d409ca3dd8808629118fd20451bb1a5d90cec7",
    ),
    "tokenizer.json": (  # app/Dockerfile RERANKER_TOKENIZER_SHA256
        "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
}
OUT = APP / "src" / "rag_api" / "rerank_reference.json"

# Each case: a question and passages written to cover what retrieval hands the reranker: one that
# answers it, near misses on the same topic, and unrelated text. Not tuned to any result.
CASES: list[dict[str, object]] = [
    {
        "query": "How do I fix Istio 503 errors after enabling STRICT mTLS?",
        "passages": [
            "Istio 503 › After STRICT mTLS\nA 503 with UF or URX right after switching a namespace "
            "to STRICT usually means a client without a sidecar still sends plain text. Add the "
            "sidecar to the client, or keep PERMISSIVE until every caller has one.",
            "Istio basics › PeerAuthentication\nPeerAuthentication sets the mTLS mode for "
            "workloads: STRICT accepts only mutual TLS, PERMISSIVE accepts both.",
            "Gateway › TLS certificates\nThe ingress gateway terminates TLS with a certificate "
            "from cert-manager stored in the istio-ingress namespace.",
            "Kubernetes services › ClusterIP\nA ClusterIP Service gives a stable virtual address "
            "inside the cluster; kube-proxy forwards it to ready endpoints.",
            "Valkey › Sentinel\nSentinel watches the primary and promotes a replica when the "
            "primary stops answering.",
            "Nginx › 503 Service Unavailable\nNginx answers 503 when every upstream server is "
            "marked down or the limit_req zone rejects the request.",
            "Grafana › Dashboards\nDashboards are provisioned from JSON files by the sidecar, "
            "which watches ConfigMaps with a label.",
            "Python › virtual environments\nCreate one with python -m venv .venv and activate it "
            "before installing packages.",
        ],
    },
    {
        "query": "What is the difference between Helm and Kustomize?",
        "passages": [
            "Helm or Kustomize › Templates versus overlays\nHelm renders Go templates from "
            "values into manifests and tracks releases; Kustomize patches plain YAML with "
            "overlays and needs no templating language.",
            "Kustomize › Components\nA Kustomize Component is a reusable piece of kustomization "
            "that several overlays can include.",
            "Helm › Chart repositories\nhelm repo add registers a chart repository; helm search "
            "repo lists the charts it offers.",
            "Argo CD › Sync waves\nAnnotate resources with argocd.argoproj.io/sync-wave to order "
            "how an Application applies them.",
            "Terraform › State\nTerraform keeps what it created in a state file; store it "
            "remotely so a team shares one copy.",
            "Docker › Multi-stage builds\nA multi-stage Dockerfile builds in one stage and copies "
            "only the result into a small runtime image.",
            "Linux › cron\nA crontab line has five time fields followed by the command to run.",
            "Ansible › Roles\nA role groups tasks, handlers, templates and defaults so a playbook "
            "can reuse them.",
        ],
    },
    {
        "query": "kubectl rollout restart deployment stuck pending pods",
        "passages": [
            "Rollouts › Stuck in Pending\nNew pods of a rollout stay Pending when no node has the "
            "requested CPU or memory left; kubectl describe pod shows FailedScheduling with the "
            "reason. Lower the requests or add capacity, then the rollout continues.",
            "kubectl › rollout restart\nkubectl rollout restart deployment/<name> changes the pod "
            "template annotation so the Deployment replaces every pod.",
            "Kubernetes › PodDisruptionBudget\nA PDB limits how many pods of an application can "
            "be evicted at once during voluntary disruptions.",
            "KEDA › ScaledObject\nKEDA scales a Deployment on external metrics and can scale it "
            "to zero when there is no work.",
            "PostgreSQL › VACUUM\nVACUUM reclaims space from dead rows; autovacuum runs it in the "
            "background.",
            "Git › rebase\ngit rebase replays your commits on top of another branch to keep a "
            "linear history.",
            "Prometheus › Recording rules\nRecording rules precompute expensive queries and store "
            "the result as a new series.",
            "Cloudflare › Cache rules\nA cache rule decides which requests Cloudflare caches and "
            "for how long.",
        ],
    },
    {
        "query": "Why choose Valkey instead of Redis?",
        "passages": [
            "Why Valkey instead of Redis\nRedis changed its license in 2024; Valkey is the "
            "Linux Foundation fork under the BSD license, compatible with Redis clients and data.",
            "Valkey › ACL users\nEach application gets its own ACL user limited to its database "
            "numbers, so one tenant cannot read another's keys.",
            "Redis › Persistence\nRDB snapshots and the append-only file are Redis's two ways of "
            "keeping data across restarts.",
            "Memcached › Eviction\nMemcached evicts the least recently used items when memory is "
            "full.",
            "Kafka › Partitions\nA topic's partitions let consumers in a group read in parallel.",
            "CloudNativePG › Backups\nBarman Cloud archives WAL and base backups to object "
            "storage.",
            "HTTP › Status codes\n404 means the resource was not found; 410 that it is gone for "
            "good.",
            "JavaScript › Promises\nawait pauses an async function until the promise settles.",
        ],
    },
    {
        "query": "How does a cross-encoder reranker differ from embedding retrieval?",
        "passages": [
            "Reranking › Cross-encoder versus bi-encoder\nEmbedding retrieval encodes the "
            "question and each passage separately and compares vectors; a cross-encoder reads the "
            "question and one passage together and scores their relevance, which is slower but "
            "more precise, so it only reorders the first candidates.",
            "Embeddings › bge-m3\nbge-m3 produces 1024-dimensional dense vectors and runs on CPU "
            "through Ollama.",
            "Qdrant › Hybrid search\nQdrant fuses dense and sparse prefetch results with "
            "reciprocal rank fusion.",
            "BM25 › Term weighting\nBM25 scores a document by term frequency, saturated, and "
            "inverse document frequency.",
            "ONNX Runtime › Threads\nintra_op_num_threads sets how many threads one operator may "
            "use.",
            "Kubernetes › Probes\nA readiness probe failing removes the pod from its Service's "
            "endpoints.",
            "Terraform › Modules\nA module is a folder of Terraform files called with a source "
            "and inputs.",
            "Linux › systemd\nsystemctl enable starts a unit at boot; systemctl start starts it "
            "now.",
        ],
    },
    {
        "query": "How do I run Kafka on Windows?",
        "passages": [
            "Kafka › Partitions\nA topic's partitions let consumers in a group read in parallel.",
            "Windows › WSL\nWSL runs a Linux distribution on Windows, with its own file system.",
            "Kubernetes › Namespaces\nNamespaces divide one cluster between teams or applications.",
            "Docker Desktop › Resources\nDocker Desktop limits the CPUs and memory its virtual "
            "machine may use.",
            "Valkey › Sentinel\nSentinel watches the primary and promotes a replica when the "
            "primary stops answering.",
            "Python › virtual environments\nCreate one with python -m venv .venv and activate it "
            "before installing packages.",
            "Grafana › Alerting\nGrafana evaluates alert rules and sends notifications through "
            "contact points.",
            "Git › Line endings\ncore.autocrlf converts line endings between Windows and Unix "
            "checkouts.",
        ],
    },
]


def fetch(dest: Path) -> None:
    base = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
    for name, (path, sha) in FILES.items():
        target = dest / name
        if not target.exists():
            print(f"downloading {path}", file=sys.stderr)
            urllib.request.urlretrieve(f"{base}/{path}", target)  # noqa: S310 - fixed https URL
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != sha:
            raise SystemExit(f"{path}: sha256 {digest} is not the pinned {sha}")


def scores(model_dir: Path, model_file: str, cases: list[dict[str, object]]) -> list[list[float]]:
    work = model_dir / f"_{model_file}"
    work.mkdir(exist_ok=True)
    for name in ("tokenizer.json",):
        (work / name).write_bytes((model_dir / name).read_bytes())
    (work / "model.onnx").write_bytes((model_dir / model_file).read_bytes())
    model = CrossEncoderReranker(str(work), threads=1)
    return [
        [round(s, 5) for s in model.scores(str(c["query"]), list(c["passages"]))]  # type: ignore[arg-type]
        for c in cases
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", help="keep the downloads here (default: a temporary directory)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(args.dir or tmp)
        d.mkdir(parents=True, exist_ok=True)
        fetch(d)
        fp32 = scores(d, "fp32.onnx", CASES)
        int8 = scores(d, "int8.onnx", CASES)
    doc = {
        "model": REPO,
        "revision": REVISION,
        "fp32": {"file": FILES["fp32.onnx"][0], "sha256": FILES["fp32.onnx"][1]},
        "int8": {"file": FILES["int8.onnx"][0], "sha256": FILES["int8.onnx"][1]},
        "int8_scores_computed_on": {
            "arch": platform.machine(),
            "system": platform.system(),
            "onnxruntime": metadata.version("onnxruntime"),
        },
        "cases": [{**c, "fp32": f, "int8": i} for c, f, i in zip(CASES, fp32, int8, strict=True)],
    }
    OUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(APP)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
