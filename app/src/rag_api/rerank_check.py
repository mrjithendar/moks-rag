"""Check the image's int8 reranker against the fp32 model, on the CPU this runs on.

    python -m rag_api.rerank_check [--model-dir DIR] [--threads N]

The image bakes one int8 file (app/Dockerfile RERANKER_FILE, onnx/model_qint8_arm64.onnx). At the
pinned revision that file is byte for byte the repository's model_qint8_avx512.onnx and
model_qint8_avx512_vnni.onnx as well (same sha256): one signed-int8 export, which ONNX Runtime runs
on arm64 and amd64. Its speed and its numbers can still depend on the CPU (int8 kernels differ with
AVX2, AVX-512, VNNI, Arm dot product), so this scores the fixed cases in rerank_reference.json and
compares them with the fp32 export's scores (scripts/rerank_reference.py). Per case:

- the same best passage as fp32;
- every two passages fp32 scores at least ORDER_GAP apart stay in the same order (the many
  unrelated passages that score nearly alike may swap: that changes nothing a search returns);
- no score further than MAX_ABS_DIFF from fp32's. Measured when the reference was written
  (2026-12-01, an Apple M-series arm64 Mac, onnxruntime 1.32.0): at most 0.43 logits.

It also says where it ran (architecture, int8 CPU features, CPU limit) and whether the model file is
the one the reference names. CI runs it in the image on both architectures; the rag-eval job runs it
on the cluster (--check-model). Exit status 0 = passed, 1 = failed, 2 = no model to check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from rag_api.rerank import CrossEncoderReranker, host_info

REFERENCE = Path(__file__).resolve().parent / "rerank_reference.json"
MAX_ABS_DIFF = 1.0
ORDER_GAP = 1.0


def compare_case(fp32: list[float], int8: list[float]) -> dict[str, Any]:
    """How one case's int8 scores agree with fp32's (see the module docstring)."""
    best_fp32 = max(range(len(fp32)), key=lambda i: fp32[i])
    best_int8 = max(range(len(int8)), key=lambda i: int8[i])
    swapped = [
        [i, j]
        for i in range(len(fp32))
        for j in range(len(fp32))
        if fp32[i] - fp32[j] >= ORDER_GAP and int8[i] <= int8[j]
    ]
    diff = max(abs(a - b) for a, b in zip(fp32, int8, strict=True))
    return {
        "same_best": best_fp32 == best_int8,
        "swapped_pairs": swapped,
        "max_abs_diff": round(diff, 4),
        "ok": best_fp32 == best_int8 and not swapped and diff <= MAX_ABS_DIFF,
    }


def check(model: Any, reference: dict[str, Any]) -> dict[str, Any]:
    cases = []
    for case in reference["cases"]:
        int8 = model.scores(case["query"], case["passages"])
        result = compare_case(case["fp32"], int8)
        cases.append({"query": case["query"], **result, "int8": [round(s, 4) for s in int8]})
    return {
        "ok": all(c["ok"] for c in cases),
        "max_abs_diff": max(c["max_abs_diff"] for c in cases),
        "criteria": {
            "same_best": True,
            "order_kept_for_gaps_of": ORDER_GAP,
            "max_abs_diff": MAX_ABS_DIFF,
        },
        "cases": cases,
    }


def run(
    model_dir: str | None = None,
    threads: int | None = None,
    reference_path: Path = REFERENCE,
    factory: Any = CrossEncoderReranker,
) -> dict[str, Any]:
    """The check's report; never raises for a missing or broken model (it says so instead)."""
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    directory = model_dir or os.environ.get("RERANKER_DIR", "")
    report: dict[str, Any] = {
        "model": reference["model"],
        "revision": reference["revision"],
        "host": host_info(),
        "model_dir": directory or None,
    }
    model_file = Path(directory) / "model.onnx"
    if not directory or not model_file.is_file():
        return {**report, "ok": False, "error": "no model.onnx (set RERANKER_DIR or --model-dir)"}
    sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
    report["file_sha256"] = sha
    report["file_is_reference_int8"] = sha == reference["int8"]["sha256"]
    try:
        model = factory(directory, threads)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return {**report, "ok": False, "error": f"model did not load: {type(exc).__name__}"}
    result = check(model, reference)
    result["ok"] = result["ok"] and report["file_is_reference_int8"]
    return {**report, **result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model-dir", help="default: RERANKER_DIR")
    parser.add_argument("--threads", type=int, help="ONNX Runtime threads (default: its own)")
    args = parser.parse_args(argv)
    report = run(args.model_dir, args.threads)
    print(json.dumps(report, indent=2))
    if "error" in report:
        print(f"rerank_check: {report['error']}", file=sys.stderr)
        return 2 if "no model.onnx" in report["error"] else 1
    verdict = "passed" if report["ok"] else "FAILED"
    print(
        f"rerank_check {verdict} on {report['host']['arch']} "
        f"(int8 features {report['host']['int8_cpu_features']}): "
        f"largest difference from fp32 {report['max_abs_diff']} logits",
        file=sys.stderr,
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
