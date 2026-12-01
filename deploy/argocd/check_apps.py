"""Check that the Argo CD Applications in deploy/argocd split the stack cleanly.

Contabo runs one Application per component (deploy/argocd/*-app.yaml); mk4 still runs the whole stack in one render
(deploy/k8s, its Application moks-rag-stack). This fails when:
  - two Applications render the same object (they would take it from each other on every sync);
  - an object of the whole stack is in no Application, or an Application renders an object the stack does not have;
  - an object differs between the two, other than a PersistentVolumeClaim's storageClassName (Contabo's local-path);
  - anything an Application renders asks for hcloud-volumes, which the Contabo cluster does not have;
  - a container image has neither a digest nor a fixed tag (rag-api's image left at :latest: its folder lost the
    ../rag-api-image component that sets the tag CI bumps);
  - an Application is still named moks-rag-stack (deploy-argocd-apps.yaml deletes that one on Contabo).
Only this repository's sources with a path are rendered; Helm charts (Qdrant) are not.

Run from the repository root: python3 deploy/argocd/check_apps.py (needs kubectl and PyYAML).
"""

import copy
import pathlib
import subprocess
import sys

import yaml

REPO = "https://github.com/mrjithendar/moks-rag.git"
STACK = "deploy/k8s"
RETIRED = "moks-rag-stack"


def render(path):
    out = subprocess.run(["kubectl", "kustomize", path], check=True, capture_output=True, text=True).stdout
    return [d for d in yaml.safe_load_all(out) if d]


def key(doc):
    meta = doc["metadata"]
    return f"{doc['kind']} {meta.get('namespace', '-')}/{meta['name']}"


def images(node):
    """Every container image in a rendered object (Deployments, StatefulSets, CronJobs, init containers)."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("containers", "initContainers") and isinstance(v, list):
                yield from (c["image"] for c in v if isinstance(c, dict) and "image" in c)
            else:
                yield from images(v)
    elif isinstance(node, list):
        for v in node:
            yield from images(v)


def comparable(doc):
    doc = copy.deepcopy(doc)
    if doc["kind"] == "PersistentVolumeClaim":
        doc["spec"].pop("storageClassName", None)
    return doc


def main():
    errors = []
    owners, docs = {}, {}
    for f in sorted(pathlib.Path("deploy/argocd").glob("*-app.yaml")):
        app = yaml.safe_load(f.read_text(encoding="utf-8"))
        name = app["metadata"]["name"]
        if name == RETIRED:
            errors.append(f"{f}: {RETIRED} is the Application this split retires; give it another name")
        spec = app["spec"]
        for source in spec.get("sources") or [spec["source"]]:
            if source.get("repoURL") != REPO or "path" not in source:
                continue
            for doc in render(source["path"]):
                k = key(doc)
                owners.setdefault(k, []).append(name)
                docs[k] = doc
                if "hcloud-volumes" in yaml.safe_dump(doc):
                    errors.append(f"{name} ({source['path']}): {k} asks for hcloud-volumes")
                for image in images(doc):
                    if "@sha256:" not in image and image.rsplit("/", 1)[-1].partition(":")[2] in ("", "latest"):
                        errors.append(f"{name} ({source['path']}): {k} runs {image}, neither a fixed tag nor a digest "
                                      "(rag-api's image needs components: [../rag-api-image])")

    for k, names in sorted(owners.items()):
        if len(names) > 1:
            errors.append(f"{k} is in more than one Application: {', '.join(names)}")

    stack = {key(d): d for d in render(STACK)}
    for k in sorted(stack.keys() - owners.keys()):
        errors.append(f"{k} is in {STACK} (mk4) but in no Application in deploy/argocd")
    for k in sorted(owners.keys() - stack.keys()):
        errors.append(f"{k} is in Application {owners[k][0]} but not in {STACK}: list its folder there")
    for k in sorted(stack.keys() & owners.keys()):
        if comparable(stack[k]) != comparable(docs[k]):
            errors.append(f"{k} differs between {STACK} and Application {owners[k][0]}")

    for e in errors:
        print(f"::error::{e}")
    if errors:
        return 1
    apps = sorted({n for names in owners.values() for n in names})
    print(f"OK: {len(stack)} objects, each in exactly one of {len(apps)} Applications: {', '.join(apps)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
