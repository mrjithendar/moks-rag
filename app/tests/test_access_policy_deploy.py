"""The deployed access policy (deploy/k8s/rag-api/rag-api.yaml, ConfigMap rag-api-access) parses
and gives claim verification only to the callers that use it (KAN-235, moks-cms KAN-238)."""

from __future__ import annotations

import json
import re
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[2] / "deploy" / "k8s" / "rag-api" / "rag-api.yaml"


def deployed_policy() -> dict[str, dict]:
    text = DEPLOY.read_text(encoding="utf-8")
    m = re.search(r"policy\.json: \|\n((?:    .*\n|\n)+?)---", text)
    assert m, "policy.json block not found in rag-api.yaml"
    return json.loads(m.group(1))


def test_the_deployed_policy_parses() -> None:
    policy = deployed_policy()
    assert "moks-cms" in policy and "moks-seo-agent" in policy


def test_only_moks_cms_and_the_seo_agent_may_verify_claims() -> None:
    policy = deployed_policy()
    verifiers = {name for name, rules in policy.items() if rules.get("verify")}
    assert verifiers == {"moks-cms", "moks-seo-agent"}
    # the seo-agent verifies against cms_content, which it may read but not write
    seo = policy["moks-seo-agent"]
    assert "cms_content" in seo["read"] and "cms_content" not in seo.get("write", [])
