"""The playground against a real docling-serve: the sample documents go through a job exactly as a
user's selection would (GitHub, Qdrant and bge-m3 are stood in for; docling-serve is not).

    kubectl -n rag port-forward deploy/docling-serve 15001:5001
    DOCLING_IT_URL=http://127.0.0.1:15001 pytest tests/integration

Skipped unless DOCLING_IT_URL is set. It converts a dozen tiny files and indexes nothing outside
this process.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import AsyncQdrantClient

from rag_api.store import QdrantStore
from tests.conftest import FakeEmbeddingClient, FakeLiteLLMClient, build_client
from tests.playground_fakes import (
    PLAYGROUND_TOKENS,
    FakeGitHub,
    documents,
    playground_settings,
)

URL = os.environ.get("DOCLING_IT_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="set DOCLING_IT_URL to a docling-serve")

BEARER = {"Authorization": f"Bearer {PLAYGROUND_TOKENS['rag-playground']}"}
REPO = "acme/samples"


class Live:
    def __init__(self, client: Any, github: FakeGitHub, qdrant: QdrantStore) -> None:
        self.client = client
        self.github = github
        self.qdrant = qdrant

    def run(self, paths: list[str], action: str = "test", **options: Any) -> dict[str, Any]:
        resp = self.client.post(
            "/playground/api/jobs",
            headers=BEARER,
            json={
                "repo": REPO,
                "branch": "main",
                "commit_sha": self.github.commit_of(REPO, "main"),
                "paths": paths,
                "action": action,
                "options": options,
            },
        )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["id"]
        deadline = time.time() + 600
        while time.time() < deadline:
            job = self.client.get(f"/playground/api/jobs/{job_id}", headers=BEARER).json()
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(1)
        raise AssertionError("the conversion did not finish in 10 minutes")

    def output(self, job: dict[str, Any], kind: str, index: int = 0) -> Any:
        url = f"/playground/api/jobs/{job['id']}/files/{index}/{kind}"
        resp = self.client.get(url, headers=BEARER)
        assert resp.status_code == 200, resp.text
        return resp.text if kind == "markdown" else resp.json()

    def one(self, path: str, **options: Any) -> tuple[dict[str, Any], str, dict[str, Any]]:
        job = self.run([path], **options)
        file = job["files"][0]
        assert file["status"] == "done", file
        print(f"\n{path}: {file['processing_seconds']} s, {file['stats']}, {file['warnings']}")
        return file, self.output(job, "markdown"), self.output(job, "inspection")


@pytest.fixture(scope="module")
def live(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Live]:
    settings = playground_settings(tmp_path_factory.mktemp("live"), docling_url=URL)
    github = FakeGitHub(
        {REPO: {"default": "main", "branches": {"main": documents()}, "private": False}}
    )
    Path(settings.repo_index_config).write_text('{"orgs":["acme"],"include":["**/*.md"]}')
    qdrant = QdrantStore(settings, client=AsyncQdrantClient(location=":memory:"))
    fakes = {
        "docling": None,  # the real client
        "embeddings": FakeEmbeddingClient(),
        "qdrant": qdrant,
        "litellm": FakeLiteLLMClient(),
    }
    with build_client(settings, fakes, github_client=github.client()) as client:
        config = client.get("/playground/api/config", headers=BEARER).json()
        assert config["docling"]["ok"], config["docling"]
        print(f"\n{config['docling']['version']}")
        yield Live(client, github, qdrant)


def test_text_pdf(live: Live) -> None:
    file, markdown, data = live.one("text.pdf")
    assert "pelican cluster" in markdown and "Capacity Planning" in markdown
    assert file["stats"]["pages"] == 3
    assert [s["page"] for s in data["sections"]] == [1, 2, 3]


def test_text_pdf_page_range(live: Live) -> None:
    _, markdown, _ = live.one("text.pdf", page_from=2, page_to=2)
    assert "Capacity Planning" in markdown and "pelican" not in markdown


def test_scanned_pdf_needs_ocr(live: Live) -> None:
    _, markdown, _ = live.one("scanned.pdf")
    assert "Walrus" in markdown and "4200" in markdown
    file, markdown, _ = live.one("scanned.pdf", ocr="off")
    assert "Walrus" not in markdown
    assert any("OCR is off" in w for w in file["warnings"])


def test_pdf_with_complex_tables(live: Live) -> None:
    _, markdown, data = live.one("complex-tables.pdf")
    assert "Narwhal" in markdown and "Headcount" in markdown
    revenue, headcount = data["tables"]
    assert (revenue["rows"], revenue["cols"]) == (6, 4)
    assert (headcount["rows"], headcount["cols"]) == (3, 3)
    assert any(c["text"] == "Revenue" and c["col_span"] == 2 for c in revenue["cells"])
    texts = {c["text"] for c in revenue["cells"]}
    assert {"Europe", "Asia", "120", "260"} <= texts
    _, _, fast = live.one("complex-tables.pdf", tables="fast")
    assert len(fast["tables"]) == 2
    _, _, off = live.one("complex-tables.pdf", tables="off")
    assert all(not t["cells"] or t["rows"] <= 1 for t in off["tables"]), off["tables"]


def test_docx_with_headings_tables_and_a_picture(live: Live) -> None:
    file, markdown, data = live.one("headings-and-tables.docx", images=True)
    assert "flamingo pipeline" in markdown and "| Production" in markdown
    assert [s["title"] for s in data["sections"]] == [
        "Platform Handbook",
        "Deployments",
        "Environments",
        "Usage",
    ]
    assert data["tables"][0]["rows"] == 3 and file["images"] == ["0.png"]


def test_pptx(live: Live) -> None:
    file, markdown, data = live.one("slides.pptx")
    assert "Roadmap Review" in markdown and "Ship the extraction playground" in markdown
    assert file["stats"]["pages"] == 3 and data["tables"][0]["page"] == 3


def test_xlsx(live: Live) -> None:
    _, markdown, data = live.one("spreadsheet.xlsx")
    assert "manatee-2" in markdown and "February" in markdown
    assert [p["name"] for p in data["pages"]] == ["Servers", "Costs"]
    assert len(data["tables"]) == 2


def test_html_and_images(live: Live) -> None:
    _, markdown, data = live.one("page.html")
    assert "capybara checklist" in markdown and data["tables"][0]["cols"] == 2
    for name in ("sign.png", "sign.jpg"):
        _, markdown, _ = live.one(name)
        assert "PANGOLIN" in markdown, name


def test_a_damaged_file_says_what_docling_said(live: Live) -> None:
    live.github.repos[REPO]["branches"]["main"]["damaged.pdf"] = b"%PDF-1.7\nnot really\n"
    job = live.run(["damaged.pdf"])
    file = job["files"][0]
    assert file["status"] == "failed" and file["conversion_status"] == "failure"
    assert "could not load" in file["error"], file["error"]


def test_convert_and_index_the_six_documents(live: Live) -> None:
    paths = [
        "text.pdf",
        "scanned.pdf",
        "complex-tables.pdf",
        "headings-and-tables.docx",
        "slides.pptx",
        "spreadsheet.xlsx",
    ]
    job = live.run(paths, "index")
    assert job["status"] == "done", [(f["path"], f["error"], f["index"]) for f in job["files"]]
    assert [f["index"]["state"] for f in job["files"]] == ["indexed"] * 6
    stored = live.client.portal.call(live.qdrant.list_doc_ids, "github_repos")
    assert stored == sorted(f"{REPO}/{p}" for p in paths)
    again = live.run(paths, "index")
    assert [f["index"]["state"] for f in again["files"]] == ["unchanged"] * 6
