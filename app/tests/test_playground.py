"""The Docling Playground's API: sign-in, browsing, conversion jobs, indexing and clean-up, against
a fake GitHub, a fake docling-serve and a real QdrantStore on in-memory Qdrant.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rag_api.auth import TokenRegistry
from rag_api.errors import UpstreamError
from rag_api.playground import formats, inspection, session
from rag_api.playground.options import ConversionOptions
from rag_api.playground.repos import allowed_by, check_branch
from tests.conftest import build_client, make_settings
from tests.playground_fakes import (
    DOCUMENTS,
    PLAYGROUND_TOKENS,
    PNG,
    FakeDocling,
    FakeGitHub,
    playground_settings,
    recorded,
    result,
)

HEADER = {"X-Playground": "1"}


class Playground:
    def __init__(self, client: TestClient, github: FakeGitHub, fakes: dict[str, Any]) -> None:
        self.client = client
        self.github = github
        self.docling: FakeDocling = fakes["docling"]
        self.embeddings = fakes["embeddings"]
        self.qdrant = fakes["qdrant"]

    def sign_in(self, service: str = "rag-playground") -> None:
        self.client.cookies.clear()
        resp = self.client.post(
            "/playground/api/session", json={"token": PLAYGROUND_TOKENS[service]}
        )
        assert resp.status_code == 200, resp.text

    def get(self, route: str, /, **params: Any) -> dict[str, Any]:
        resp = self.client.get(f"/playground/api/{route}", params=params)
        assert resp.status_code == 200, resp.text
        return resp.json()

    def submit(self, paths: list[str], action: str = "test", **body: Any) -> Any:
        repo = body.pop("repo", "acme/handbook")
        branch = body.pop("branch", "main")
        commit = body.pop("commit_sha", None) or self.github.commit_of(repo, branch)
        payload = {
            "repo": repo,
            "branch": branch,
            "commit_sha": commit,
            "paths": paths,
            "action": action,
            **body,
        }
        return self.client.post("/playground/api/jobs", json=payload, headers=HEADER)

    def wait(self, job_id: str) -> dict[str, Any]:
        for _ in range(500):
            job = self.get(f"jobs/{job_id}")
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.01)
        raise AssertionError("the job did not finish")

    def run(self, paths: list[str], action: str = "test", **body: Any) -> dict[str, Any]:
        resp = self.submit(paths, action, **body)
        assert resp.status_code == 202, resp.text
        return self.wait(resp.json()["id"])

    def indexed(self) -> list[str]:
        return self.client.portal.call(self.qdrant.list_doc_ids, "github_repos")

    def stored(self, doc_id: str) -> dict[str, Any]:
        fields = (
            "repo",
            "path",
            "branch",
            "url",
            "blob_sha",
            "commit_sha",
            "indexed_via",
            "conversion_id",
            "converter",
            "filename",
            "title",
            "source",
            "ingested_by",
            "pages",
        )
        found = self.client.portal.call(
            self.qdrant.document_fields, "github_repos", {"doc_id": doc_id}, fields
        )
        return found[doc_id]


def make_playground(tmp_path: Path, fakes: dict[str, Any], **settings: Any) -> Iterator[Playground]:
    github = FakeGitHub()
    fakes = {**fakes, "docling": FakeDocling()}
    cfg = playground_settings(tmp_path, **settings)
    test_client = build_client(cfg, fakes, github_client=github.client())
    # https: the session cookie is Secure.
    test_client.base_url = test_client.base_url.copy_with(scheme="https")
    with test_client:
        yield Playground(test_client, github, fakes)


@pytest.fixture()
def playground(tmp_path: Path, fakes: dict[str, Any]) -> Iterator[Playground]:
    for pg in make_playground(tmp_path, fakes):
        pg.sign_in()
        yield pg


# --- the page and sign-in ---------------------------------------------------------------------


def test_the_page_is_never_cached_and_locks_down_what_it_may_load(playground: Playground) -> None:
    page = playground.client.get("/playground/")
    assert page.status_code == 200 and "Docling Playground" in page.text
    assert page.headers["cache-control"] == "no-store, no-transform"
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert "unsafe" not in page.headers["content-security-policy"]
    assert page.headers["x-content-type-options"] == "nosniff"
    for name in ("app.js", "api.js", "dom.js", "markdown.js", "model.js", "results.js"):
        asset = playground.client.get(f"/playground/static/{name}")
        assert asset.status_code == 200, name
        assert asset.headers["content-type"].startswith("text/javascript")
    assert playground.client.get("/playground/static/package.json").status_code == 404
    assert playground.client.get("/playground/static/..%2Fjobs.py").status_code == 404
    # The redirect is relative, so the gateway's /rag prefix and https are kept.
    moved = playground.client.get("/playground", follow_redirects=False)
    assert moved.status_code == 308 and moved.headers["location"] == "playground/"
    # Errors carry the headers too.
    assert playground.client.get("/playground/api/nope").headers["cache-control"].startswith("no-")


def test_there_is_no_playground_without_a_directory(fakes: dict[str, Any]) -> None:
    with build_client(make_settings(), fakes) as client:
        assert client.get("/playground/").status_code == 404
        assert client.post("/playground/api/session", json={"token": "x"}).status_code == 404


def test_sign_in_needs_a_token_that_may_use_the_playground(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    for pg in make_playground(tmp_path, fakes, root_path="/rag"):
        url = "/playground/api/session"
        assert pg.client.get(url).status_code == 401
        assert pg.client.post(url, json={"token": "wrong-token-000000000"}).status_code == 401
        refused = pg.client.post(url, json={"token": PLAYGROUND_TOKENS["moks-cms"]})
        assert refused.status_code == 403 and "set-cookie" not in refused.headers
        ok = pg.client.post(url, json={"token": PLAYGROUND_TOKENS["rag-playground"]})
        assert ok.json() == {"service": "rag-playground", "can_index": True, "repos": []}
        cookie = ok.headers["set-cookie"]
        for attribute in ("HttpOnly", "Secure", "SameSite=strict", "Path=/rag/playground"):
            assert attribute in cookie, cookie
        assert "Max-Age" not in cookie  # no PLAYGROUND_SESSION_HOURS: until the browser closes
        assert PLAYGROUND_TOKENS["rag-playground"] not in cookie


def test_the_admin_and_the_shared_token_may_sign_in(playground: Playground) -> None:
    playground.sign_in("rag-admin")
    assert playground.get("session")["service"] == "rag-admin"
    playground.client.cookies.clear()
    bearer = {"Authorization": "Bearer test-rag-bearer-token-123"}
    assert playground.client.get("/playground/api/session", headers=bearer).json()["can_index"]


def test_a_cookie_alone_may_not_change_anything(playground: Playground) -> None:
    resp = playground.client.post("/playground/api/jobs", json={})
    assert resp.status_code == 403 and "X-Playground" in resp.json()["detail"]


def test_a_session_ends_when_it_is_altered_expires_or_the_token_changes(
    playground: Playground, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = playground.client.app.state.tokens
    cookie = session.issue(registry, "rag-playground", 1)
    assert session.service_of(registry, cookie) == "rag-playground"
    payload, _, signature = cookie.partition(".")
    other = session.issue(registry, "rag-admin", 1).partition(".")[0]
    assert session.service_of(registry, f"{other}.{signature}") is None
    assert session.service_of(registry, "garbage") is None
    assert session.service_of(registry, f"{payload}.") is None
    later = time.time() + 7200
    monkeypatch.setattr(session.time, "time", lambda: later)
    assert session.service_of(registry, cookie) is None
    monkeypatch.undo()
    rotated = playground_settings(
        Path(playground.client.app.state.settings.playground_dir).parent,
        rag_service_tokens={**PLAYGROUND_TOKENS, "rag-playground": "a-new-token-0123456789"},
    )
    assert session.service_of(type(registry)(rotated), cookie) is None


def test_signing_out_ends_the_session(playground: Playground) -> None:
    assert playground.client.delete("/playground/api/session").status_code == 200
    assert playground.client.get("/playground/api/session").status_code == 401


def test_the_config_says_what_is_on(playground: Playground) -> None:
    config = playground.get("config")
    assert config["collection"] == "github_repos"
    assert config["docling"] == {
        "ok": True,
        "version": "docling-serve 1.39.0 docling 2.152.0",
        "error": "",
    }
    assert config["max_file_bytes"] is None and config["retention_hours"] is None
    assert config["github_authenticated"] is False
    labels = {f["label"] for f in config["formats"]}
    assert {"PDF", "Word", "PowerPoint", "Excel", "HTML", "PNG image", "JPEG image"} <= labels


# --- repositories -----------------------------------------------------------------------------


def test_only_connected_repositories_are_listed_searched_and_paged(
    playground: Playground,
) -> None:
    listed = playground.get("repos")
    assert [r["name"] for r in listed["items"]] == ["acme/handbook", "acme/website"]
    assert listed["items"][1] == {
        "name": "acme/website",
        "default_branch": "master",
        "private": True,
        "description": "The public site",
    }
    assert [r["name"] for r in playground.get("repos", q="SITE")["items"]] == ["acme/website"]
    second = playground.get("repos", per_page=1, page=2)
    assert (second["pages"], second["total"], second["items"][0]["name"]) == (2, 2, "acme/website")
    # The listing is kept until a refresh asks GitHub again.
    calls = playground.github.requests.count("/orgs/acme/repos")
    playground.get("repos")
    assert playground.github.requests.count("/orgs/acme/repos") == calls
    playground.get("repos", refresh="true")
    assert playground.github.requests.count("/orgs/acme/repos") == calls + 1


@pytest.mark.parametrize("repo", ["acme/secret-stuff", "acme/old", "other/thing"])
def test_a_repository_that_is_not_connected_cannot_be_opened(
    playground: Playground, repo: str
) -> None:
    for path in (f"repos/{repo}/branches", f"repos/{repo}/files"):
        assert playground.client.get(f"/playground/api/{path}").status_code == 404
    resp = playground.submit(["a.md"], repo=repo, commit_sha="a" * 40)
    assert resp.status_code == 404
    assert not any(r.startswith(f"/repos/{repo}") for r in playground.github.requests)


def test_a_repository_taken_out_of_the_config_is_closed_at_once(
    playground: Playground,
) -> None:
    assert playground.get("repos/acme/website/branches")["items"] == ["master"]
    config = Path(playground.client.app.state.settings.repo_index_config)
    config.write_text(
        '{"orgs":["acme"],"include":["**/*.md"],"exclude_repos":["acme/website","acme/secret-stuff"]}'
    )
    assert playground.client.get("/playground/api/repos/acme/website/branches").status_code == 404
    assert [r["name"] for r in playground.get("repos")["items"]] == ["acme/handbook"]
    config.write_text("not json")
    resp = playground.client.get("/playground/api/repos")
    assert resp.status_code == 503 and "cannot be read" in resp.json()["detail"]


def test_a_sign_in_limited_to_some_repositories_sees_only_those(playground: Playground) -> None:
    mine = playground.run(["README.md"])
    theirs = playground.run(["index.html"], repo="acme/website", branch="master")
    playground.sign_in("scoped")
    assert [r["name"] for r in playground.get("repos")["items"]] == ["acme/handbook"]
    assert playground.client.get("/playground/api/repos/acme/website/files").status_code == 404
    assert [j["id"] for j in playground.get("jobs")["jobs"]] == [mine["id"]]
    for path in ("", "/files/0/markdown", "/files/0/inspection"):
        url = f"/playground/api/jobs/{theirs['id']}{path}"
        assert playground.client.get(url).status_code == 404
    gone = playground.client.delete(f"/playground/api/jobs/{theirs['id']}", headers=HEADER)
    assert gone.status_code == 404
    assert allowed_by("ACME/Handbook", ("acme/hand*",)) and not allowed_by("acme/x", ("b/*",))


def test_branches_list_the_default_first_and_can_be_searched(playground: Playground) -> None:
    found = playground.get("repos/acme/handbook/branches")
    assert found["items"] == ["main", "feature/new-docs"] and found["default_branch"] == "main"
    assert playground.get("repos/acme/handbook/branches", q="new")["items"] == ["feature/new-docs"]


def test_folders_are_browsed_and_files_described(playground: Playground) -> None:
    root = playground.get("repos/acme/handbook/files")
    assert root["branch"] == "main"
    assert root["commit_sha"] == playground.github.commit_of("acme/handbook", "main")
    names = [(e["type"], e["name"]) for e in root["entries"]]
    assert names[:3] == [("dir", "docs"), ("dir", "src"), ("dir", "web")]
    assert ("file", "README.md") in names
    assert not {"link", "module"} & {n for _, n in names}  # symlink and submodule

    office = playground.get("repos/acme/handbook/files", path="docs/office")
    docx = office["entries"][0]
    assert (docx["name"], docx["extension"], docx["format"], docx["supported"]) == (
        "headings-and-tables.docx",
        "docx",
        "Word",
        True,
    )
    assert docx["path"] == "docs/office/headings-and-tables.docx" and docx["size"] > 0
    assert docx["index"] == "not_indexed"

    everything = playground.get("repos/acme/handbook/files", recursive="true")
    by_path = {e["path"]: e for e in everything["entries"]}
    assert "docs/office/slides.pptx" in by_path and "docs" not in by_path
    assert by_path["src/app.py"]["supported"] is False
    assert by_path["src/app.py"]["reason"] == "not a format the playground converts"
    # A listing at a commit is fetched once.
    trees = [r for r in playground.github.requests if "/git/trees/" in r]
    assert len(trees) == 1
    other = playground.get("repos/acme/handbook/files", branch="feature/new-docs", path="docs")
    assert any(e["name"] == "draft.md" for e in other["entries"])
    assert (
        playground.client.get(
            "/playground/api/repos/acme/handbook/files", params={"path": "nowhere"}
        ).status_code
        == 404
    )
    assert (
        playground.client.get(
            "/playground/api/repos/acme/handbook/files", params={"branch": "../main"}
        ).status_code
        == 422
    )


def test_a_repository_too_large_to_list_is_browsed_folder_by_folder(
    playground: Playground,
) -> None:
    playground.github.truncate = True
    listing = playground.get("repos/acme/handbook/files", path="docs/office", recursive="true")
    assert listing["truncated"] and not listing["recursive"]
    assert [e["name"] for e in listing["entries"]] == [
        "headings-and-tables.docx",
        "slides.pptx",
        "spreadsheet.xlsx",
    ]
    job = playground.run(["docs/office/slides.pptx"])
    assert job["status"] == "done"


def test_the_rate_limit_is_explained(playground: Playground) -> None:
    playground.github.rate_limited = True
    resp = playground.client.get("/playground/api/repos")
    assert resp.status_code == 429 and "repo-index-github" in resp.json()["detail"]


def test_the_github_token_goes_to_github_and_never_to_the_browser(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    secret = "github-token-that-must-not-leak"
    for pg in make_playground(tmp_path, fakes, github_token=secret):
        pg.sign_in()
        seen = [pg.client.get("/playground/api/config").text]
        seen.append(pg.client.get("/playground/api/repos").text)
        seen.append(pg.client.get("/playground/api/repos/acme/handbook/files").text)
        job = pg.run(["README.md"])
        seen.append(pg.client.get(f"/playground/api/jobs/{job['id']}").text)
        assert all(secret not in text for text in seen)
        assert set(pg.github.authorizations) == {f"Bearer {secret}"}
        stored = Path(pg.client.app.state.settings.playground_dir).rglob("*")
        assert all(secret.encode() not in p.read_bytes() for p in stored if p.is_file())


# --- test conversion --------------------------------------------------------------------------


def test_a_test_conversion_shows_everything_and_indexes_nothing(playground: Playground) -> None:
    playground.docling.results["complex-tables.pdf"] = recorded("complex-tables")
    job = playground.run(["docs/complex-tables.pdf", "README.md"])
    assert job["status"] == "done" and job["action"] == "test"
    assert job["progress"] == {"total": 2, "finished": 2, "failed": 0}
    first = job["files"][0]
    assert first["status"] == "done" and first["index"]["state"] == "not_requested"
    assert first["outputs"] == ["markdown", "json", "inspection"]
    assert first["stats"]["tables"] == 2 and first["stats"]["pages"] == 1
    assert first["confidence"] == "good" and first["processing_seconds"] > 0
    assert first["started_at"] <= first["finished_at"]
    assert any("fetched" in line["message"] for line in first["log"])
    assert playground.indexed() == [] and playground.embeddings.document_calls == []

    base = f"/playground/api/jobs/{job['id']}/files/0"
    markdown = playground.client.get(f"{base}/markdown")
    assert markdown.headers["content-type"].startswith("text/plain")
    assert "Revenue - 2025" in markdown.text
    download = playground.client.get(f"{base}/markdown", params={"download": "true"})
    assert download.headers["content-disposition"] == 'attachment; filename="complex-tables.pdf.md"'
    assert playground.client.get(f"{base}/json").json()["schema_name"] == "DoclingDocument"
    data = playground.client.get(f"{base}/inspection").json()
    assert [s["title"] for s in data["sections"]] == ["Revenue by region", "Headcount"]
    assert data["tables"][0]["rows"] == 6 and data["tables"][0]["cols"] == 4
    # Each file was fetched by its blob id, and only the selected ones.
    assert len([r for r in playground.github.requests if "/git/blobs/" in r]) == 2


def test_pictures_are_served_as_pictures_and_left_out_of_the_json_preview(
    playground: Playground,
) -> None:
    playground.docling.results["headings-and-tables.docx"] = recorded("headings-and-tables")
    job = playground.run(["docs/office/headings-and-tables.docx"], options={"images": True})
    file = job["files"][0]
    assert file["images"] == ["0.png"] and file["stats"]["pictures"] == 1
    base = f"/playground/api/jobs/{job['id']}/files/0"
    picture = playground.client.get(f"{base}/images/0.png")
    assert picture.headers["content-type"] == "image/png" and picture.content.startswith(b"\x89PNG")
    for name in ("job.json", "1.png", "..%2Fjob.json"):
        assert playground.client.get(f"{base}/images/{name}").status_code == 404
    preview = playground.client.get(f"{base}/json").json()
    assert "left out of the preview" in preview["pictures"][0]["image"]["uri"]
    full = playground.client.get(f"{base}/json", params={"download": "true"}).json()
    assert len(full["pictures"][0]["image"]["uri"]) > 1000


def test_the_options_reach_docling(playground: Playground) -> None:
    playground.run(
        ["docs/text.pdf"],
        options={
            "ocr": "force",
            "tables": "fast",
            "markdown": True,
            "json_output": False,
            "images": True,
            "page_from": 2,
            "page_to": 3,
        },
    )
    sent = playground.docling.calls[-1]["options"]
    assert sent["from_formats"] == "pdf" and sent["to_formats"] == ["md"]
    assert (sent["do_ocr"], sent["force_ocr"], sent["table_mode"]) == ("true", "true", "fast")
    assert (sent["include_images"], sent["image_export_mode"]) == ("true", "embedded")
    assert sent["page_range"] == ["2", "3"]
    playground.run(
        ["docs/office/slides.pptx"], options={"ocr": "off", "tables": "off", "page_from": 2}
    )
    sent = playground.docling.calls[-1]["options"]
    assert (sent["do_ocr"], sent["do_table_structure"]) == ("false", "false")
    assert sent["image_export_mode"] == "placeholder" and "page_range" not in sent


@pytest.mark.parametrize(
    "options",
    [
        {"markdown": False, "json_output": False},
        {"page_from": 3, "page_to": 2},
        {"page_from": 0},
        {"ocr": "sometimes"},
        {"unknown": 1},
    ],
)
def test_bad_options_are_refused(playground: Playground, options: dict[str, Any]) -> None:
    assert playground.submit(["README.md"], options=options).status_code == 422


def test_files_that_cannot_be_converted_fail_alone_with_a_reason(playground: Playground) -> None:
    playground.docling.results["scanned.pdf"] = result(
        status="failure", errors=[{"error_message": "could not load document " + "a" * 64}]
    )
    playground.docling.results["sign.png"] = UpstreamError("docling-serve", "unreachable")
    job = playground.run(
        ["broken.pdf", "large.pdf", "src/app.py", "docs/scanned.pdf", "web/sign.png", "README.md"]
    )
    assert job["status"] == "done_with_errors" and job["progress"]["failed"] == 5
    errors = {f["path"]: f["error"] for f in job["files"]}
    assert "not a valid PDF" in errors["broken.pdf"]
    assert "Git LFS" in errors["large.pdf"]
    assert "not a format" in errors["src/app.py"]
    assert errors["docs/scanned.pdf"] == "could not load document"
    assert errors["web/sign.png"] == "docling-serve unreachable"
    assert errors["README.md"] == ""
    # Nothing was sent to docling for the files that are not what they claim.
    assert [c["filename"] for c in playground.docling.calls] == [
        "scanned.pdf",
        "sign.png",
        "README.md",
    ]


def test_files_over_the_size_limit_are_refused_without_being_fetched(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    for pg in make_playground(tmp_path, fakes, playground_max_file_bytes=100):
        pg.sign_in()
        listing = pg.get("repos/acme/handbook/files", path="docs")
        reasons = {e["name"]: e.get("reason") for e in listing["entries"]}
        assert reasons["text.pdf"] == "larger than the file size limit"
        job = pg.run(["docs/text.pdf", "README.md"])
        assert "larger than the limit of 100 bytes" in job["files"][0]["error"]
        assert job["files"][1]["status"] == "done"
        assert len([r for r in pg.github.requests if "/git/blobs/" in r]) == 1


def test_the_timeout_reaches_docling(tmp_path: Path, fakes: dict[str, Any]) -> None:
    for pg in make_playground(
        tmp_path, fakes, docling_timeout_seconds=90, playground_conversion_timeout_seconds=30
    ):
        pg.sign_in()
        pg.run(["README.md"])
        assert pg.docling.calls[0]["timeout"] == 30
        assert pg.docling.calls[0]["options"]["document_timeout"] == "30"


def test_unknown_paths_and_commits_are_refused(playground: Playground) -> None:
    assert playground.submit(["nope.md"]).status_code == 422
    assert playground.submit(["docs"]).status_code == 422  # a folder
    assert playground.submit(["README.md"], commit_sha="f" * 40).status_code == 404
    assert playground.submit(["README.md"], commit_sha="main").status_code == 422
    assert playground.submit([]).status_code == 422


# --- convert & index --------------------------------------------------------------------------


def test_convert_and_index_stores_the_document_with_where_it_came_from(
    playground: Playground,
) -> None:
    playground.docling.results["text.pdf"] = result("# Report\n\nThe pelican cluster.\n")
    job = playground.run(["docs/text.pdf"], "index")
    file = job["files"][0]
    assert job["status"] == "done" and file["index"]["state"] == "indexed"
    assert file["index"]["chunks"] == 1
    doc_id = "acme/handbook/docs/text.pdf"
    assert playground.indexed() == [doc_id]
    stored = playground.stored(doc_id)
    assert stored["repo"] == "acme/handbook" and stored["path"] == "docs/text.pdf"
    assert stored["branch"] == "main" and stored["commit_sha"] == job["commit_sha"]
    assert stored["url"] == "https://github.com/acme/handbook/blob/main/docs/text.pdf"
    assert stored["source"] == stored["url"] and stored["title"] == "handbook · docs/text.pdf"
    assert stored["blob_sha"] == file["blob_sha"] and stored["filename"] == "text.pdf"
    assert stored["indexed_via"] == "playground" and stored["ingested_by"] == "rag-playground"
    assert "docling 2.152.0" in stored["converter"] and stored["conversion_id"]
    listing = playground.get("repos/acme/handbook/files", path="docs")
    entry = next(e for e in listing["entries"] if e["name"] == "text.pdf")
    assert (entry["index"], entry["indexed_by"]) == ("indexed", "playground")


def test_the_same_file_is_not_indexed_twice_and_a_change_is_reprocessed(
    playground: Playground,
) -> None:
    files = playground.github.repos["acme/handbook"]["branches"]["main"]
    doc_id = "acme/handbook/README.md"
    playground.run(["README.md"], "index")
    embedded = len(playground.embeddings.document_calls)

    # Another commit that leaves the file alone: nothing is embedded again.
    files["other.md"] = b"# other\n"
    again = playground.run(["README.md"], "index")
    assert again["files"][0]["index"]["state"] == "unchanged"
    assert len(playground.embeddings.document_calls) == embedded

    # Different conversion options: the text may differ, so it is indexed again.
    redone = playground.run(["README.md"], "index", options={"tables": "fast"})
    assert redone["files"][0]["index"]["state"] == "indexed"

    files["README.md"] = b"# Handbook\n\nRewritten.\n"
    listing = playground.get("repos/acme/handbook/files")
    entry = next(e for e in listing["entries"] if e["name"] == "README.md")
    assert entry["index"] == "changed"
    changed = playground.run(["README.md"], "index", options={"tables": "fast"})
    assert changed["files"][0]["index"]["state"] == "indexed"
    assert playground.indexed() == [doc_id]
    assert playground.stored(doc_id)["blob_sha"] == changed["files"][0]["blob_sha"]


def test_index_forces_markdown_and_leaves_pictures_out_of_the_text(
    playground: Playground,
) -> None:
    picture = "![Image](data:image/png;base64," + "A" * 400 + ")"
    playground.docling.results["text.pdf"] = result(f"# T\n\nBefore\n\n{picture}\n\nAfter\n")
    job = playground.run(
        ["docs/text.pdf"], "index", options={"markdown": False, "json_output": True, "images": True}
    )
    assert job["options"]["markdown"] is True
    text = playground.embeddings.document_calls[-1][0]
    assert "Before" in text and "base64" not in text


def test_what_was_not_converted_properly_is_not_indexed(playground: Playground) -> None:
    playground.docling.results["text.pdf"] = result(
        "# half\n", status="partial_success", errors=[{"error_message": "timeout", "page_no": 2}]
    )
    playground.docling.results["scanned.pdf"] = result("")
    playground.docling.results["sign.png"] = result("<!-- image -->")
    job = playground.run(
        ["docs/text.pdf", "docs/scanned.pdf", "web/sign.png", "broken.pdf"],
        "index",
        options={"ocr": "off"},
    )
    states = {f["path"]: f["index"]["state"] for f in job["files"]}
    assert set(states.values()) == {"skipped"}, states
    assert job["files"][0]["warnings"] == ["partly converted: see the log"]
    assert "OCR is off" in job["files"][1]["warnings"][0]
    assert playground.indexed() == []


def test_an_indexing_failure_keeps_the_conversion(playground: Playground) -> None:
    playground.embeddings.max_chars = 5
    job = playground.run(["README.md"], "index")
    file = job["files"][0]
    assert file["status"] == "done" and file["index"]["state"] == "failed"
    assert "context" in file["index"]["detail"] and job["status"] == "done_with_errors"


def test_only_a_whole_file_on_the_default_branch_head_can_be_indexed(
    playground: Playground,
) -> None:
    branch = playground.submit(["README.md"], "index", branch="feature/new-docs")
    assert branch.status_code == 422 and "default branch (main)" in branch.json()["detail"]
    pages = playground.submit(["docs/text.pdf"], "index", options={"page_from": 1, "page_to": 1})
    assert pages.status_code == 422 and "page range" in pages.json()["detail"]
    old = playground.github.commit_of("acme/handbook", "main")
    playground.github.repos["acme/handbook"]["branches"]["main"]["new.md"] = b"# new\n"
    stale = playground.submit(["README.md"], "index", commit_sha=old)
    assert stale.status_code == 409
    assert (
        playground.run(
            ["README.md"], "test", commit_sha=playground.github.commit_of("acme/handbook", "main")
        )["status"]
        == "done"
    )
    assert playground.indexed() == []


def test_indexing_needs_write_access(playground: Playground) -> None:
    playground.sign_in("viewer")
    assert playground.get("session")["can_index"] is False
    assert playground.submit(["README.md"], "index").status_code == 403
    assert playground.run(["README.md"])["status"] == "done"
    assert playground.indexed() == []


# --- jobs, retention, restarts ----------------------------------------------------------------


def test_a_running_job_can_be_cancelled_and_deleted(playground: Playground) -> None:
    playground.docling.delay = 30
    job_id = playground.submit(["README.md", "docs/text.pdf"]).json()["id"]
    for _ in range(200):
        if playground.get(f"jobs/{job_id}")["files"][0]["status"] == "converting":
            break
        time.sleep(0.01)
    running = playground.get(f"jobs/{job_id}")
    assert running["status"] == "running"
    assert running["files"][0]["detail"].startswith("docling-serve: pending (queue position 1)")
    playground.client.post(f"/playground/api/jobs/{job_id}/cancel", headers=HEADER)
    job = playground.wait(job_id)
    assert job["status"] == "cancelled"
    assert [f["status"] for f in job["files"]] == ["cancelled", "cancelled"]
    # The queue still works afterwards.
    playground.docling.delay = 0
    assert playground.run(["README.md"])["status"] == "done"

    directory = Path(playground.client.app.state.settings.playground_dir) / job_id
    assert directory.is_dir()
    assert (
        playground.client.delete(f"/playground/api/jobs/{job_id}", headers=HEADER).status_code
        == 200
    )
    assert not directory.exists()
    assert playground.client.get(f"/playground/api/jobs/{job_id}").status_code == 404


def test_no_source_file_is_written_to_disk(playground: Playground) -> None:
    playground.run(["docs/office/slides.pptx"])
    root = Path(playground.client.app.state.settings.playground_dir)
    assert sorted(p.name for p in root.rglob("*") if p.is_file()) == [
        "document.json",
        "document.md",
        "file.json",
        "inspection.json",
        "job.json",
    ]


def test_results_are_removed_after_the_retention_time(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    for pg in make_playground(tmp_path, fakes, playground_retention_hours=2):
        pg.sign_in()
        job = pg.run(["README.md"])
        manager = pg.client.app.state.playground_jobs
        assert manager.sweep(job["finished_at"] + 3600) == []
        assert manager.sweep(job["finished_at"] + 2 * 3600 + 1) == [job["id"]]
        assert pg.get("jobs") == {"jobs": []}
        assert not (Path(pg.client.app.state.settings.playground_dir) / job["id"]).exists()


def test_results_survive_a_restart_and_unfinished_ones_say_so(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    for pg in make_playground(tmp_path, fakes):
        pg.sign_in()
        done = pg.run(["README.md"])
        pg.docling.delay = 30
        cut = pg.submit(["README.md"]).json()["id"]
    for pg in make_playground(tmp_path, fakes):
        pg.sign_in()
        assert pg.get(f"jobs/{done['id']}")["status"] == "done"
        interrupted = pg.get(f"jobs/{cut}")
        assert interrupted["status"] == "interrupted"
        assert "restarted" in interrupted["files"][0]["error"]
        assert (
            "Converted body"
            in pg.client.get(f"/playground/api/jobs/{done['id']}/files/0/markdown").text
        )


def test_a_job_id_is_never_a_path(playground: Playground) -> None:
    for job_id in ("..", "%2e%2e", "0123456789abcdef"):
        assert playground.client.get(f"/playground/api/jobs/{job_id}").status_code == 404


def test_indexing_is_not_cut_off_by_cancel(playground: Playground) -> None:
    embed = playground.embeddings.embed_documents

    async def slow(texts: list[str]) -> Any:
        await asyncio.sleep(0.4)
        return await embed(texts)

    playground.embeddings.embed_documents = slow
    job_id = playground.submit(["README.md", "docs/text.pdf"], "index").json()["id"]
    for _ in range(200):
        if playground.get(f"jobs/{job_id}")["files"][0]["status"] == "indexing":
            break
        time.sleep(0.01)
    playground.client.post(f"/playground/api/jobs/{job_id}/cancel", headers=HEADER)
    job = playground.wait(job_id)
    first, second = job["files"]
    assert (first["status"], first["index"]["state"]) == ("done", "indexed")
    assert (second["status"], second["index"]["state"]) == ("cancelled", "skipped")
    assert playground.indexed() == ["acme/handbook/README.md"]


def test_a_qdrant_failure_while_indexing_keeps_the_conversion(playground: Playground) -> None:
    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise UpstreamError("qdrant", "unreachable", kind="unavailable")

    playground.qdrant.document_fields = broken
    file = playground.run(["README.md"], "index")["files"][0]
    assert file["status"] == "done" and file["outputs"]
    assert (file["index"]["state"], file["index"]["detail"]) == ("failed", "qdrant unreachable")


def test_rag_api_runs_on_when_the_playground_cannot_start(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    (tmp_path / "taken").write_text("a file where the directory should be")
    for pg in make_playground(tmp_path, fakes, playground_dir=str(tmp_path / "taken" / "jobs")):
        assert pg.client.get("/health").status_code == 200
        pg.sign_in()
        resp = pg.client.get("/playground/api/jobs")
        assert resp.status_code == 503 and "not writable" in resp.json()["detail"]


def test_no_service_can_take_the_shared_tokens_name() -> None:
    registry = TokenRegistry(
        make_settings(
            rag_service_tokens={"shared-token": "sneaky-token-0123456789"},
            rag_access_policy={},
        )
    )
    assert registry.resolve("sneaky-token-0123456789", "x", "r") is None
    assert any("reserved" in p for p in registry.problems)


# --- formats, inspection, options -------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(p.name for p in DOCUMENTS.iterdir()))
def test_the_sample_documents_are_recognised(path: str) -> None:
    assert formats.validate(path, (DOCUMENTS / path).read_bytes())


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("a.pdf", b"hello", "not a valid PDF"),
        ("a.docx", (DOCUMENTS / "spreadsheet.xlsx").read_bytes(), "not a valid Word"),
        ("a.xlsx", b"PK\x03\x04 truncated", "not a valid Excel"),
        ("a.png", (DOCUMENTS / "sign.jpg").read_bytes(), "not a valid PNG"),
        ("a.md", b"\x00\x01binary", "not a valid Markdown"),
        ("a.html", b"no markup at all", "not a valid HTML"),
        ("a.md", b"", "empty"),
        ("a.exe", b"MZ", "not a format"),
        ("pdf", b"%PDF-1.7", "not a format"),
    ],
)
def test_a_file_must_be_what_its_name_says(name: str, content: bytes, message: str) -> None:
    with pytest.raises(formats.InvalidFile, match=message):
        formats.validate(name, content)


def test_inspection_reads_real_docling_output() -> None:
    def of(name: str) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
        body = recorded(name)["document"]
        return inspection.inspect(body.get("md_content") or "", body.get("json_content"))

    data, _ = of("text-pdf")
    assert data["stats"]["pages"] == 3 and data["stats"]["sections"] == 3
    assert [s["page"] for s in data["sections"]] == [1, 2, 3]

    data, _ = of("complex-tables")
    merged = [c for c in data["tables"][0]["cells"] if c["text"] == "Revenue"]
    assert merged[0]["col_span"] == 2 and merged[0]["header"]

    data, images = of("headings-and-tables")
    assert data["stats"]["pages"] is None  # Word has no pages
    assert [(s["title"], s["level"]) for s in data["sections"]][:3] == [
        ("Platform Handbook", 0),
        ("Deployments", 1),
        ("Environments", 2),
    ]
    assert data["pictures"][0]["file"] == "0.png" and images[0][1].startswith(b"\x89PNG")

    data, _ = of("spreadsheet")
    assert [p["name"] for p in data["pages"]] == ["Servers", "Costs"]

    data, _ = of("slides")
    assert data["stats"]["pages"] == 3 and data["tables"][0]["page"] == 3


def test_without_json_the_structure_is_unknown_but_pictures_are_still_found() -> None:
    uri = "data:image/png;base64," + __import__("base64").b64encode(PNG).decode()
    data, images = inspection.inspect(
        f"# T\n\n![a]({uri})\n\n![b](data:text/html;base64,PGI+)\n", None
    )
    assert data["stats"]["tables"] is None and not data["has_json"]
    assert images == [("0.png", PNG)]


def test_a_data_uri_that_is_not_the_picture_it_claims_is_dropped() -> None:
    assert inspection.decode_image("data:image/png;base64,PHNjcmlwdD4=") is None
    assert inspection.decode_image("data:image/svg+xml;base64,PHN2Zy8+") is None


def test_the_conversion_fingerprint_follows_what_changes_the_text() -> None:
    base = ConversionOptions().fingerprint("1")
    assert ConversionOptions(images=True, json_output=False).fingerprint("1") == base
    assert ConversionOptions(ocr="off").fingerprint("1") != base
    assert ConversionOptions().fingerprint("2") != base


@pytest.mark.parametrize("bad", ["", "-x ", "a..b", "a//b", "/a", "a/", "a b", "a:b", "x.", "a\n"])
def test_bad_branch_names_are_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        check_branch(bad)
