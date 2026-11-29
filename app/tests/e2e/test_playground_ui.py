"""The playground in a real browser: sign in, pick a repository and files, convert, inspect,
compare and index, with GitHub, docling-serve, Qdrant and bge-m3 stood in for.

    pip install -e ".[dev,e2e]" && playwright install chromium     (or have Google Chrome)
    pytest tests/e2e

Skipped when Playwright or a browser is missing, unless PLAYGROUND_E2E_REQUIRED=1 (CI). Set
PLAYGROUND_E2E_SHOTS=<dir> to keep a screenshot of each page.
"""

from __future__ import annotations

import base64
import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from qdrant_client import AsyncQdrantClient

from rag_api.main import create_app
from rag_api.store import QdrantStore
from tests.conftest import FakeEmbeddingClient, FakeLiteLLMClient
from tests.playground_fakes import (
    PLAYGROUND_TOKENS,
    PNG,
    FakeDocling,
    FakeGitHub,
    default_repos,
    playground_settings,
    recorded,
    result,
)

REQUIRED = os.environ.get("PLAYGROUND_E2E_REQUIRED") == "1"
try:
    from playwright.sync_api import Page, expect, sync_playwright
except ImportError:  # pragma: no cover
    if REQUIRED:
        raise
    pytest.skip("Playwright is not installed", allow_module_level=True)

TOKEN = PLAYGROUND_TOKENS["rag-playground"]
LONG = "averyveryveryverylongwordwithoutanyplacetobreak" * 6
HOSTILE = f"""# Notes

<script>window.pwned = 1</script>
<img src=x onerror="window.pwned = 2">
[run me](javascript:window.pwned=3) and [a page](https://example.com/{LONG})
![remote](https://tracker.example.com/pixel.png)
![inline](data:image/png;base64,{base64.b64encode(PNG).decode()})

{LONG}

| {" | ".join(f"column {i}" for i in range(9))} |
|{"---|" * 9}
| {" | ".join(LONG[:30] for _ in range(9))} |

```
{LONG}
```
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def docling() -> FakeDocling:
    return FakeDocling()


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory, docling: FakeDocling) -> Iterator[str]:
    repos = default_repos()
    handbook = repos["acme/handbook"]["branches"]["main"]
    handbook[f"docs/{LONG[:90]}.md"] = b"# a very long file name\n"
    docling.results = {
        "complex-tables.pdf": recorded("complex-tables"),
        "text.pdf": recorded("text-pdf"),
        "headings-and-tables.docx": recorded("headings-and-tables"),
        "README.md": result(HOSTILE, {"texts": []}),
    }
    settings = playground_settings(tmp_path_factory.mktemp("playground"), root_path="/rag")
    app = create_app(
        settings,
        docling_client=docling,
        embedding_client=FakeEmbeddingClient(),
        qdrant_store=QdrantStore(settings, client=AsyncQdrantClient(location=":memory:")),
        litellm_client=FakeLiteLLMClient(),
        github_client=FakeGitHub(repos).client(),
    )

    async def gateway(scope: Any, receive: Any, send: Any) -> None:
        # The VirtualService rag/rag-api: /rag/x reaches rag-api as /x.
        if scope["type"] == "http":
            if not scope["path"].startswith("/rag/"):
                scope = {**scope, "path": "/not-routed"}
            else:
                scope = {**scope, "path": scope["path"][len("/rag") :]}
            scope["raw_path"] = scope["path"].encode()
        await app(scope, receive, send)

    port = _free_port()
    config = uvicorn.Config(gateway, host="127.0.0.1", port=port, log_level="warning")
    instance = uvicorn.Server(config)
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not instance.started:
        assert time.time() < deadline, "the server did not start"
        time.sleep(0.05)
    yield f"http://localhost:{port}/rag"
    instance.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    with sync_playwright() as playwright:
        problems = []
        for options in ({}, {"channel": "chrome"}):
            try:
                instance = playwright.chromium.launch(**options)
                break
            except Exception as exc:  # noqa: BLE001
                problems.append(str(exc).splitlines()[0])
        else:
            if REQUIRED:
                pytest.fail(f"no browser: {problems}")
            pytest.skip(f"no browser: {problems}")
        yield instance
        instance.close()


def _shot(page: Page, name: str) -> None:
    target = os.environ.get("PLAYGROUND_E2E_SHOTS")
    if target:
        Path(target).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(target) / f"{name}.png"), full_page=True)


SIDEWAYS = """() => {
  const out = [];
  const width = document.documentElement.clientWidth;
  if (document.documentElement.scrollWidth > width) out.push('page');
  for (const el of document.querySelectorAll('body *')) {
    const style = getComputedStyle(el);
    if (style.display === 'none' || style.position === 'fixed') continue;
    const box = el.getBoundingClientRect();
    const scrolls = /auto|scroll/.test(style.overflowX) && el.scrollWidth > el.clientWidth + 1;
    const cut = box.width > 0 && (box.right > width + 1 || box.left < -1);
    const name = el.tagName + '.' + el.className;
    const field = ['INPUT', 'SELECT', 'TEXTAREA'].includes(el.tagName);
    if (scrolls && !field) out.push('scrolls ' + name);
    if (cut) out.push('outside ' + name);
  }
  return out.slice(0, 8);
}"""


def _fits(page: Page, name: str) -> None:
    assert page.evaluate(SIDEWAYS) == [], f"sideways overflow on {name}"
    _shot(page, name)


def _sign_in(page: Page, url: str) -> None:
    page.goto(f"{url}/playground/")
    page.get_by_label("Token").fill(TOKEN)
    page.get_by_role("button", name="Sign in").click()
    expect(page.get_by_role("heading", name="Repository")).to_be_visible()


@pytest.mark.parametrize(("width", "height"), [(360, 740), (1280, 900)])
def test_the_whole_workflow(server: str, browser: Any, width: int, height: int) -> None:
    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda m: errors.append(m.text) if "Content Security" in m.text else None)
    requested: list[str] = []
    page.on("request", lambda r: requested.append(r.url))
    size = "phone" if width < 500 else "desktop"

    # Sign in.
    page.goto(f"{server}/playground/")
    expect(page.get_by_role("heading", name="Sign in")).to_be_visible()
    _fits(page, f"{size}-1-sign-in")
    page.get_by_label("Token").fill("not-the-token-0000000000")
    page.get_by_role("button", name="Sign in").click()
    expect(page.get_by_role("alert")).to_contain_text("not accepted")
    _sign_in(page, server)
    assert page.evaluate("() => localStorage.length + sessionStorage.length") == 0
    assert page.evaluate("() => document.cookie") == ""  # HttpOnly

    # Repository and branch.
    page.get_by_role("searchbox", name="Search repositories").fill("handbook")
    expect(page.get_by_role("button", name="acme/website")).to_have_count(0)
    page.get_by_role("button", name="acme/handbook").click()
    expect(page.get_by_role("button", name="feature/new-docs")).to_be_visible()
    _fits(page, f"{size}-2-repository")
    page.get_by_role("button", name="Browse main").click()

    # Files: folders, filters, select all, unsupported files apart.
    expect(page.get_by_role("button", name="docs/", exact=True)).to_be_visible()
    page.get_by_label("Include subfolders").check()
    expect(page.get_by_text("docs/office/slides.pptx")).to_be_visible()
    expect(page.get_by_text("Unsupported files (1)")).to_be_visible()
    page.get_by_text("Unsupported files (1)").click()
    expect(page.get_by_text("not a format the playground converts")).to_be_visible()
    _fits(page, f"{size}-3-files")
    page.get_by_role("button", name=".pdf 5").click()
    page.get_by_label("Select all 5 matching").check()
    expect(page.get_by_text("5 selected")).to_be_visible()
    page.get_by_label("Select all 5 matching").uncheck()
    expect(page.get_by_text("0 selected")).to_be_visible()
    page.get_by_role("button", name=".pdf 5").click()
    for name in (
        "README.md",
        "complex-tables.pdf",
        "text.pdf",
        "headings-and-tables.docx",
        "broken.pdf",
    ):
        page.locator("label.file", has_text=name).first.get_by_role("checkbox").check()
    expect(page.get_by_text("5 selected")).to_be_visible()
    page.get_by_role("button", name="Continue").click()

    # Options.
    expect(page.get_by_role("heading", name="Selected files (5)")).to_be_visible()
    page.get_by_label("Extract pictures").check()
    page.get_by_label("First page (PDF)").fill("1")
    expect(page.get_by_role("button", name="Convert & index")).to_be_disabled()
    expect(page.get_by_text("A page range cannot be indexed")).to_be_visible()
    page.get_by_label("First page (PDF)").fill("")
    expect(page.get_by_role("button", name="Convert & index")).to_be_enabled()
    _fits(page, f"{size}-4-convert")
    page.get_by_role("button", name="Test conversion").click()

    # Results: progress, per-file outcome, inspector tabs.
    expect(page.get_by_text("5 of 5 files")).to_be_visible(timeout=15000)
    expect(page.get_by_text("not a valid PDF").first).to_be_visible()
    expect(page.get_by_text("Choose a file above")).to_be_visible()
    _fits(page, f"{size}-5-results")
    page.get_by_role("button", name="README.md", exact=True).click()
    expect(page.get_by_role("heading", name="Original file")).to_be_visible()
    _fits(page, f"{size}-6-overview")
    page.get_by_role("tab", name="Markdown").click()
    expect(page.locator(".markdown")).to_contain_text("<script>window.pwned = 1</script>")
    expect(page.locator(".markdown img")).to_have_count(1)  # only the data: picture
    assert page.locator(".markdown script").count() == 0
    assert page.locator(".markdown a[href^='javascript']").count() == 0
    assert page.evaluate("() => window.pwned") is None
    assert not any("tracker.example.com" in u for u in requested)
    _fits(page, f"{size}-7-markdown-hostile")
    page.get_by_label("Show the Markdown source").check()
    expect(page.locator(".panel pre.text")).to_contain_text("# Notes")
    page.get_by_label("Show the Markdown source").uncheck()

    page.get_by_role("button", name="docs/complex-tables.pdf", exact=True).click()
    page.get_by_role("tab", name="Tables").click()
    expect(page.locator("table.grid")).to_have_count(2)
    expect(page.locator("table.grid th[colspan='2']")).to_contain_text("Revenue")
    _fits(page, f"{size}-8-tables")
    page.get_by_role("tab", name="JSON").click()
    expect(page.locator(".panel pre.text")).to_contain_text("DoclingDocument")
    _fits(page, f"{size}-9-json")
    with page.expect_download() as download:
        page.locator(".panel").get_by_role("link", name="Download").click()
    assert download.value.suggested_filename == "complex-tables.pdf.json"

    page.get_by_role("button", name="docs/text.pdf", exact=True).click()
    page.get_by_role("tab", name="Pages & sections").click()
    expect(page.locator(".outline li")).to_have_count(3)
    _fits(page, f"{size}-10-pages")
    page.get_by_role("button", name="docs/office/headings-and-tables.docx", exact=True).click()
    page.get_by_role("tab", name="Pictures").click()
    expect(page.locator("figure img")).to_have_js_property("complete", True)
    assert page.locator("figure img").evaluate("img => img.naturalWidth") == 480
    _fits(page, f"{size}-11-pictures")
    page.get_by_role("tab", name="Log").click()
    expect(page.locator("ul.log")).to_contain_text("fetched")
    _fits(page, f"{size}-12-log")

    # Compare two results side by side.
    page.get_by_label("Compare docs/text.pdf").check()
    page.get_by_label("Compare docs/complex-tables.pdf").check()
    expect(page.get_by_text("Chosen: text.pdf and complex-tables.pdf")).to_be_visible()
    page.get_by_role("button", name="Compare (2/2)").click()
    expect(page.locator(".columns article")).to_have_count(2)
    expect(page.locator(".columns")).to_contain_text("Quarterly Operations Report")
    expect(page.locator(".columns")).to_contain_text("Revenue by region")
    _fits(page, f"{size}-13-compare")

    # Convert & index, after a confirmation.
    page.get_by_role("link", name="Convert (5)").click()
    page.once("dialog", lambda dialog: dialog.dismiss())
    page.get_by_role("button", name="Convert & index").click()
    expect(page.get_by_role("heading", name="Selected files (5)")).to_be_visible()
    page.once("dialog", lambda dialog: dialog.accept())
    page.get_by_role("button", name="Convert & index").click()
    expect(page.get_by_text("5 of 5 files")).to_be_visible(timeout=15000)
    # The first window size indexes them; the second run finds the same versions already there.
    outcome = "indexed" if size == "phone" else "unchanged"
    expect(page.locator("table.stack .badge", has_text=outcome)).to_have_count(4)
    _fits(page, f"{size}-14-indexed")
    page.get_by_role("link", name="Files").click()
    expect(page.locator("label.file", has_text="README.md").first).to_contain_text("indexed")

    page.get_by_role("button", name="Sign out").click()
    expect(page.get_by_role("heading", name="Sign in")).to_be_visible()
    assert errors == []
    context.close()


def test_empty_and_error_states(server: str, browser: Any) -> None:
    context = browser.new_context(viewport={"width": 390, "height": 800})
    page = context.new_page()
    # Without the trailing slash: redirected, keeping /rag.
    page.goto(f"{server}/playground")
    expect(page).to_have_url(f"{server}/playground/")
    _sign_in(page, server)
    assert [c["path"] for c in context.cookies()] == ["/rag/playground"]
    page.get_by_role("searchbox", name="Search repositories").fill("nothing-like-this")
    expect(page.get_by_text("No repository matches")).to_be_visible()
    page.goto(f"{server}/playground/#/compare")
    expect(page.get_by_text("Choose two results to compare")).to_be_visible()
    page.goto(f"{server}/playground/#/convert")  # nothing selected: back to the start
    expect(page.get_by_role("heading", name="Repository")).to_be_visible()

    page.route("**/playground/api/repos?**", lambda route: route.abort())
    page.reload()
    expect(page.get_by_role("alert")).to_contain_text("did not answer")
    page.unroute("**/playground/api/repos?**")
    page.get_by_role("button", name="Try again").click()
    expect(page.get_by_role("button", name="acme/handbook")).to_be_visible()

    # A session that ends while the page is open goes back to the sign-in page.
    context.clear_cookies()
    page.get_by_role("link", name="Results").click()
    expect(page.get_by_role("heading", name="Sign in")).to_be_visible()
    context.close()


def test_the_job_list_follows_jobs_as_they_finish(
    server: str, browser: Any, docling: FakeDocling
) -> None:
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    _sign_in(page, server)
    page.get_by_role("button", name="acme/handbook").click()
    page.get_by_role("button", name="Browse main").click()
    page.locator("label.file", has_text="README.md").first.get_by_role("checkbox").check()
    page.get_by_role("button", name="Continue").click()
    entries = page.get_by_label("Job").locator("option")  # newest first

    def convert() -> None:
        page.get_by_role("link", name="Convert (1)").click()
        page.get_by_role("button", name="Test conversion").click()

    docling.delay = 3
    try:
        page.get_by_role("button", name="Test conversion").click()
        expect(entries.nth(0)).to_contain_text("running")
        # A second job waits for the first and is the one shown: both entries are renamed.
        convert()
        expect(entries.nth(0)).to_contain_text("queued")
        expect(entries.nth(1)).to_contain_text("running")
        expect(entries.nth(1)).to_contain_text("· done", timeout=15000)
        expect(entries.nth(0)).to_contain_text("· done", timeout=15000)

        # Showing a finished job while a newer one runs: that one's entry still changes.
        convert()
        expect(entries.nth(0)).to_contain_text("running")
        page.get_by_label("Job").select_option(index=1)
        expect(page.get_by_text("1 of 1 files")).to_be_visible()
        expect(entries.nth(0)).to_contain_text("running")
        # The finished job on screen is not redrawn meanwhile: what is ticked stays ticked.
        box = page.get_by_role("checkbox", name="Compare README.md")
        box.evaluate("node => { node.dataset.same = 'yes' }")
        expect(entries.nth(0)).to_contain_text("· done", timeout=15000)
        assert box.get_attribute("data-same") == "yes"
    finally:
        docling.delay = 0
        context.close()
