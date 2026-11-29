// node --test tests/frontend/*.test.mjs   (no packages needed)
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  parseInline,
  parseMarkdown,
  renderMarkdown,
  safeImage,
  safeLink,
} from "../../src/rag_api/playground/static/markdown.js";

// Just enough of a document to see what renderMarkdown builds. There is no innerHTML: anything
// that tried to use it would fail these tests.
const doc = {
  createElement: (tag) => ({
    tag,
    attrs: {},
    children: [],
    appendChild(child) {
      this.children.push(child);
    },
    setAttribute(name, value) {
      this.attrs[name] = value;
    },
  }),
  createTextNode: (text) => ({ text }),
};

const render = (source) => renderMarkdown(parseMarkdown(source), doc);
const all = (nodes) => nodes.flatMap((n) => [n, ...all(n.children || [])]);
const tags = (nodes) => all(nodes).filter((n) => n.tag).map((n) => n.tag);
const text = (nodes) => all(nodes).filter((n) => n.text !== undefined).map((n) => n.text).join("");

test("headings, paragraphs, lists and code are read", () => {
  const blocks = parseMarkdown("# Title\n\nOne\ntwo\n\n- a\n  - b\n- c\n\n1. x\n\n```py\nif a < b:\n```\n> q\n\n---\n");
  assert.deepEqual(
    blocks.map((b) => b.type),
    ["heading", "paragraph", "list", "list", "code", "quote", "rule"],
  );
  assert.equal(blocks[1].inline[0].text, "One two");
  assert.equal(blocks[2].items.length, 2);
  assert.equal(blocks[2].items[0].children[0].items[0].inline[0].text, "b");
  assert.equal(blocks[3].ordered, true);
  assert.equal(blocks[4].text, "if a < b:");
});

test("docling's tables and escapes are read", () => {
  const [table] = parseMarkdown("| Team     |   On call |\n|----------|-----------|\n| rag\\_api | 2 \\| 3     |\n");
  assert.equal(table.type, "table");
  assert.equal(table.header[1][0].text, "On call");
  assert.equal(table.rows[0][0][0].text, "rag_api");
  assert.equal(table.rows[0][1][0].text, "2 | 3");
});

test("raw HTML in a document stays text", () => {
  const nodes = render('<script>alert(1)</script>\n\n<img src=x onerror="alert(2)">\n\n# <b>x</b>');
  assert.deepEqual(new Set(tags(nodes)), new Set(["p", "h3"]));
  assert.match(text(nodes), /<script>alert\(1\)<\/script>/);
  assert.match(text(nodes), /onerror="alert\(2\)"/);
});

test("only web and mail links are links", () => {
  const nodes = render("[a](javascript:alert(1)) [b](data:text/html,x) [c](https://example.com/a(1)) [d](vbscript:x) [e](  JavaScript:x)");
  const links = all(nodes).filter((n) => n.tag === "a");
  assert.deepEqual(links.map((a) => a.attrs.href), ["https://example.com/a(1)"]);
  assert.equal(links[0].attrs.rel, "noopener noreferrer nofollow");
  assert.equal(safeLink("mailto:a@b.c"), true);
  assert.equal(safeLink("/relative"), false);
});

test("only pictures carried in the document are shown", () => {
  const nodes = render("![a](data:image/png;base64,iVBORw0KGgo=) ![b](https://tracker.example/p.png) ![c](data:image/svg+xml;base64,PHN2Zz4=)");
  const images = all(nodes).filter((n) => n.tag === "img");
  assert.equal(images.length, 1);
  assert.match(text(nodes), /picture: b/);
  assert.equal(safeImage('data:image/png;base64,abc" onerror="x'), false);
});

test("docling's picture placeholder is shown as a note", () => {
  const [paragraph] = render("<!-- image -->");
  assert.equal(paragraph.children[0].attrs.class, "md-note");
  assert.equal(text([paragraph]), "image");
});

test("a wide table names every cell, for the narrow layout", () => {
  const header = "| a | b | c | d | **e** |\n|---|---|---|---|---|\n| 1 | 2 | 3 | 4 | 5 |";
  const [table] = render(header);
  assert.equal(table.attrs.class, "wide");
  const cells = all([table]).filter((n) => n.tag === "td");
  assert.deepEqual(cells.map((c) => c.attrs["data-label"]), ["a", "b", "c", "d", "e"]);
  assert.ok(cells.every((c) => c.children.length === 1 && c.children[0].tag === "div"));
  assert.equal(render("| a | b |\n|---|---|\n| 1 | 2 |")[0].attrs.class, undefined);
});

test("unfinished markup does not loop or disappear", () => {
  for (const source of ["**open", "*a", "`b", "[c](d", "![e](", "<!-- f", "``` g", "|"]) {
    assert.ok(parseMarkdown(source).length >= 1, source);
    parseInline(source);
  }
});
