import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  breadcrumbs,
  columnLabels,
  comparisonRows,
  extensionCounts,
  formatBytes,
  formatSeconds,
  indexBlocker,
  headerRows,
  listFiles,
  paginate,
  parseRoute,
  selectAll,
  selectionState,
  tableCsv,
  tableRows,
  totalSize,
  validateOptions,
} from "../../src/rag_api/playground/static/model.js";

const file = (path, extra = {}) => ({
  type: "file",
  path,
  extension: path.split(".").pop(),
  supported: true,
  size: 10,
  ...extra,
});
const entries = [
  { type: "dir", path: "docs", name: "docs" },
  file("docs/a.pdf"),
  file("docs/b.pdf"),
  file("c.md"),
  file("d.py", { supported: false }),
];

test("files are filtered by name and type, unsupported ones apart", () => {
  const all = listFiles(entries);
  assert.equal(all.folders.length, 1);
  assert.equal(all.supported.length, 3);
  assert.deepEqual(all.unsupported.map((f) => f.path), ["d.py"]);
  assert.deepEqual(listFiles(entries, { query: "DOCS/" }).supported.map((f) => f.path), ["docs/a.pdf", "docs/b.pdf"]);
  assert.deepEqual(listFiles(entries, { extensions: new Set(["md"]) }).supported.map((f) => f.path), ["c.md"]);
  assert.deepEqual(extensionCounts(entries), [["pdf", 2], ["md", 1]]);
});

test("select all takes the filtered files only and keeps what was selected elsewhere", () => {
  const pdfs = listFiles(entries, { extensions: new Set(["pdf"]) }).supported;
  let selection = new Map([["c.md", entries[3]]]);
  assert.equal(selectionState(pdfs, selection), "none");
  selection = selectAll(selection, pdfs, true);
  assert.equal(selection.size, 3);
  assert.equal(selectionState(pdfs, selection), "all");
  assert.equal(totalSize(selection), 30);
  selection.delete("docs/a.pdf");
  assert.equal(selectionState(pdfs, selection), "some");
  selection = selectAll(selection, pdfs, false);
  assert.deepEqual([...selection.keys()], ["c.md"]);
});

test("long lists are paged", () => {
  const items = Array.from({ length: 205 }, (_, i) => i);
  assert.deepEqual(paginate(items, 3, 100), { items: [200, 201, 202, 203, 204], page: 3, pages: 3, total: 205 });
  assert.equal(paginate(items, 99, 100).page, 3);
  assert.equal(paginate([], 1, 100).pages, 1);
});

test("indexing is offered only for a whole file on the default branch", () => {
  const ok = { canIndex: true, branch: "main", defaultBranch: "main", options: {} };
  assert.equal(indexBlocker(ok), "");
  assert.match(indexBlocker({ ...ok, canIndex: false }), /may not write/);
  assert.match(indexBlocker({ ...ok, branch: "dev" }), /default branch \(main\)/);
  assert.match(indexBlocker({ ...ok, options: { page_to: 3 } }), /page range/);
});

test("options are checked before they are sent", () => {
  const ok = { markdown: true, json_output: false, page_from: null, page_to: null };
  assert.equal(validateOptions(ok), "");
  assert.match(validateOptions({ ...ok, markdown: false }), /Markdown, JSON/);
  assert.match(validateOptions({ ...ok, page_from: 0 }), /from 1/);
  assert.match(validateOptions({ ...ok, page_from: 1.5 }), /whole numbers/);
  assert.match(validateOptions({ ...ok, page_from: 4, page_to: 2 }), /before the first/);
});

// The table docling really returned for tests/fixtures/documents/complex-tables.pdf: merged
// cells, an empty corner it does not list, and "Region" placed on top of "Product".
function recordedTable() {
  const url = new URL("../fixtures/docling/complex-tables.result.json", import.meta.url);
  const data = JSON.parse(readFileSync(url, "utf8")).document.json_content.tables[0].data;
  return {
    rows: data.num_rows,
    cols: data.num_cols,
    cells: data.table_cells.map((c) => ({
      row: c.start_row_offset_idx,
      col: c.start_col_offset_idx,
      row_span: c.row_span,
      col_span: c.col_span,
      text: c.text,
      header: c.column_header || c.row_header,
      column_header: c.column_header,
    })),
  };
}

test("a docling table keeps its columns aligned and reports overlapping cells", () => {
  const table = recordedTable();
  const { rows, overlaps } = tableRows(table);
  assert.deepEqual(overlaps.map((c) => c.text), ["Region"]);
  // Every position of the 6 x 4 grid is covered exactly once.
  const covered = rows.flat().reduce((n, c) => n + c.row_span * c.col_span, 0);
  assert.equal(covered, 24);
  assert.deepEqual(rows[0].map((c) => c.text), ["", "Product", "Revenue"]);
  assert.deepEqual(rows[2].map((c) => c.text), ["Europe", "Narwhal", "120", "150"]);
  assert.deepEqual(rows[3].map((c) => c.text), ["Otter", "90", "95"]);
  assert.equal(headerRows(table), 2);
  assert.deepEqual(columnLabels(table), ["Column 1", "Product", "Revenue 2025", "Revenue 2026"]);
  assert.match(tableCsv(table), /Region/);
});

test("CSV quotes what it must and does not let a cell become a formula", () => {
  const cell = (row, col, text) => ({ row, col, row_span: 1, col_span: 1, text, header: false });
  const table = { rows: 2, cols: 3, cells: [cell(0, 0, 'say "hi", twice'), cell(0, 1, "=1+1"), cell(0, 2, "-12.5"), cell(1, 0, "@cmd"), cell(1, 1, "-x")] };
  assert.equal(tableCsv(table), `"say ""hi"", twice",'=1+1,-12.5\r\n'@cmd,'-x,`);
});

test("two results are compared row by row", () => {
  const side = (chars, ocr) => ({
    job: { commit_sha: "a".repeat(40), options: { ocr, tables: "accurate" } },
    file: { path: "a.pdf", status: "done", started_at: 1, finished_at: 3, confidence: "good", stats: { chars } },
  });
  const rows = comparisonRows(side(10, "auto"), side(900, "off"));
  const by = Object.fromEntries(rows.map((r) => [r.label, r]));
  assert.equal(by.Characters.differs, true);
  assert.equal(by.OCR.right, "off");
  assert.equal(by.Duration.differs, false);
  assert.equal(by.Duration.left, "2.0 s");
  assert.equal(by.Words.left, "–");
});

test("sizes, durations, folders and addresses", () => {
  assert.deepEqual([formatBytes(12), formatBytes(2048), formatBytes(5 * 1024 ** 2)], ["12 B", "2.0 KB", "5.0 MB"]);
  assert.deepEqual([formatSeconds(3.21), formatSeconds(42), formatSeconds(125), formatSeconds(null)], ["3.2 s", "42 s", "2 min 5 s", "–"]);
  assert.deepEqual(breadcrumbs("a/b"), [{ name: "a", path: "a" }, { name: "b", path: "a/b" }]);
  assert.deepEqual(parseRoute("#/results/0123456789abcdef/2"), { view: "results", job: "0123456789abcdef", file: 2 });
  assert.deepEqual(parseRoute("#/nonsense/../x"), { view: "repos", job: "", file: null });
});
