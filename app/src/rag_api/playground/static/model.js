// The playground's logic without the page: filtering, selecting, formatting, tables and CSV.

export const FINAL = new Set(["done", "failed", "cancelled", "interrupted"]);

export function formatBytes(n) {
  if (n === null || n === undefined) return "–";
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB"];
  let value = n;
  let unit = -1;
  do {
    value /= 1024;
    unit += 1;
  } while (value >= 1024 && unit < units.length - 1);
  return `${value < 10 ? value.toFixed(1) : Math.round(value)} ${units[unit]}`;
}

export function formatSeconds(s) {
  if (s === null || s === undefined || Number.isNaN(s)) return "–";
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

// How long a file took, or has been running for.
export function fileSeconds(file, now = Date.now() / 1000) {
  if (!file.started_at) return null;
  return Math.max(0, (file.finished_at || now) - file.started_at);
}

export function words(value) {
  return String(value || "").replace(/_/g, " ");
}

export function listFiles(entries, { query = "", extensions = new Set() } = {}) {
  const needle = query.trim().toLowerCase();
  const matches = (e) => !needle || e.path.toLowerCase().includes(needle);
  const files = entries.filter((e) => e.type === "file" && matches(e));
  const inExtensions = (e) => !extensions.size || extensions.has(e.extension);
  return {
    folders: entries.filter((e) => e.type === "dir" && matches(e)),
    supported: files.filter((e) => e.supported && inExtensions(e)),
    unsupported: files.filter((e) => !e.supported && inExtensions(e)),
  };
}

// [extension, number of supported files] of this listing, most frequent first.
export function extensionCounts(entries) {
  const counts = new Map();
  for (const e of entries) {
    if (e.type === "file" && e.supported) counts.set(e.extension, (counts.get(e.extension) || 0) + 1);
  }
  return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

export function paginate(items, page, size) {
  const pages = Math.max(1, Math.ceil(items.length / size));
  const current = Math.min(Math.max(1, page), pages);
  return { items: items.slice((current - 1) * size, current * size), page: current, pages, total: items.length };
}

// "all" | "some" | "none" of these files are selected.
export function selectionState(files, selection) {
  const chosen = files.filter((f) => selection.has(f.path)).length;
  if (!chosen) return "none";
  return chosen === files.length ? "all" : "some";
}

export function selectAll(selection, files, on) {
  const next = new Map(selection);
  for (const file of files) {
    if (on) next.set(file.path, file);
    else next.delete(file.path);
  }
  return next;
}

export function totalSize(selection) {
  let sum = 0;
  for (const file of selection.values()) sum += file.size;
  return sum;
}

export function breadcrumbs(path) {
  const parts = path ? path.split("/") : [];
  return parts.map((name, i) => ({ name, path: parts.slice(0, i + 1).join("/") }));
}

// Why "Convert & index" is not offered ("" when it is).
export function indexBlocker({ canIndex, branch, defaultBranch, options }) {
  if (!canIndex) return "This sign-in may not write to the index.";
  if (branch !== defaultBranch) return `Only the default branch (${defaultBranch}) can be indexed.`;
  if (options.page_from || options.page_to) return "A page range cannot be indexed: remove it to index.";
  return "";
}

export function validateOptions(options) {
  if (!options.markdown && !options.json_output) return "Choose Markdown, JSON or both.";
  const { page_from: from, page_to: to } = options;
  for (const value of [from, to]) {
    if (value !== null && (!Number.isInteger(value) || value < 1)) return "Pages are whole numbers from 1.";
  }
  if (from && to && to < from) return "The last page is before the first page.";
  return "";
}

// Tables with more columns than this become one card per row on a narrow screen.
export const WIDE_COLUMNS = 4;

// A docling table (cells with offsets and spans) as rows of cells for <table>. Docling does not
// list empty positions, and its table model can place a cell on top of another: gaps are filled so
// columns stay aligned, and cells that do not fit are returned apart rather than dropped.
export function tableRows(table) {
  const taken = Array.from({ length: table.rows }, () => Array(table.cols).fill(false));
  const rows = Array.from({ length: table.rows }, () => []);
  const overlaps = [];
  for (const cell of [...table.cells].sort((a, b) => a.row - b.row || a.col - b.col)) {
    const lastRow = Math.min(table.rows, cell.row + cell.row_span);
    const lastCol = Math.min(table.cols, cell.col + cell.col_span);
    const spots = [];
    for (let r = cell.row; r < lastRow; r += 1) {
      for (let c = cell.col; c < lastCol; c += 1) spots.push([r, c]);
    }
    if (!spots.length || spots.some(([r, c]) => taken[r][c])) {
      overlaps.push(cell);
      continue;
    }
    for (const [r, c] of spots) taken[r][c] = true;
    rows[cell.row].push({ ...cell, row_span: lastRow - cell.row, col_span: lastCol - cell.col });
  }
  for (let r = 0; r < table.rows; r += 1) {
    for (let c = 0; c < table.cols; c += 1) {
      if (!taken[r][c]) rows[r].push({ row: r, col: c, row_span: 1, col_span: 1, text: "", header: false, filled: true });
    }
    rows[r].sort((a, b) => a.col - b.col);
  }
  return { rows, overlaps };
}

// How many rows at the top are column headers. Judged on the cells that are actually placed, so
// one Docling laid over another does not count.
export function headerRows(table) {
  const { rows } = tableRows(table);
  let count = 0;
  for (const row of rows) {
    const cells = row.filter((c) => !c.filled);
    if (!cells.length || !cells.every((c) => c.column_header)) break;
    count += 1;
  }
  return count;
}

// What each column is called, from the header cells above it ("Revenue 2025").
export function columnLabels(table) {
  const top = headerRows(table);
  return Array.from({ length: table.cols }, (_, col) => {
    const above = table.cells
      .filter((c) => c.column_header && c.row < top && c.col <= col && col < c.col + c.col_span)
      .sort((a, b) => a.row - b.row)
      .map((c) => c.text);
    return [...new Set(above)].join(" ") || `Column ${col + 1}`;
  });
}

export function tableCsv(table) {
  const grid = Array.from({ length: table.rows }, () => Array(table.cols).fill(""));
  for (const cell of table.cells) {
    if (grid[cell.row] && cell.col < table.cols) grid[cell.row][cell.col] = cell.text;
  }
  const quote = (value) => {
    // A spreadsheet would run a cell starting with = + - @ as a formula; numbers are left alone.
    const text = /^[=+@\t\r]|^-(?![\d.,\s]*$)/.test(value) ? `'${value}` : value;
    return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  return grid.map((row) => row.map(quote).join(",")).join("\r\n");
}

// The rows of the side-by-side comparison of two converted files.
export function comparisonRows(a, b) {
  const row = (label, pick, format = (v) => (v === null || v === undefined || v === "" ? "–" : String(v))) => {
    const [left, right] = [format(pick(a)), format(pick(b))];
    return { label, left, right, differs: left !== right };
  };
  return [
    row("File", (x) => x.file.path),
    row("Commit", (x) => x.job.commit_sha.slice(0, 10)),
    row("OCR", (x) => x.job.options.ocr),
    row("Tables mode", (x) => x.job.options.tables),
    row("Status", (x) => words(x.file.status)),
    row("Duration", (x) => fileSeconds(x.file), formatSeconds),
    row("Characters", (x) => x.file.stats.chars),
    row("Words", (x) => x.file.stats.words),
    row("Pages", (x) => x.file.stats.pages),
    row("Sections", (x) => x.file.stats.sections),
    row("Tables", (x) => x.file.stats.tables),
    row("Pictures", (x) => x.file.stats.pictures),
    row("Confidence", (x) => x.file.confidence),
  ];
}

export function parseRoute(hash) {
  const [view = "", job = "", file = ""] = hash.replace(/^#\/?/, "").split("/");
  const known = ["repos", "files", "convert", "results", "compare"];
  return {
    view: known.includes(view) ? view : "repos",
    job: /^[0-9a-f]{16}$/.test(job) ? job : "",
    file: /^\d+$/.test(file) ? Number(file) : null,
  };
}
