// Results: the jobs, each file's progress, the document inspector and the side-by-side comparison.

import { api, rawOutput } from "./api.js";
import { go, guard, state } from "./app.js";
import { badge, copyText, empty, errorBox, fill, h, saveText, spinner } from "./dom.js";
import { parseMarkdown, renderMarkdown } from "./markdown.js";
import {
  FINAL,
  WIDE_COLUMNS,
  columnLabels,
  comparisonRows,
  fileSeconds,
  formatBytes,
  formatSeconds,
  headerRows,
  tableCsv,
  tableRows,
  words,
} from "./model.js";

const POLL_MS = 1500;
const PREVIEW_CHARS = 200_000;
const TABS = [
  ["overview", "Overview"],
  ["markdown", "Markdown"],
  ["json", "JSON"],
  ["tables", "Tables"],
  ["pages", "Pages & sections"],
  ["images", "Pictures"],
  ["log", "Log"],
];
const TONES = { done: "ok", indexed: "ok", unchanged: "ok", done_with_errors: "warn", skipped: "warn", cancelled: "warn", interrupted: "bad", failed: "bad" };

let generation = 0;
let timer;
let tab = "overview";
let raw = false;

export function stopResults() {
  generation += 1;
  clearTimeout(timer);
}

const status = (value) => badge(words(value), TONES[value] || "info");
const fileName = (path) => path.split("/").pop();
const outputPath = (job, index, kind) => `jobs/${job.id}/files/${index}/${kind}`;
const time = (seconds) => new Date(seconds * 1000).toLocaleString();
const jobLabel = (j) =>
  `${time(j.created_at)} · ${j.repo.split("/")[1]} · ${j.files.length} file${j.files.length > 1 ? "s" : ""} · ${j.action} · ${words(j.status)}`;
const unfinished = (job) => job.status === "queued" || job.status === "running";

function markdownView(text) {
  if (raw) return h("pre", { class: "text" }, text);
  const box = h("div", { class: "markdown" });
  box.append(...renderMarkdown(parseMarkdown(text), document));
  return box;
}

const rawToggle = (redraw) =>
  h(
    "label",
    { class: "check" },
    h("input", {
      type: "checkbox",
      checked: raw,
      onchange: (event) => {
        raw = event.target.checked;
        redraw();
      },
    }),
    "Show the Markdown source",
  );

const download = (job, index, kind) =>
  h("a", { class: "button", href: `api/${outputPath(job, index, kind)}?download=true`, download: "" }, "Download");

// A table that turns into one card per row on a narrow screen.
function stacked(headings, rows) {
  return h(
    "table",
    { class: "stack" },
    h("thead", null, h("tr", null, headings.map((text) => h("th", null, text)))),
    h(
      "tbody",
      null,
      rows.map(({ cells, attrs }) => h("tr", attrs, cells.map((cell, i) => h("td", { "data-label": headings[i] }, h("div", null, cell))))),
    ),
  );
}

// --- the inspector ----------------------------------------------------------------------------

function overview(job, file) {
  const dl = (pairs) =>
    h(
      "dl",
      { class: "facts-list" },
      pairs.filter(([, v]) => v !== null && v !== undefined && v !== "").map(([k, v]) => [h("dt", null, k), h("dd", null, v)]),
    );
  const options = job.options;
  const pages = options.page_from || options.page_to ? `${options.page_from || 1} to ${options.page_to || "the end"}` : "all";
  return [
    file.error ? errorBox(file.error) : null,
    file.warnings.map((w) => h("div", { class: "alert warn" }, w)),
    h("h4", null, "Original file"),
    dl([
      ["Repository", job.repo],
      ["Branch", job.branch],
      ["Commit", job.commit_sha],
      ["Path", file.path],
      ["Source", h("a", { href: file.url, target: "_blank", rel: "noopener noreferrer" }, "Open on GitHub")],
      ["Type", `${file.format || "not supported"} (.${file.extension})`],
      ["MIME type", file.mime],
      ["Size", formatBytes(file.size)],
      ["Blob", file.blob_sha],
    ]),
    h("h4", null, "Conversion"),
    dl([
      ["Status", status(file.status)],
      ["docling result", words(file.conversion_status)],
      ["Duration", formatSeconds(fileSeconds(file))],
      ["docling processing", formatSeconds(file.processing_seconds)],
      ["Confidence", file.confidence],
      ["Options", `OCR ${options.ocr} · tables ${options.tables} · pages ${pages} · pictures ${options.images ? "extracted" : "not extracted"}`],
      ["Converter", job.docling_version],
      ["Index", file.index.state === "not_requested" ? "Not requested (test conversion)" : [status(file.index.state), file.index.chunks !== null ? ` ${file.index.chunks} chunks ` : " ", file.index.detail]],
    ]),
    Object.keys(file.stats).length
      ? [
          h("h4", null, "Extracted"),
          dl([
            ["Characters", file.stats.chars],
            ["Words", file.stats.words],
            ["Pages", file.stats.pages],
            ["Sections", file.stats.sections],
            ["Tables", file.stats.tables],
            ["Pictures", file.stats.pictures],
          ]),
        ]
      : null,
  ];
}

function tableCard(file, table) {
  const csv = () => tableCsv(table);
  const { rows, overlaps } = tableRows(table);
  const labels = columnLabels(table);
  const top = headerRows(table);
  return h(
    "div",
    { class: "extracted-table" },
    h(
      "div",
      { class: "toolbar" },
      h("strong", null, `Table ${table.index + 1}`),
      h("span", { class: "muted" }, [table.page ? `page ${table.page} · ` : "", `${table.rows} × ${table.cols}`, table.caption ? ` · ${table.caption}` : ""].join("")),
      h("button", { type: "button", class: "small", onclick: () => copyText(csv()) }, "Copy CSV"),
      h("button", { type: "button", class: "small", onclick: () => saveText(`${fileName(file.path)}.table-${table.index + 1}.csv`, csv(), "text/csv") }, "Download CSV"),
    ),
    overlaps.length
      ? h(
          "div",
          { class: "alert warn" },
          `Docling placed ${overlaps.length} cell${overlaps.length > 1 ? "s" : ""} on top of another: ${overlaps.map((c) => `“${c.text}” (row ${c.row + 1}, column ${c.col + 1})`).join(", ")}. The CSV keeps them.`,
        )
      : null,
    h(
      "table",
      { class: table.cols > WIDE_COLUMNS ? "grid wide" : "grid" },
      h(
        "tbody",
        null,
        rows.slice(0, 500).map((row, r) =>
          h(
            "tr",
            { class: r < top ? "head" : null },
            row.map((c) => h(c.header ? "th" : "td", { rowspan: c.row_span > 1 ? c.row_span : null, colspan: c.col_span > 1 ? c.col_span : null, "data-label": labels[c.col] }, h("div", null, c.text))),
          ),
        ),
      ),
    ),
    table.rows > 500 ? h("p", { class: "muted" }, "The first 500 rows are shown; the CSV has all of them.") : null,
  );
}

function panel(job, index, cache) {
  const file = job.files[index];
  const box = h("div", { class: "panel" });
  const show = () => {
    if (tab === "overview") return fill(box, overview(job, file));
    if (tab === "log") {
      return fill(
        box,
        file.log.length
          ? h(
              "ul",
              { class: "log" },
              file.log.map((line) => h("li", { class: line.level }, h("time", { class: "muted" }, new Date(line.at * 1000).toLocaleTimeString()), h("span", null, line.message))),
            )
          : empty("Nothing logged yet"),
        h("button", { type: "button", class: "small", onclick: () => copyText(file.log.map((l) => `${new Date(l.at * 1000).toISOString()} ${l.level} ${l.message}`).join("\n")) }, "Copy log"),
      );
    }
    const needs = { markdown: "markdown", json: "json" }[tab] || "inspection";
    if (!file.outputs.includes(needs)) {
      const off = file.status === "done" ? `${tab === "json" ? "JSON" : "Markdown"} output was off for this run` : "Nothing was converted";
      return fill(box, empty(FINAL.has(file.status) ? off : "Not converted yet", file.error));
    }
    const kind = { markdown: "markdown", json: "json" }[tab] || "inspection";
    const key = `${job.id}/${index}/${kind}`;
    const mine = generation;
    const asked = tab;
    if (!cache.has(key)) {
      fill(box, spinner("Loading…"));
      return guard(
        async () => {
          cache.set(key, await api(outputPath(job, index, kind)));
          if (mine === generation && asked === tab && box.isConnected) show();
        },
        (message) => fill(box, errorBox(message, show)),
      );
    }
    const data = cache.get(key);
    if (tab === "markdown") {
      const long = data.length > PREVIEW_CHARS;
      return fill(
        box,
        h(
          "div",
          { class: "toolbar" },
          rawToggle(show),
          h("button", { type: "button", class: "small", onclick: () => copyText(data) }, "Copy"),
          download(job, index, "markdown"),
        ),
        long ? h("p", { class: "muted" }, "The beginning is shown; Download has everything.") : null,
        data ? markdownView(data.slice(0, PREVIEW_CHARS)) : empty("No text was extracted", "Is this a scan? Turn OCR on."),
      );
    }
    if (tab === "json") {
      const text = JSON.stringify(data, null, 2);
      return fill(
        box,
        h(
          "div",
          { class: "toolbar" },
          h("button", { type: "button", class: "small", onclick: () => guard(async () => copyText(await rawOutput(job.id, index, "json"))) }, "Copy"),
          download(job, index, "json"),
        ),
        text.length > PREVIEW_CHARS ? h("p", { class: "muted" }, "The beginning is shown; Download has everything.") : null,
        h("pre", { class: "text" }, text.slice(0, PREVIEW_CHARS)),
      );
    }
    if (tab !== "images" && !data.has_json) return fill(box, empty("This needs JSON output", "Run the conversion again with JSON ticked."));
    if (tab === "tables") {
      return fill(box, data.tables.length ? data.tables.map((t) => tableCard(file, t)) : empty("No table found", job.options.tables === "off" ? "Table extraction was off." : ""));
    }
    if (tab === "pages") {
      return fill(
        box,
        h("h4", null, "Pages"),
        data.pages.length
          ? stacked(
              ["Page", "Headings", "Tables", "Pictures", "Characters"],
              data.pages.map((p) => ({ cells: [p.name ? `${p.page} · ${p.name}` : p.page, p.headings, p.tables, p.pictures, p.chars] })),
            )
          : empty("This format has no pages"),
        h("h4", null, "Sections"),
        data.sections.length
          ? h(
              "ul",
              { class: "outline" },
              data.sections.map((s) => h("li", { class: `level-${Math.min(4, s.level)}` }, h("span", null, s.title), s.page ? h("span", { class: "muted" }, ` page ${s.page}`) : null)),
            )
          : empty("No headings found"),
      );
    }
    return fill(
      box,
      data.pictures.length
        ? h(
            "div",
            { class: "pictures" },
            data.pictures.map((p) => {
              const src = p.file ? `api/${outputPath(job, index, "images")}/${p.file}` : "";
              return h(
                "figure",
                null,
                src ? h("img", { src, alt: p.caption || `Picture ${p.index + 1}`, loading: "lazy" }) : h("p", { class: "muted" }, "Not extracted"),
                h("figcaption", null, [`Picture ${p.index + 1}`, p.page ? `page ${p.page}` : "", p.caption].filter(Boolean).join(" · "), src ? [" ", h("a", { href: src, download: `${fileName(file.path)}-${p.file}` }, "Download")] : null),
              );
            }),
          )
        : empty("No picture found", job.options.images ? "" : "Tick “Extract pictures” to get them."),
    );
  };
  show();
  return box;
}

function inspector(job, index, cache) {
  const file = job.files[index];
  const box = h("section", { class: "card inspector" });
  const draw = () =>
    fill(
      box,
      h("h3", null, fileName(file.path)),
      h(
        "div",
        { class: "tabs", role: "tablist" },
        TABS.map(([id, label]) =>
          h(
            "button",
            {
              type: "button",
              role: "tab",
              "aria-selected": tab === id ? "true" : "false",
              onclick: () => {
                tab = id;
                draw();
              },
            },
            label,
          ),
        ),
      ),
      panel(job, index, cache),
    );
  draw();
  return box;
}

// --- jobs and files ---------------------------------------------------------------------------

function toggleCompare(job, index, on) {
  const same = (c) => c.job === job.id && c.index === index;
  state.compare = state.compare.filter((c) => !same(c));
  if (on) state.compare = [...state.compare, { job: job.id, index, label: fileName(job.files[index].path) }].slice(-2);
}

export function showResults(view, jobId, fileIndex) {
  const mine = ++generation;
  const picker = h("div");
  const jobBox = h("div");
  const inspectorBox = h("div");
  const cache = new Map();
  let shown = fileIndex;
  let shownKey = "";
  let compareButton;
  const entries = new Map(); // job id -> its <option> in the list
  const open = new Set(); // listed jobs that have not finished

  // The list is built once: every later answer about a job renames its entry.
  const relabel = (job) => {
    const entry = entries.get(job.id);
    if (!entry) return;
    entry.textContent = jobLabel(job);
    if (unfinished(job)) open.add(job.id);
    else open.delete(job.id);
  };

  const compareLabel = () => {
    compareButton.textContent = `Compare (${state.compare.length}/2)`;
    compareButton.disabled = state.compare.length !== 2;
  };

  const drawInspector = (job) => {
    const index = shown ?? (job.files.length === 1 ? 0 : null);
    if (index === null || !job.files[index]) {
      shownKey = "";
      return fill(inspectorBox, h("p", { class: "muted" }, "Choose a file above to inspect what was extracted."));
    }
    const file = job.files[index];
    // Redrawn only when something about this file changed, so reading is not interrupted.
    const key = [job.id, index, file.status, file.detail, file.index.state, file.log.length].join("|");
    if (key !== shownKey) {
      shownKey = key;
      fill(inspectorBox, inspector(job, index, cache));
    }
  };

  const drawJob = (job) => {
    relabel(job);
    const running = unfinished(job);
    compareButton = h("button", { type: "button", onclick: () => go("#/compare") });
    compareLabel();
    fill(
      jobBox,
      h(
        "div",
        { class: "job-head" },
        h("strong", null, `${job.repo} · ${job.branch} at ${job.commit_sha.slice(0, 10)}`),
        badge(job.action === "index" ? "Convert & index" : "Test conversion"),
        status(job.status),
        h("span", { class: "muted" }, `${job.progress.finished} of ${job.progress.total} files · started ${time(job.created_at)}${job.finished_at ? ` · ${formatSeconds(job.finished_at - job.created_at)}` : ""}`),
      ),
      h("progress", { value: job.progress.finished, max: job.progress.total, "aria-label": "Files finished" }),
      h(
        "div",
        { class: "toolbar" },
        compareButton,
        // The two may come from different jobs, so they are named here.
        state.compare.length ? h("span", { class: "muted" }, `Chosen: ${state.compare.map((c) => c.label).join(" and ")}`) : null,
        running
          ? h("button", { type: "button", onclick: () => guard(async () => drawJob(await api(`jobs/${job.id}/cancel`, { method: "POST" }))) }, "Cancel")
          : null,
        h(
          "button",
          {
            type: "button",
            onclick: () => {
              if (!window.confirm("Delete this job's results? What was indexed stays indexed.")) return;
              guard(async () => {
                await api(`jobs/${job.id}`, { method: "DELETE" });
                state.compare = state.compare.filter((c) => c.job !== job.id);
                go("#/results");
              });
            },
          },
          "Delete results",
        ),
      ),
      stacked(
        ["File", "Status", "Duration", "Pages", "Characters", "Tables", "Pictures", "Index", "Compare"],
        job.files.map((file, index) => ({
          attrs: { class: shown === index ? "chosen" : null },
          cells: [
            h(
              "button",
              {
                type: "button",
                class: "link file-link",
                onclick: () => {
                  shown = index;
                  history.replaceState(null, "", `#/results/${job.id}/${index}`);
                  drawJob(job);
                  drawInspector(job);
                  inspectorBox.scrollIntoView({ block: "nearest" });
                },
              },
              file.path,
            ),
            [status(file.status), file.detail ? h("div", { class: "muted" }, file.detail) : null, file.error ? h("div", { class: "error-text" }, file.error) : null, file.warnings.length ? badge(`${file.warnings.length} warning${file.warnings.length > 1 ? "s" : ""}`, "warn") : null],
            formatSeconds(fileSeconds(file)),
            file.stats.pages ?? "–",
            file.stats.chars ?? "–",
            file.stats.tables ?? "–",
            file.stats.pictures ?? "–",
            file.index.state === "not_requested" ? "–" : status(file.index.state),
            h("input", {
              type: "checkbox",
              "aria-label": `Compare ${file.path}`,
              disabled: !file.outputs.length,
              checked: state.compare.some((c) => c.job === job.id && c.index === index),
              onchange: (event) => {
                toggleCompare(job, index, event.target.checked);
                drawJob(job);
              },
            }),
          ],
        })),
      ),
    );
    return job;
  };

  // The jobs not on screen: they share one queue, so they move while another is shown.
  const refreshOthers = async (id) => {
    const { jobs } = await api("jobs");
    if (mine !== generation) return;
    jobs.filter((j) => j.id !== id).forEach(relabel);
    for (const other of open) {
      if (other !== id && !jobs.some((j) => j.id === other)) open.delete(other); // deleted meanwhile
    }
  };

  // Asks again while anything listed is unfinished. The job on screen is redrawn while it runs;
  // once it has finished only the list changes, so what is being read stays put.
  const follow = async (id) => {
    clearTimeout(timer);
    // A failed look at the list is not worth replacing the job on screen with an error.
    if ([...open].some((other) => other !== id)) await guard(() => refreshOthers(id), () => {});
    if (mine !== generation) return;
    clearTimeout(timer);
    if (open.has(id)) timer = setTimeout(() => loadJob(id), POLL_MS);
    else if (open.size) timer = setTimeout(() => follow(id), POLL_MS);
  };

  const loadJob = (id) =>
    guard(
      async () => {
        const job = await api(`jobs/${id}`);
        if (mine !== generation) return;
        drawJob(job);
        drawInspector(job);
        await follow(id);
      },
      (message) => {
        fill(jobBox, errorBox(message, () => loadJob(id)));
        fill(inspectorBox);
      },
    );

  fill(view, h("section", { class: "card" }, h("h2", null, "Results"), picker, jobBox), inspectorBox);
  fill(picker, spinner("Loading results…"));
  guard(
    async () => {
      const { jobs } = await api("jobs");
      if (mine !== generation) return;
      if (!jobs.length) {
        fill(picker, empty("No results yet", "Pick a repository, select files and run a conversion."));
        return;
      }
      const selected = jobs.some((j) => j.id === jobId) ? jobId : jobs[0].id;
      if (jobId && selected !== jobId) shown = null;
      fill(
        picker,
        h(
          "label",
          { class: "field" },
          h("span", null, "Job"),
          h(
            "select",
            { onchange: (event) => go(`#/results/${event.target.value}`) },
            jobs.map((j) => {
              const entry = h("option", { value: j.id, selected: j.id === selected });
              entries.set(j.id, entry);
              relabel(j);
              return entry;
            }),
          ),
        ),
      );
      await loadJob(selected);
    },
    (message) => fill(picker, errorBox(message, () => showResults(view, jobId, fileIndex))),
  );
}

// --- side by side -----------------------------------------------------------------------------

export function showCompare(view) {
  const mine = ++generation;
  if (state.compare.length !== 2) {
    fill(view, h("section", { class: "card" }, empty("Choose two results to compare", "Tick “Compare” beside two files, from one job or two."), h("a", { href: "#/results" }, "Back to results")));
    return;
  }
  const body = h("div", null, spinner("Loading both results…"));
  fill(view, h("section", { class: "card" }, h("h2", null, "Compare"), h("a", { href: "#/results" }, "Back to results"), body));
  guard(
    async () => {
      const sides = await Promise.all(
        state.compare.map(async ({ job: id, index }) => {
          const job = await api(`jobs/${id}`);
          const file = job.files[index];
          const text = file.outputs.includes("markdown") ? await api(outputPath(job, index, "markdown")) : null;
          return { job, file, text };
        }),
      );
      if (mine !== generation) return;
      const draw = () =>
        fill(
          body,
          stacked(
            ["", "A", "B"],
            comparisonRows(sides[0], sides[1]).map((r) => ({ attrs: { class: r.differs ? "differs" : null }, cells: [r.label, r.left, r.right] })),
          ),
          rawToggle(draw),
          h(
            "div",
            { class: "columns" },
            sides.map((side, i) =>
              h(
                "article",
                null,
                h("h3", null, `${i ? "B" : "A"}: ${fileName(side.file.path)}`),
                side.text === null ? empty("No Markdown output") : markdownView(side.text.slice(0, PREVIEW_CHARS)),
              ),
            ),
          ),
        );
      draw();
    },
    (message) => {
      state.compare = [];
      fill(body, errorBox(message));
    },
  );
}
