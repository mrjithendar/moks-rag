// The playground's pages: sign in, then Repository → Files → Convert → Results.
// Nothing is kept in the browser's storage: jithendar.com is one origin shared with other tools.

import { SignedOut, api } from "./api.js";
import { badge, empty, errorBox, fill, h, pager, spinner, toast } from "./dom.js";
import {
  breadcrumbs,
  extensionCounts,
  formatBytes,
  indexBlocker,
  listFiles,
  paginate,
  parseRoute,
  selectAll,
  selectionState,
  totalSize,
  validateOptions,
} from "./model.js";
import { showCompare, showResults, stopResults } from "./results.js";

const FILES_PER_PAGE = 100;
const view = document.getElementById("view");

const fresh = () => ({
  session: null,
  config: null,
  repoQuery: "",
  repoPage: 1,
  repo: null, // {name, default_branch, ...}
  branch: "",
  listing: null,
  folder: "",
  recursive: false,
  query: "",
  extensions: new Set(),
  filePage: 1,
  selection: new Map(),
  options: { ocr: "auto", tables: "accurate", markdown: true, json_output: true, images: false, page_from: null, page_to: null },
  compare: [], // [{job, index, label}], at most two
});

export let state = fresh();
let epoch = 0; // answers for a page the user has left are dropped

export const go = (hash) => {
  if (location.hash === hash) route();
  else location.hash = hash;
};

// Runs a step of a page; a lost sign-in goes back to the sign-in page.
export async function guard(work, show) {
  try {
    await work();
  } catch (error) {
    if (error instanceof SignedOut) signedOut(error.message);
    else if (show) show(error.message);
    else toast(error.message);
  }
}

const repoPath = () => state.repo.name.split("/").map(encodeURIComponent).join("/");

// --- shell ------------------------------------------------------------------------------------

function header() {
  const who = document.getElementById("who");
  if (!state.session) return fill(who);
  return fill(
    who,
    h("span", { class: "muted" }, state.session.service),
    h(
      "button",
      {
        type: "button",
        class: "small",
        onclick: () => guard(async () => {
          await api("session", { method: "DELETE" });
          signedOut("");
        }),
      },
      "Sign out",
    ),
  );
}

function steps(current) {
  const nav = document.getElementById("steps");
  if (!state.session) return fill(nav);
  const items = [
    ["repos", "Repository", true],
    ["files", "Files", Boolean(state.repo && state.branch)],
    ["convert", `Convert${state.selection.size ? ` (${state.selection.size})` : ""}`, state.selection.size > 0],
    ["results", "Results", true],
  ];
  return fill(
    nav,
    items.map(([id, label, ready], i) => {
      const here = current === id || (current === "compare" && id === "results");
      return h(
        "a",
        { href: ready ? `#/${id}` : null, class: ready ? "" : "off", "aria-current": here ? "step" : null, "aria-disabled": ready ? null : "true" },
        h("span", { class: "num" }, i + 1),
        label,
      );
    }),
  );
}

function banners() {
  const notes = [];
  const config = state.config;
  if (config && !config.docling.ok) notes.push(errorBox(`docling-serve is not answering: ${config.docling.error}`));
  if (config && !config.github_authenticated) {
    notes.push(
      h("div", { class: "alert warn" }, "No GitHub token: only public repositories are shown, and GitHub allows 60 requests an hour."),
    );
  }
  return notes;
}

function signedOut(message) {
  stopResults();
  state = fresh();
  epoch += 1;
  header();
  steps("");
  const input = h("input", { type: "password", id: "token", autocomplete: "off", required: true });
  const problem = h("div", null, message ? errorBox(message) : null);
  const form = h(
    "form",
    {
      class: "card narrow",
      onsubmit: async (event) => {
        event.preventDefault();
        fill(problem);
        try {
          await api("session", { method: "POST", body: { token: input.value } });
          input.value = "";
          await start();
        } catch (error) {
          fill(problem, errorBox(error.message));
        }
      },
    },
    h("h2", null, "Sign in"),
    h("p", { class: "muted" }, "Paste a rag-api token that may use the playground. It is sent once and not kept in the browser."),
    h("label", { for: "token" }, "Token"),
    input,
    problem,
    h("button", { type: "submit", class: "primary" }, "Sign in"),
  );
  fill(view, form);
}

// --- 1. repository ----------------------------------------------------------------------------

function showRepos() {
  const mine = epoch;
  const list = h("div");
  const branchCard = h("section", { class: "card", hidden: true });
  let timer;

  const load = (refresh = false) =>
    guard(
      async () => {
        fill(list, spinner("Loading repositories…"));
        const data = await api("repos", {
          params: { q: state.repoQuery, page: state.repoPage, ...(refresh ? { refresh: "true" } : {}) },
        });
        if (mine !== epoch) return;
        if (!data.total) {
          fill(list, empty(state.repoQuery ? "No repository matches" : "No repositories", "The playground shows the repository indexer's repositories (ConfigMap repo-index)."));
          return;
        }
        fill(
          list,
          h(
            "ul",
            { class: "rows" },
            data.items.map((repo) =>
              h(
                "li",
                { class: state.repo?.name === repo.name ? "chosen" : "" },
                h(
                  "button",
                  { type: "button", class: "row-button", onclick: () => chooseRepo(repo) },
                  h("span", { class: "title" }, repo.name),
                  repo.private ? badge("private") : null,
                  badge(repo.default_branch),
                  h("span", { class: "muted wide" }, repo.description),
                ),
              ),
            ),
          ),
          pager(data, (page) => {
            state.repoPage = page;
            load();
          }),
        );
      },
      (message) => fill(list, errorBox(message, () => load(refresh))),
    );

  const chooseRepo = (repo) => {
    if (state.repo?.name !== repo.name) {
      state.selection = new Map();
      state.listing = null;
    }
    state.repo = repo;
    state.branch = state.branch && state.listing ? state.branch : repo.default_branch;
    for (const li of list.querySelectorAll("li")) li.classList.toggle("chosen", li.querySelector(".title").textContent === repo.name);
    showBranches();
    steps("repos");
  };

  const openBranch = (branch) => {
    if (branch !== state.branch) state.selection = new Map();
    state.branch = branch;
    state.listing = null;
    state.folder = "";
    state.filePage = 1;
    go("#/files");
  };

  const showBranches = () => {
    const results = h("div");
    let query = "";
    let page = 1;
    let branchTimer;
    const loadBranches = () =>
      guard(
        async () => {
          const repo = state.repo.name;
          fill(results, spinner("Loading branches…"));
          const data = await api(`repos/${repoPath()}/branches`, { params: { q: query, page } });
          if (mine !== epoch || state.repo.name !== repo) return;
          fill(
            results,
            data.total
              ? h(
                  "div",
                  { class: "chips" },
                  data.items.map((name) =>
                    h("button", { type: "button", class: "chip", onclick: () => openBranch(name) }, name, name === data.default_branch ? badge("default") : null),
                  ),
                )
              : empty("No branch matches"),
            pager(data, (next) => {
              page = next;
              loadBranches();
            }),
          );
        },
        (message) => fill(results, errorBox(message, loadBranches)),
      );
    branchCard.hidden = false;
    fill(
      branchCard,
      h("h2", null, `Branch of ${state.repo.name}`),
      h("button", { type: "button", class: "primary", onclick: () => openBranch(state.repo.default_branch) }, `Browse ${state.repo.default_branch}`),
      h("label", { for: "branch-search" }, "Or find another branch"),
      h("input", {
        id: "branch-search",
        type: "search",
        oninput: (event) => {
          query = event.target.value;
          page = 1;
          clearTimeout(branchTimer);
          branchTimer = setTimeout(loadBranches, 250);
        },
      }),
      results,
    );
    loadBranches();
    branchCard.scrollIntoView({ block: "nearest" });
  };

  fill(
    view,
    banners(),
    h(
      "section",
      { class: "card" },
      h("h2", null, "Repository"),
      h(
        "div",
        { class: "toolbar" },
        h("input", {
          type: "search",
          "aria-label": "Search repositories",
          placeholder: "Search repositories",
          value: state.repoQuery,
          oninput: (event) => {
            state.repoQuery = event.target.value;
            state.repoPage = 1;
            clearTimeout(timer);
            timer = setTimeout(load, 250);
          },
        }),
        h("button", { type: "button", onclick: () => load(true) }, "Refresh list"),
      ),
      list,
    ),
    branchCard,
  );
  load().then(() => {
    if (state.repo && mine === epoch) showBranches();
  });
}

// --- 2. files ---------------------------------------------------------------------------------

const INDEX_BADGES = {
  indexed: ["indexed", "ok"],
  changed: ["changed since indexed", "warn"],
  unknown: ["index unknown", ""],
};

function showFiles() {
  if (!state.repo || !state.branch) return go("#/repos");
  const mine = epoch;
  const top = h("div");
  const controls = h("div");
  const results = h("div");

  const load = (reload = false) =>
    guard(
      async () => {
        fill(results, spinner("Loading files…"));
        const commit = reload ? "" : state.listing?.commit_sha || "";
        const data = await api(`repos/${repoPath()}/files`, {
          params: { branch: state.branch, path: state.folder, recursive: state.recursive, commit },
        });
        if (mine !== epoch) return;
        if (state.listing && state.listing.commit_sha !== data.commit_sha && state.selection.size) {
          state.selection = new Map();
          toast("The branch has new commits: select the files again");
        }
        state.listing = data;
        state.recursive = data.recursive;
        draw();
        steps("files");
      },
      (message) => fill(results, errorBox(message, () => load(reload))),
    );

  const open = (folder) => {
    state.folder = folder;
    state.filePage = 1;
    load();
  };

  const draw = () => {
    const data = state.listing;
    fill(
      top,
      h(
        "nav",
        { class: "crumbs", "aria-label": "Folder" },
        h("button", { type: "button", class: "link", onclick: () => open("") }, data.repo),
        breadcrumbs(data.path).map((c) => ["/", h("button", { type: "button", class: "link", onclick: () => open(c.path) }, c.name)]),
      ),
      h(
        "p",
        { class: "muted" },
        `Branch ${data.branch} at ${data.commit_sha.slice(0, 10)} `,
        h("button", { type: "button", class: "link", onclick: () => load(true) }, "Reload branch"),
      ),
      data.truncated ? h("div", { class: "alert warn" }, "This repository is too large to list at once: browse it folder by folder.") : null,
    );
    const counts = extensionCounts(data.entries);
    for (const ext of [...state.extensions]) if (!counts.some(([e]) => e === ext)) state.extensions.delete(ext);
    fill(
      controls,
      h(
        "div",
        { class: "toolbar" },
        h("input", {
          type: "search",
          "aria-label": "Filter by name or path",
          placeholder: "Filter by name or path",
          value: state.query,
          oninput: (event) => {
            state.query = event.target.value;
            state.filePage = 1;
            drawResults();
          },
        }),
        h(
          "label",
          { class: "check" },
          h("input", {
            type: "checkbox",
            checked: state.recursive,
            disabled: data.truncated,
            onchange: (event) => {
              state.recursive = event.target.checked;
              state.filePage = 1;
              load();
            },
          }),
          "Include subfolders",
        ),
      ),
      counts.length
        ? h(
            "div",
            { class: "chips", role: "group", "aria-label": "File types" },
            counts.map(([ext, count]) =>
              h(
                "button",
                {
                  type: "button",
                  class: "chip",
                  "aria-pressed": state.extensions.has(ext) ? "true" : "false",
                  onclick: (event) => {
                    if (state.extensions.has(ext)) state.extensions.delete(ext);
                    else state.extensions.add(ext);
                    event.currentTarget.setAttribute("aria-pressed", state.extensions.has(ext) ? "true" : "false");
                    state.filePage = 1;
                    drawResults();
                  },
                },
                `.${ext} ${count}`,
              ),
            ),
          )
        : null,
    );
    drawResults();
  };

  const toggle = (files, on) => {
    state.selection = selectAll(state.selection, files, on);
    steps("files");
    drawResults();
  };

  const fileRow = (file, showPath) =>
    h(
      "li",
      null,
      h(
        "label",
        { class: "file" },
        h("input", {
          type: "checkbox",
          checked: state.selection.has(file.path),
          onchange: (event) => toggle([file], event.target.checked),
        }),
        h(
          "span",
          { class: "file-name" },
          h("span", { class: "title" }, file.name),
          showPath ? h("span", { class: "muted path" }, file.path) : null,
        ),
        h(
          "span",
          { class: "facts" },
          badge(`.${file.extension}`),
          h("span", { class: "muted" }, formatBytes(file.size)),
          INDEX_BADGES[file.index] ? badge(INDEX_BADGES[file.index][0], INDEX_BADGES[file.index][1]) : null,
        ),
      ),
    );

  const drawResults = () => {
    const data = state.listing;
    const found = listFiles(data.entries, { query: state.query, extensions: state.extensions });
    const showPath = state.recursive || Boolean(state.query);
    const all = selectionState(found.supported, state.selection);
    const shown = paginate(found.supported, state.filePage, FILES_PER_PAGE);
    fill(
      results,
      h(
        "div",
        { class: "selection-bar" },
        h(
          "label",
          { class: "check" },
          h("input", {
            type: "checkbox",
            id: "select-all",
            checked: all === "all",
            indeterminate: all === "some",
            disabled: !found.supported.length,
            onchange: (event) => toggle(found.supported, event.target.checked),
          }),
          `Select all ${found.supported.length} matching`,
        ),
        h("span", { class: "muted" }, `${state.selection.size} selected · ${formatBytes(totalSize(state.selection))}`),
        state.selection.size
          ? h("button", { type: "button", class: "link", onclick: () => toggle([...state.selection.values()], false) }, "Clear")
          : null,
        h("button", { type: "button", class: "primary", disabled: !state.selection.size, onclick: () => go("#/convert") }, "Continue"),
      ),
      found.folders.length && !state.recursive
        ? h(
            "ul",
            { class: "rows folders" },
            found.folders.map((folder) =>
              h(
                "li",
                null,
                h("button", { type: "button", class: "row-button", onclick: () => open(folder.path) }, h("span", { class: "title" }, `${folder.name}/`)),
              ),
            ),
          )
        : null,
      found.supported.length
        ? h("ul", { class: "rows files" }, shown.items.map((f) => fileRow(f, showPath)))
        : empty(
            "No supported file here",
            state.query || state.extensions.size ? "Change the filters." : "Open a folder, or tick “Include subfolders”.",
          ),
      pager(shown, (page) => {
        state.filePage = page;
        drawResults();
      }),
      found.unsupported.length
        ? h(
            "details",
            { class: "unsupported" },
            h("summary", null, `Unsupported files (${found.unsupported.length})`),
            h(
              "ul",
              { class: "rows" },
              found.unsupported.slice(0, 500).map((f) =>
                h(
                  "li",
                  { class: "plain" },
                  h("span", { class: "path" }, showPath ? f.path : f.name),
                  h("span", { class: "muted" }, `${formatBytes(f.size)} · ${f.reason}`),
                ),
              ),
            ),
            found.unsupported.length > 500 ? h("p", { class: "muted" }, "Only the first 500 are listed.") : null,
          )
        : null,
    );
  };

  fill(view, banners(), h("section", { class: "card" }, h("h2", null, "Files"), top, controls, results));
  load();
}

// --- 3. convert -------------------------------------------------------------------------------

function showConvert() {
  if (!state.selection.size || !state.listing) return go("#/files");
  const mine = epoch;
  const files = [...state.selection.values()];
  const options = state.options;
  const problem = h("div", { "aria-live": "polite" });
  const blockerNote = h("p", { class: "muted", id: "index-note" });
  let busy = false;

  const select = (name, label, choices) =>
    h(
      "label",
      { class: "field" },
      h("span", null, label),
      h(
        "select",
        {
          name,
          onchange: (event) => {
            options[name] = event.target.value;
            check();
          },
        },
        choices.map(([value, text]) => h("option", { value, selected: options[name] === value }, text)),
      ),
    );
  const box = (name, label) =>
    h(
      "label",
      { class: "check" },
      h("input", {
        type: "checkbox",
        name,
        checked: options[name],
        onchange: (event) => {
          options[name] = event.target.checked;
          check();
        },
      }),
      label,
    );
  const page = (name, label) =>
    h(
      "label",
      { class: "field" },
      h("span", null, label),
      h("input", {
        type: "number",
        name,
        min: "1",
        step: "1",
        value: options[name] ?? "",
        oninput: (event) => {
          options[name] = event.target.value === "" ? null : Number(event.target.value);
          check();
        },
      }),
    );

  const testButton = h("button", { type: "button", onclick: () => submit("test") }, "Test conversion");
  const indexButton = h("button", { type: "button", class: "primary", onclick: () => submit("index") }, "Convert & index");

  const check = () => {
    const invalid = validateOptions(options);
    const blocker = indexBlocker({
      canIndex: state.session.can_index,
      branch: state.listing.branch,
      defaultBranch: state.listing.default_branch,
      options,
    });
    fill(problem, invalid ? errorBox(invalid) : null);
    testButton.disabled = busy || Boolean(invalid);
    indexButton.disabled = busy || Boolean(invalid || blocker);
    blockerNote.textContent =
      blocker || `Convert & index writes to the ${state.config.collection} collection, which chat answers from. Test conversion indexes nothing.`;
  };

  const submit = (action) => {
    const count = state.selection.size;
    if (action === "index" && !window.confirm(`Convert and index ${count} file${count === 1 ? "" : "s"} into ${state.config.collection}?`)) return;
    busy = true;
    check();
    guard(
      async () => {
        const job = await api("jobs", {
          method: "POST",
          body: {
            repo: state.listing.repo,
            branch: state.listing.branch,
            commit_sha: state.listing.commit_sha,
            paths: [...state.selection.keys()],
            options,
            action,
          },
        });
        if (mine === epoch) go(`#/results/${job.id}`);
      },
      (message) => {
        busy = false;
        check();
        fill(problem, errorBox(message));
      },
    );
  };

  const limit = state.config.max_file_bytes;
  fill(
    view,
    banners(),
    h(
      "section",
      { class: "card" },
      h("h2", null, `Selected files (${files.length})`),
      h("p", { class: "muted" }, `${state.listing.repo} · ${state.listing.branch} at ${state.listing.commit_sha.slice(0, 10)} · ${formatBytes(totalSize(state.selection))}`),
      h(
        "ul",
        { class: "rows" },
        files.map((file) =>
          h(
            "li",
            { class: "plain" },
            h("span", { class: "path" }, file.path),
            h("span", { class: "muted" }, formatBytes(file.size)),
            h(
              "button",
              {
                type: "button",
                class: "link",
                "aria-label": `Remove ${file.path}`,
                onclick: () => {
                  state.selection.delete(file.path);
                  steps("convert");
                  route();
                },
              },
              "Remove",
            ),
          ),
        ),
      ),
    ),
    h(
      "section",
      { class: "card" },
      h("h2", null, "Conversion options"),
      h(
        "div",
        { class: "fields" },
        select("ocr", "OCR", [
          ["auto", "On: read pictures of text"],
          ["force", "Force: OCR every page"],
          ["off", "Off: text layer only"],
        ]),
        select("tables", "Table extraction", [
          ["accurate", "Accurate"],
          ["fast", "Fast"],
          ["off", "Off"],
        ]),
        page("page_from", "First page (PDF)"),
        page("page_to", "Last page (PDF)"),
      ),
      h(
        "fieldset",
        null,
        h("legend", null, "Output"),
        box("markdown", "Markdown"),
        box("json_output", "JSON (needed for tables, pages and sections)"),
        box("images", "Extract pictures"),
      ),
      h(
        "p",
        { class: "muted" },
        [
          limit ? `Files over ${formatBytes(limit)} are refused.` : "No file size limit is set.",
          state.config.conversion_timeout_seconds ? `Each conversion may take ${state.config.conversion_timeout_seconds} s.` : "No time limit is set.",
          state.config.retention_hours ? `Results are removed after ${state.config.retention_hours} h.` : "Results stay until deleted or rag-api is replaced.",
        ].join(" "),
      ),
      problem,
      h("div", { class: "actions" }, testButton, indexButton),
      blockerNote,
    ),
  );
  check();
}

// --- routing ----------------------------------------------------------------------------------

function route() {
  if (!state.session) return;
  epoch += 1;
  stopResults();
  const { view: page, job, file } = parseRoute(location.hash);
  steps(page);
  if (page === "files") showFiles();
  else if (page === "convert") showConvert();
  else if (page === "results") showResults(view, job, file);
  else if (page === "compare") showCompare(view);
  else showRepos();
}

async function start() {
  try {
    state.session = await api("session");
    state.config = await api("config");
  } catch (error) {
    // Not signed in yet is the ordinary case: no error to show.
    signedOut(/sign in/i.test(error.message) ? "" : error.message);
    return;
  }
  header();
  route();
}

window.addEventListener("hashchange", route);
start();
