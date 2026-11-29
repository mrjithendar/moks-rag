// Building the page: text only ever goes in as text.

export function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (["checked", "disabled", "value", "indeterminate", "open"].includes(name)) node[name] = value;
    else node.setAttribute(name, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false || child === "") continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

export function fill(node, ...children) {
  node.replaceChildren(...children.flat().filter((c) => c !== null && c !== undefined && c !== false && c !== ""));
  return node;
}

export const badge = (text, tone = "") => h("span", { class: `badge ${tone}` }, text);

export const spinner = (text) => h("p", { class: "muted loading", role: "status" }, text);

export const errorBox = (message, retry) =>
  h(
    "div",
    { class: "alert bad", role: "alert" },
    h("span", null, message),
    retry ? h("button", { type: "button", class: "small", onclick: retry }, "Try again") : null,
  );

export const empty = (title, hint) =>
  h("div", { class: "empty" }, h("strong", null, title), hint ? h("p", { class: "muted" }, hint) : null);

export function pager(state, go) {
  if (state.pages <= 1) return null;
  return h(
    "nav",
    { class: "pager", "aria-label": "Pages" },
    h("button", { type: "button", disabled: state.page <= 1, onclick: () => go(state.page - 1) }, "Previous"),
    h("span", { class: "muted" }, `Page ${state.page} of ${state.pages} · ${state.total} in all`),
    h("button", { type: "button", disabled: state.page >= state.pages, onclick: () => go(state.page + 1) }, "Next"),
  );
}

let toastTimer;
export function toast(message) {
  const node = document.getElementById("toast");
  node.textContent = message;
  node.classList.add("shown");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.remove("shown"), 3500);
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied");
  } catch {
    toast("The browser did not allow copying: use Download");
  }
}

export function saveText(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = h("a", { href: url, download: name });
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
