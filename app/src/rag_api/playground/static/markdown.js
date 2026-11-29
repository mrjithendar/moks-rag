// A small Markdown reader for docling's output. The text comes from files in repositories, so it is
// untrusted: it is parsed into a tree and built with createElement/textContent only. Raw HTML stays
// text, links must be http(s) or mailto, and pictures must be data URIs of a picture type.

const SAFE_IMAGE = /^data:image\/(png|jpeg|gif|webp);base64,[A-Za-z0-9+/=\s]+$/;
const SAFE_LINK = /^(https?:\/\/|mailto:)/i;
const LIST_ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const TABLE_RULE = /^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$/;

export function safeImage(src) {
  return SAFE_IMAGE.test(src);
}

export function safeLink(href) {
  return SAFE_LINK.test(href.trim());
}

// Index of the ")" that closes the "(" just before `from`, allowing nested pairs in an address.
function closingParen(text, from) {
  let depth = 0;
  for (let i = from; i < text.length; i += 1) {
    if (text[i] === "(") depth += 1;
    else if (text[i] === ")") {
      if (depth === 0) return i;
      depth -= 1;
    }
  }
  return -1;
}

export function parseInline(text) {
  const out = [];
  let plain = "";
  const flush = () => {
    if (plain) out.push({ type: "text", text: plain });
    plain = "";
  };
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length && /[!-/:-@[-`{-~]/.test(text[i + 1])) {
      plain += text[i + 1];
      i += 2;
      continue;
    }
    if (text.startsWith("<!--", i)) {
      const end = text.indexOf("-->", i + 4);
      if (end !== -1) {
        flush();
        out.push({ type: "note", text: text.slice(i + 4, end).trim() });
        i = end + 3;
        continue;
      }
    }
    if (ch === "`") {
      const end = text.indexOf("`", i + 1);
      if (end > i) {
        flush();
        out.push({ type: "code", text: text.slice(i + 1, end) });
        i = end + 1;
        continue;
      }
    }
    const image = text.startsWith("![", i);
    if (image || ch === "[") {
      const label = i + (image ? 2 : 1);
      const close = text.indexOf("](", label);
      const end = close === -1 ? -1 : closingParen(text, close + 2);
      if (end !== -1) {
        const inner = text.slice(label, close);
        const target = text.slice(close + 2, end);
        flush();
        if (image) out.push({ type: "image", alt: inner, src: target });
        else out.push({ type: "link", href: target, children: parseInline(inner) });
        i = end + 1;
        continue;
      }
    }
    if (text.startsWith("**", i)) {
      const end = text.indexOf("**", i + 2);
      if (end > i + 2) {
        flush();
        out.push({ type: "strong", children: parseInline(text.slice(i + 2, end)) });
        i = end + 2;
        continue;
      }
    }
    if (ch === "*" && text[i + 1] && !/\s/.test(text[i + 1])) {
      const end = text.indexOf("*", i + 1);
      if (end > i + 1 && !/\s/.test(text[end - 1])) {
        flush();
        out.push({ type: "em", children: parseInline(text.slice(i + 1, end)) });
        i = end + 1;
        continue;
      }
    }
    plain += ch;
    i += 1;
  }
  flush();
  return out;
}

function cells(line) {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split(/(?<!\\)\|/).map((cell) => parseInline(cell.trim()));
}

function parseList(lines, start) {
  const first = LIST_ITEM.exec(lines[start]);
  const indent = first[1].length;
  const list = { type: "list", ordered: /\d/.test(first[2]), items: [] };
  let i = start;
  while (i < lines.length) {
    const match = LIST_ITEM.exec(lines[i]);
    if (!match || match[1].length < indent) break;
    if (match[1].length > indent) {
      const [nested, next] = parseList(lines, i);
      list.items[list.items.length - 1].children.push(nested);
      i = next;
      continue;
    }
    list.items.push({ inline: parseInline(match[3]), children: [] });
    i += 1;
  }
  return [list, i];
}

export function parseMarkdown(source) {
  const lines = String(source).replace(/\r\n?/g, "\n").split("\n");
  const blocks = [];
  let paragraph = [];
  const flush = () => {
    if (paragraph.length) blocks.push({ type: "paragraph", inline: parseInline(paragraph.join(" ")) });
    paragraph = [];
  };
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fence = /^\s*(```+|~~~+)\s*([\w+-]*)/.exec(line);
    if (fence) {
      flush();
      const body = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) body.push(lines[i++]);
      i += 1;
      blocks.push({ type: "code", lang: fence[2], text: body.join("\n") });
      continue;
    }
    const heading = /^(#{1,6})\s+(.*)$/.exec(line);
    if (heading) {
      flush();
      blocks.push({ type: "heading", level: heading[1].length, inline: parseInline(heading[2]) });
      i += 1;
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && TABLE_RULE.test(lines[i + 1]) && lines[i + 1].includes("-")) {
      flush();
      const table = { type: "table", header: cells(line), rows: [] };
      i += 2;
      while (i < lines.length && lines[i].trim().startsWith("|")) table.rows.push(cells(lines[i++]));
      blocks.push(table);
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      flush();
      blocks.push({ type: "rule" });
      i += 1;
      continue;
    }
    if (LIST_ITEM.test(line)) {
      flush();
      const [list, next] = parseList(lines, i);
      blocks.push(list);
      i = next;
      continue;
    }
    if (/^\s*>/.test(line)) {
      flush();
      const quoted = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) quoted.push(lines[i++].replace(/^\s*>\s?/, ""));
      blocks.push({ type: "quote", blocks: parseMarkdown(quoted.join("\n")) });
      continue;
    }
    if (!line.trim()) flush();
    else paragraph.push(line.trim());
    i += 1;
  }
  flush();
  return blocks;
}

function inlineNodes(items, doc) {
  return items.map((item) => {
    if (item.type === "text") return doc.createTextNode(item.text);
    if (item.type === "image") {
      if (!safeImage(item.src)) return placeholder(doc, `picture: ${item.alt || "not shown"}`);
      const img = doc.createElement("img");
      img.setAttribute("src", item.src);
      img.setAttribute("alt", item.alt);
      return img;
    }
    if (item.type === "note") return placeholder(doc, item.text);
    if (item.type === "code") return element(doc, "code", [doc.createTextNode(item.text)]);
    if (item.type === "link") {
      if (!safeLink(item.href)) return element(doc, "span", inlineNodes(item.children, doc));
      const a = element(doc, "a", inlineNodes(item.children, doc));
      a.setAttribute("href", item.href.trim());
      a.setAttribute("rel", "noopener noreferrer nofollow");
      a.setAttribute("target", "_blank");
      return a;
    }
    return element(doc, item.type, inlineNodes(item.children, doc));
  });
}

function plainText(items) {
  return items.map((item) => item.text ?? (item.children ? plainText(item.children) : item.alt || "")).join("");
}

function element(doc, tag, children) {
  const node = doc.createElement(tag);
  for (const child of children) node.appendChild(child);
  return node;
}

function placeholder(doc, text) {
  const span = element(doc, "span", [doc.createTextNode(text)]);
  span.setAttribute("class", "md-note");
  return span;
}

function listNode(list, doc) {
  return element(
    doc,
    list.ordered ? "ol" : "ul",
    list.items.map((item) =>
      element(doc, "li", [...inlineNodes(item.inline, doc), ...item.children.map((c) => listNode(c, doc))]),
    ),
  );
}

// The DOM nodes for parsed Markdown. `doc` is the document (tests pass a stand-in).
export function renderMarkdown(blocks, doc) {
  return blocks.map((block) => {
    switch (block.type) {
      case "heading":
        return element(doc, `h${Math.min(6, block.level + 2)}`, inlineNodes(block.inline, doc));
      case "paragraph":
        return element(doc, "p", inlineNodes(block.inline, doc));
      case "code":
        return element(doc, "pre", [element(doc, "code", [doc.createTextNode(block.text)])]);
      case "list":
        return listNode(block, doc);
      case "quote":
        return element(doc, "blockquote", renderMarkdown(block.blocks, doc));
      case "rule":
        return doc.createElement("hr");
      default: {
        // Each cell carries its column's name: a wide table becomes cards on a narrow screen.
        const labels = block.header.map((cell) => plainText(cell));
        const row = (cellsOfRow, tag) =>
          element(
            doc,
            "tr",
            cellsOfRow.map((c, i) => {
              // One wrapper per cell: on a narrow screen a cell is a grid of name and content.
              const node = element(doc, tag, [element(doc, "div", inlineNodes(c, doc))]);
              node.setAttribute("data-label", labels[i] || `Column ${i + 1}`);
              return node;
            }),
          );
        const table = element(doc, "table", [
          element(doc, "thead", [row(block.header, "th")]),
          element(doc, "tbody", block.rows.map((r) => row(r, "td"))),
        ]);
        if (block.header.length > 4) table.setAttribute("class", "wide");
        return table;
      }
    }
  });
}
