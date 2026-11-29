"""What the inspector shows, derived from a docling-serve result: pages, sections, tables, pictures.

Reads the DoclingDocument JSON (docling-core 2.x): `texts` in reading order with `label` and
`prov[].page_no`, `tables[].data.table_cells` with spans, `pictures[].image.uri` (a data URI when
images were extracted), `pages` and `groups` (a spreadsheet's sheets are groups labelled "sheet").
Word and HTML documents have no pages: their items carry no page number.
"""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any

_DATA_IMAGE = re.compile(r"!\[[^\]]*\]\(data:[^)]*\)")
_MD_DATA_URI = re.compile(r"!\[[^\]]*\]\((data:image/[^)]*)\)")
_URI = re.compile(r"^data:(image/(?:png|jpeg|gif|webp));base64,(.*)$", re.DOTALL)
_HEADINGS = frozenset({"title", "section_header"})
_SIGNATURES = {
    "image/png": (b"\x89PNG", "png"),
    "image/jpeg": (b"\xff\xd8\xff", "jpg"),
    "image/gif": (b"GIF8", "gif"),
    "image/webp": (b"RIFF", "webp"),
}
IMAGE_TYPES = {ext: mime for mime, (_, ext) in _SIGNATURES.items()}


def strip_images(markdown: str) -> str:
    """Markdown without embedded pictures: the placeholder a conversion without images writes, so
    an indexed document reads the same whether or not images were extracted.
    """
    return _DATA_IMAGE.sub("<!-- image -->", markdown)


def decode_image(uri: str) -> tuple[str, bytes] | None:
    """(file extension, bytes) of a data URI holding a picture, if it really is one."""
    match = _URI.match(uri or "")
    if not match:
        return None
    signature, ext = _SIGNATURES[match.group(1)]
    try:
        data = base64.b64decode(match.group(2), validate=True)
    except (binascii.Error, ValueError):
        return None
    return (ext, data) if data.startswith(signature) else None


def redact_data_uris(value: Any) -> Any:
    """The JSON preview without the base64 bodies (the download keeps them)."""
    if isinstance(value, str):
        if value.startswith("data:") and len(value) > 200:
            head = value.split(",", 1)[0]
            return f"{head},… ({len(value) // 1024} KB left out of the preview)"
        return value
    if isinstance(value, list):
        return [redact_data_uris(v) for v in value]
    if isinstance(value, dict):
        return {k: redact_data_uris(v) for k, v in value.items()}
    return value


def _page_of(item: dict[str, Any]) -> int | None:
    prov = item.get("prov") or []
    number = prov[0].get("page_no") if prov and isinstance(prov[0], dict) else None
    return number if isinstance(number, int) else None


def _ref(doc: dict[str, Any], ref: Any) -> dict[str, Any] | None:
    """Follow {"$ref": "#/texts/3"}."""
    target = ref.get("$ref") if isinstance(ref, dict) else None
    if not isinstance(target, str):
        return None
    parts = target.removeprefix("#/").split("/")
    if len(parts) != 2 or not parts[1].isdigit():
        return None
    items = doc.get(parts[0]) or []
    index = int(parts[1])
    return items[index] if index < len(items) else None


def _caption(doc: dict[str, Any], item: dict[str, Any]) -> str:
    texts = [(_ref(doc, c) or {}).get("text") for c in item.get("captions") or []]
    return " ".join(t for t in texts if t)


def _table(doc: dict[str, Any], index: int, table: dict[str, Any]) -> dict[str, Any]:
    data = table.get("data") or {}
    cells = [
        {
            "row": c.get("start_row_offset_idx", 0),
            "col": c.get("start_col_offset_idx", 0),
            "row_span": c.get("row_span", 1),
            "col_span": c.get("col_span", 1),
            "text": str(c.get("text") or ""),
            "header": bool(c.get("column_header") or c.get("row_header")),
            "column_header": bool(c.get("column_header")),
        }
        for c in data.get("table_cells") or []
    ]
    return {
        "index": index,
        "page": _page_of(table),
        "caption": _caption(doc, table),
        "rows": data.get("num_rows", 0),
        "cols": data.get("num_cols", 0),
        "cells": sorted(cells, key=lambda c: (c["row"], c["col"])),
    }


def _sheet_names(doc: dict[str, Any]) -> dict[int, str]:
    names: dict[int, str] = {}
    for group in doc.get("groups") or []:
        if group.get("label") != "sheet":
            continue
        name = str(group.get("name") or "").removeprefix("sheet: ")
        for child in group.get("children") or []:
            page = _page_of(_ref(doc, child) or {})
            if page is not None:
                names.setdefault(page, name)
    return names


def inspect(
    markdown: str, doc: dict[str, Any] | None
) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
    """(the inspector's data, the extracted pictures as (file name, bytes))."""
    images: list[tuple[str, bytes]] = []
    sections: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    pictures: list[dict[str, Any]] = []
    pages: dict[int, dict[str, Any]] = {}

    def page(number: int | None) -> dict[str, Any] | None:
        if number is None:
            return None
        return pages.setdefault(
            number,
            {"page": number, "name": "", "headings": 0, "tables": 0, "pictures": 0, "chars": 0},
        )

    def save(uri: str) -> str | None:
        decoded = decode_image(uri)
        if decoded is None:
            return None
        name = f"{len(images)}.{decoded[0]}"
        images.append((name, decoded[1]))
        return name

    if doc:
        for key in doc.get("pages") or {}:
            if str(key).isdigit():
                page(int(key))
        for text in doc.get("texts") or []:
            number = _page_of(text)
            entry = page(number)
            body = str(text.get("text") or "")
            if entry:
                entry["chars"] += len(body)
            if text.get("label") in _HEADINGS:
                level = 0 if text.get("label") == "title" else int(text.get("level") or 1)
                sections.append({"title": body, "level": level, "page": number})
                if entry:
                    entry["headings"] += 1
        for index, table in enumerate(doc.get("tables") or []):
            tables.append(_table(doc, index, table))
            entry = page(tables[-1]["page"])
            if entry:
                entry["tables"] += 1
        for index, picture in enumerate(doc.get("pictures") or []):
            image = picture.get("image") or {}
            size = image.get("size") or {}
            number = _page_of(picture)
            pictures.append(
                {
                    "index": index,
                    "page": number,
                    "caption": _caption(doc, picture),
                    "width": size.get("width"),
                    "height": size.get("height"),
                    "file": save(str(image.get("uri") or "")),
                }
            )
            entry = page(number)
            if entry:
                entry["pictures"] += 1
        for number, name in _sheet_names(doc).items():
            if number in pages:
                pages[number]["name"] = name
    else:
        # Without JSON output the pictures are only in the Markdown.
        for index, match in enumerate(_MD_DATA_URI.finditer(markdown)):
            pictures.append(
                {
                    "index": index,
                    "page": None,
                    "caption": "",
                    "width": None,
                    "height": None,
                    "file": save(match.group(1)),
                }
            )

    text = strip_images(markdown).replace("<!-- image -->", "")
    stats = {
        "chars": len(text.strip()),
        "words": len(re.findall(r"[^\W_]+", text)),
        "pages": len(pages) or None,  # Word, HTML and text files have no pages
        # Structure is known only from the JSON output.
        "sections": len(sections) if doc else None,
        "tables": len(tables) if doc else None,
        "pictures": len(pictures),
    }
    data = {
        "stats": stats,
        "pages": [pages[n] for n in sorted(pages)],
        "sections": sections,
        "tables": tables,
        "pictures": pictures,
        "has_json": doc is not None,
    }
    return data, images
