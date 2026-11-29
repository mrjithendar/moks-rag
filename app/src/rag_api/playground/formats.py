"""The file formats the playground converts, and the check that a file is what its name says.

The list is what docling-serve 1.39.0 (docling 2.152.0, the CPU image) converted when tried on mk4.
Left out on purpose: legacy Office (.doc, .xls, .ppt) and RTF (an RTF sample failed there, the
binary formats are unverified), audio and video (no speech model in the CPU image), and formats
whose extension says nothing (.xml, .json).
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from dataclasses import dataclass

LFS_PREFIX = b"version https://git-lfs.github.com/spec/"

Check = Callable[[bytes], bool]


class InvalidFile(ValueError):
    """The file is not something the playground can convert."""


def _starts(*prefixes: bytes) -> Check:
    return lambda data: data.startswith(prefixes)


def _is_pdf(data: bytes) -> bool:
    # Readers accept a few bytes of junk before the header.
    return b"%PDF-" in data[:1024]


def _is_webp(data: bytes) -> bool:
    return data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def _zip_part(name: str) -> Check:
    def check(data: bytes) -> bool:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                return name in archive.namelist()
        except (zipfile.BadZipFile, OSError, ValueError):
            return False

    return check


def _zip_mimetype(mime: str) -> Check:
    def check(data: bytes) -> bool:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive, archive.open("mimetype") as part:
                # Bounded read: never unpack more of an untrusted archive than the answer needs.
                return part.read(len(mime) + 1).decode("ascii", "replace").startswith(mime)
        except (zipfile.BadZipFile, KeyError, OSError, ValueError, RuntimeError):
            return False

    return check


def _is_text(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return False
    return True


def _is_html(data: bytes) -> bool:
    return _is_text(data) and b"<" in data


def _is_vtt(data: bytes) -> bool:
    return _is_text(data) and data.lstrip(b"\xef\xbb\xbf").startswith(b"WEBVTT")


def _is_mail(data: bytes) -> bool:
    return b"\x00" not in data and b":" in data[:2000]


@dataclass(frozen=True)
class Format:
    key: str  # docling's from_formats value
    label: str
    mime: str
    check: Check


def _formats() -> dict[str, Format]:
    office = "application/vnd.openxmlformats-officedocument"
    odf = "application/vnd.oasis.opendocument"
    table: dict[str, Format] = {}

    def add(extensions: str, key: str, label: str, mime: str, check: Check) -> None:
        for ext in extensions.split():
            table[ext] = Format(key, label, mime, check)

    add("pdf", "pdf", "PDF", "application/pdf", _is_pdf)
    add(
        "docx dotx docm dotm",
        "docx",
        "Word",
        f"{office}.wordprocessingml.document",
        _zip_part("word/document.xml"),
    )
    add(
        "pptx potx ppsx pptm potm ppsm",
        "pptx",
        "PowerPoint",
        f"{office}.presentationml.presentation",
        _zip_part("ppt/presentation.xml"),
    )
    add(
        "xlsx xlsm xltx xltm",
        "xlsx",
        "Excel",
        f"{office}.spreadsheetml.sheet",
        _zip_part("xl/workbook.xml"),
    )
    add("html htm xhtml", "html", "HTML", "text/html", _is_html)
    add("png", "image", "PNG image", "image/png", _starts(b"\x89PNG\r\n\x1a\n"))
    add("jpg jpeg", "image", "JPEG image", "image/jpeg", _starts(b"\xff\xd8\xff"))
    add("tif tiff", "image", "TIFF image", "image/tiff", _starts(b"II*\x00", b"MM\x00*"))
    add("bmp", "image", "BMP image", "image/bmp", _starts(b"BM"))
    add("webp", "image", "WebP image", "image/webp", _is_webp)
    add("gif", "image", "GIF image", "image/gif", _starts(b"GIF87a", b"GIF89a"))
    add("md markdown txt text qmd rmd", "md", "Markdown / text", "text/markdown", _is_text)
    add("adoc asciidoc", "asciidoc", "AsciiDoc", "text/asciidoc", _is_text)
    add("csv", "csv", "CSV", "text/csv", _is_text)
    for exts, key, label, kind in (
        ("odt ott", "odt", "OpenDocument text", "text"),
        ("ods ots", "ods", "OpenDocument sheet", "spreadsheet"),
        ("odp otp", "odp", "OpenDocument slides", "presentation"),
    ):
        add(exts, key, label, f"{odf}.{kind}", _zip_mimetype(f"{odf}.{kind}"))
    add("epub", "epub", "EPUB", "application/epub+zip", _zip_mimetype("application/epub+zip"))
    add("eml", "email", "Email", "message/rfc822", _is_mail)
    add("vtt", "vtt", "WebVTT", "text/vtt", _is_vtt)
    add("tex latex", "latex", "LaTeX", "text/x-tex", _is_text)
    return table


BY_EXTENSION: dict[str, Format] = _formats()


def extension(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    stem, dot, ext = name.rpartition(".")
    return ext.lower() if dot and stem else ""


def format_of(path: str) -> Format | None:
    return BY_EXTENSION.get(extension(path))


def validate(path: str, content: bytes) -> Format:
    """The format of this file, or InvalidFile saying why it cannot be converted."""
    fmt = format_of(path)
    if fmt is None:
        raise InvalidFile("not a format the playground converts")
    if not content:
        raise InvalidFile("the file is empty")
    if content.startswith(LFS_PREFIX):
        raise InvalidFile(
            "this file is stored with Git LFS: the repository holds only a pointer to it"
        )
    if not fmt.check(content):
        raise InvalidFile(
            f"named .{extension(path)} but its content is not a valid {fmt.label} file"
        )
    return fmt


def describe() -> list[dict[str, object]]:
    """The supported formats, for the browser: label → extensions, in the order defined above."""
    grouped: dict[str, list[str]] = {}
    for ext, fmt in BY_EXTENSION.items():
        grouped.setdefault(fmt.label, []).append(ext)
    return [{"label": label, "extensions": exts} for label, exts in grouped.items()]
