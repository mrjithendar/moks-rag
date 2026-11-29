"""The conversion options a playground user chooses, and the docling-serve form fields for them."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_api.playground.formats import Format

# docling's own "to the last page".
LAST_PAGE = 9223372036854775807


class ConversionOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ocr: Literal["auto", "off", "force"] = Field(
        default="auto",
        description="auto: read pictures of text; off: text layer only; force: OCR every page",
    )
    tables: Literal["accurate", "fast", "off"] = "accurate"
    markdown: bool = True
    json_output: bool = True
    images: bool = False
    page_from: int | None = Field(default=None, ge=1)
    page_to: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check(self) -> ConversionOptions:
        if not self.markdown and not self.json_output:
            raise ValueError("choose at least one output: Markdown or JSON")
        if self.page_from and self.page_to and self.page_to < self.page_from:
            raise ValueError("the last page is before the first page")
        return self

    @property
    def page_range(self) -> tuple[int, int] | None:
        if self.page_from is None and self.page_to is None:
            return None
        return (self.page_from or 1, self.page_to or LAST_PAGE)

    def form(self, fmt: Format, document_timeout: float | None) -> dict[str, Any]:
        """The multipart fields of /v1/convert/file/async for one file of this format."""
        outputs = [o for o, on in (("md", self.markdown), ("json", self.json_output)) if on]
        fields: dict[str, Any] = {
            "from_formats": fmt.key,
            "to_formats": outputs,
            "do_ocr": "false" if self.ocr == "off" else "true",
            "force_ocr": "true" if self.ocr == "force" else "false",
            "do_table_structure": "false" if self.tables == "off" else "true",
            "table_mode": "fast" if self.tables == "fast" else "accurate",
            "include_images": "true" if self.images else "false",
            "image_export_mode": "embedded" if self.images else "placeholder",
            "abort_on_error": "false",
        }
        # Only PDF has pages docling can be asked for; on other formats the range would be refused.
        if self.page_range and fmt.key == "pdf":
            fields["page_range"] = [str(n) for n in self.page_range]
        if document_timeout is not None:
            fields["document_timeout"] = f"{document_timeout:g}"
        return fields

    def fingerprint(self, docling_version: str) -> str:
        """What decides the extracted text: equal fingerprints of an equal file give equal text."""
        material = {
            "ocr": self.ocr,
            "tables": self.tables,
            "page_range": self.page_range,
            "docling": docling_version,
        }
        return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()[:16]
