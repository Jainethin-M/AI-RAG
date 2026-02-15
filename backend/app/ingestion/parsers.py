from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from bs4 import BeautifulSoup
from pypdf import PdfReader
import markdown as md_lib

from backend.app.core.logging import get_logger

logger = get_logger("rag.parsers")


@dataclass
class TextBlock:
    text: str
    page: Optional[int] = None
    section: Optional[str] = None


def parse_pdf(path: Path) -> List[TextBlock]:
    reader = PdfReader(str(path))
    blocks: List[TextBlock] = []
    for i, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        txt = re.sub(r"\s+\n", "\n", txt).strip()
        if txt:
            blocks.append(TextBlock(text=txt, page=i + 1, section=None))
    logger.debug("parse.pdf_complete", extra={"file": str(path), "pages": len(reader.pages), "blocks": len(blocks)})
    return blocks


def _parse_html_sections(html: str) -> List[TextBlock]:
    soup = BeautifulSoup(html, "html.parser")
    body = soup.body or soup

    tags = body.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote"], recursive=True)

    blocks: List[TextBlock] = []
    current_section: Optional[str] = None
    current_lines: List[str] = []

    def flush():
        nonlocal current_lines
        if current_lines:
            text = "\n".join(current_lines).strip()
            if text:
                blocks.append(TextBlock(text=text, page=None, section=current_section))
        current_lines = []

    for tag in tags:
        name = (tag.name or "").lower()
        if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            flush()
            current_section = tag.get_text(" ", strip=True) or None
        else:
            txt = tag.get_text(" ", strip=True)
            if txt:
                current_lines.append(txt)

    flush()

    if not blocks:
        # fallback: entire page text
        txt = soup.get_text("\n", strip=True)
        if txt:
            blocks = [TextBlock(text=txt, page=None, section=None)]

    return blocks


def parse_html(path: Path) -> List[TextBlock]:
    html = path.read_text(encoding="utf-8", errors="ignore")
    blocks = _parse_html_sections(html)
    logger.debug("parse.html_complete", extra={"file": str(path), "blocks": len(blocks)})
    return blocks


def parse_markdown(path: Path) -> List[TextBlock]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    html = md_lib.markdown(text, extensions=["extra", "toc"])
    blocks = _parse_html_sections(html)
    logger.debug("parse.md_complete", extra={"file": str(path), "blocks": len(blocks)})
    return blocks


def parse_file(path: Path) -> List[TextBlock]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path)
    if ext in {".html", ".htm"}:
        return parse_html(path)
    if ext in {".md", ".markdown"}:
        return parse_markdown(path)
    raise ValueError(f"Unsupported file extension: {ext}")
