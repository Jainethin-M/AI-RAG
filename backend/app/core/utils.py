from __future__ import annotations

import re
from pathlib import Path


_SUPPORTED_EXTS = {".pdf", ".html", ".htm", ".md", ".markdown"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def is_supported_doc_extension(ext: str) -> bool:
    return ext.lower() in _SUPPORTED_EXTS


def secure_filename(name: str) -> str:
    """
    Minimal filename sanitizer for local demo usage.
    """
    name = name.strip().replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    if not name:
        return "file"
    return name
