from __future__ import annotations

import re
import subprocess
from pathlib import Path


def load_book_text(book_path: str | Path) -> str:
    path = Path(book_path).expanduser().resolve()
    if path.suffix.lower() == ".rtf":
        return _normalize_text(_read_rtf(path))
    return _normalize_text(path.read_text(encoding="utf-8"))


def _read_rtf(path: Path) -> str:
    try:
        result = subprocess.run(
            ["textutil", "-convert", "txt", "-stdout", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        return _strip_rtf_fallback(raw)


def _strip_rtf_fallback(raw: str) -> str:
    if not raw.startswith("{\\rtf"):
        return raw

    text = re.sub(r"\\'[0-9a-fA-F]{2}", " ", raw)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", " ", text)
    text = text.replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", text)


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
