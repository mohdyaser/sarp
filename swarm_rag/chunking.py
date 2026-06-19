from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    index: int
    word_start: int
    word_end: int
    word_count: int
    text: str


def chunk_by_words(text: str, chunk_words: int = 1000, overlap_words: int = 150) -> list[Chunk]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive.")
    if overlap_words < 0:
        raise ValueError("overlap_words must be non-negative.")
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words.")

    words = re.findall(r"\S+", text)
    step = chunk_words - overlap_words
    chunks: list[Chunk] = []

    for start in range(0, len(words), step):
        end = min(start + chunk_words, len(words))
        index = len(chunks) + 1
        chunks.append(
            Chunk(
                id=f"chunk_{index:03d}",
                index=index,
                word_start=start,
                word_end=end - 1,
                word_count=end - start,
                text=" ".join(words[start:end]),
            )
        )
        if end == len(words):
            break

    return chunks
