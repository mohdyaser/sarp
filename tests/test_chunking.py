from __future__ import annotations

import unittest

from swarm_rag.chunking import chunk_by_words


class ChunkingTests(unittest.TestCase):
    def test_chunk_by_words_creates_overlap(self) -> None:
        text = " ".join(f"w{index}" for index in range(12))
        chunks = chunk_by_words(text, chunk_words=5, overlap_words=2)

        self.assertEqual(
            [(chunk.word_start, chunk.word_end, chunk.word_count) for chunk in chunks],
            [(0, 4, 5), (3, 7, 5), (6, 10, 5), (9, 11, 3)],
        )


if __name__ == "__main__":
    unittest.main()
