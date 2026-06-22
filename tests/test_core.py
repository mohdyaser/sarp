from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from sarp import Chunk, Decision, Sarp, SarpConfig, chunk_sources, chunk_text, parse_json
from sarp.cli import parse_args, source_paths


class FakeSarp(Sarp):
    async def classify(self, query: str, chunk: Chunk, debug_workers: bool = False) -> Decision:
        if "rabbit" in chunk.text:
            return Decision(
                chunk_id=chunk.id,
                word_start=chunk.word_start,
                word_end=chunk.word_end,
                decision="relevant",
                source=chunk.source,
                reason="Contains direct evidence.",
                evidence_spans=["rabbit"],
            )
        return Decision(
            chunk_id=chunk.id,
            word_start=chunk.word_start,
            word_end=chunk.word_end,
            decision="irrelevant",
            source=chunk.source,
            reason="No direct evidence.",
        )

    async def synthesize(self, query: str, chunks: list[Chunk], selected: list[Decision]) -> str:
        return f"selected {len(selected)} chunk"


class CoreTests(unittest.TestCase):
    def test_chunk_text_overlaps(self) -> None:
        chunks = chunk_text(" ".join(f"w{i}" for i in range(12)), 5, 2)

        self.assertEqual(
            [(chunk.word_start, chunk.word_end, chunk.word_count) for chunk in chunks],
            [(0, 4, 5), (3, 7, 5), (6, 10, 5), (9, 11, 3)],
        )

    def test_parse_json_recovers_embedded_object(self) -> None:
        parsed = parse_json('ok {"decision":"relevant","evidence_spans":["x"]} thanks')

        self.assertEqual(parsed["decision"], "relevant")

    def test_public_api_runs_without_network_when_model_calls_are_overridden(self) -> None:
        engine = FakeSarp(SarpConfig(chunk_words=4, overlap_words=1, concurrency=2, trace=False))
        result = asyncio.run(
            engine.ask_text(
                "Where is the rabbit mentioned?",
                "rabbit hole opening words and then unrelated material follows",
                source="unit-test",
            )
        )

        self.assertEqual(result.answer, "selected 1 chunk")
        self.assertEqual([chunk.chunk_id for chunk in result.selected_chunks], ["chunk_001"])
        self.assertEqual(result.selected_chunks[0].source, "unit-test")
        self.assertEqual(result.status, "complete")

    def test_public_api_accepts_multiple_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.txt"
            second = Path(directory) / "second.txt"
            first.write_text("rabbit evidence lives here", encoding="utf-8")
            second.write_text("unrelated material lives here", encoding="utf-8")
            engine = FakeSarp(SarpConfig(chunk_words=4, overlap_words=1, concurrency=2, trace=False))

            result = asyncio.run(engine.ask_files("Where is the rabbit?", [first, second]))

        self.assertEqual(result.source, "2 sources")
        self.assertEqual(result.sources, [str(first.resolve()), str(second.resolve())])
        self.assertEqual([chunk.chunk_id for chunk in result.selected_chunks], ["chunk_001"])
        self.assertEqual(result.selected_chunks[0].source, str(first.resolve()))

    def test_chunk_sources_uses_global_chunk_ids_and_keeps_source(self) -> None:
        chunks = chunk_sources([("a.txt", "one two three"), ("b.txt", "four five six")], 2, 0)

        self.assertEqual([chunk.id for chunk in chunks], ["chunk_001", "chunk_002", "chunk_003", "chunk_004"])
        self.assertEqual([chunk.source for chunk in chunks], ["a.txt", "a.txt", "b.txt", "b.txt"])

    def test_cli_accepts_multiple_files(self) -> None:
        args = parse_args(["What changed?", "--files", "a.txt", "b.txt"])

        self.assertEqual(source_paths(args), [Path("a.txt"), Path("b.txt")])

    def test_public_config_omits_api_key(self) -> None:
        engine = Sarp(SarpConfig(api_key="secret"))

        self.assertNotIn("api_key", engine.public_config())


if __name__ == "__main__":
    unittest.main()
