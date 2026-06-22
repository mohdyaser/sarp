from __future__ import annotations

import asyncio
import json
import os
import re
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

from langfuse import get_client, propagate_attributes
from langfuse.openai import AsyncOpenAI

DEFAULT_SWARM_MODEL = "google/gemma-4-26b-a4b-it:nitro"
DEFAULT_MAIN_MODEL = "google/gemma-4-31b-it:free"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

DEFAULT_WORKER_PROMPT = (
    "Judge whether this chunk directly helps answer the query. Return relevant "
    "only with exact evidence from the chunk. Otherwise return irrelevant."
)
DEFAULT_MAIN_PROMPT = (
    "Answer using only the selected chunks. Cite chunk ids like [chunk_002]. "
    "Mention source names when they matter. If the selected chunks do not "
    "support an answer, say what is missing."
)

Progress = Callable[[str], None] | None


@dataclass(slots=True)
class SarpConfig:
    swarm_model: str = DEFAULT_SWARM_MODEL
    main_model: str = DEFAULT_MAIN_MODEL
    api_key: str | None = None
    base_url: str = DEFAULT_BASE_URL
    chunk_words: int = 1000
    overlap_words: int = 150
    concurrency: int = 4
    max_context_words: int = 2500
    worker_max_tokens: int = 300
    main_max_tokens: int = 700
    max_retries: int = 4
    retry_backoff_seconds: float = 10.0
    trace: bool = True
    include_usage: bool = True
    worker_system_prompt: str = DEFAULT_WORKER_PROMPT
    main_system_prompt: str = DEFAULT_MAIN_PROMPT


@dataclass(slots=True)
class Chunk:
    id: str
    index: int
    word_start: int
    word_end: int
    text: str
    source: str = "memory"

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    def to_dict(self) -> dict:
        return asdict(self) | {"word_count": self.word_count}


@dataclass(slots=True)
class Decision:
    chunk_id: str
    word_start: int
    word_end: int
    decision: str
    source: str = ""
    reason: str = ""
    evidence_spans: list[str] = field(default_factory=list)
    latency_ms: int | None = None
    raw_output: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class SarpResult:
    run_id: str
    query: str
    source: str
    status: str
    answer: str
    decisions: list[Decision]
    selected_chunks: list[Decision]
    config: dict
    sources: list[str] = field(default_factory=list)
    trace_id: str | None = None
    timings_ms: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "status": self.status,
            "query": self.query,
            "source": self.source,
            "sources": self.sources or [self.source],
            "config": self.config,
            "timings_ms": self.timings_ms,
            "decisions": [decision.to_dict() for decision in self.decisions],
            "selected_chunks": [decision.to_dict() for decision in self.selected_chunks],
            "answer": self.answer,
        }


class Sarp:
    def __init__(self, config: SarpConfig | None = None):
        self.config = config or SarpConfig()

    async def ask_file(
        self,
        query: str,
        path: str | Path,
        *,
        retrieval_only: bool = False,
        progress: Progress = None,
        debug_workers: bool = False,
    ) -> SarpResult:
        return await self.ask_files(
            query,
            [path],
            retrieval_only=retrieval_only,
            progress=progress,
            debug_workers=debug_workers,
        )

    async def ask_files(
        self,
        query: str,
        paths: list[str | Path],
        *,
        retrieval_only: bool = False,
        progress: Progress = None,
        debug_workers: bool = False,
    ) -> SarpResult:
        resolved = [Path(path).expanduser().resolve() for path in paths]
        if not resolved:
            raise ValueError("Pass at least one file path.")
        return await self.ask_sources(
            query,
            [(str(path), read_text(path)) for path in resolved],
            retrieval_only=retrieval_only,
            progress=progress,
            debug_workers=debug_workers,
        )

    async def ask_text(
        self,
        query: str,
        text: str,
        *,
        source: str = "memory",
        retrieval_only: bool = False,
        progress: Progress = None,
        debug_workers: bool = False,
    ) -> SarpResult:
        return await self.ask_sources(
            query,
            [(source, text)],
            retrieval_only=retrieval_only,
            progress=progress,
            debug_workers=debug_workers,
        )

    async def ask_sources(
        self,
        query: str,
        sources: list[tuple[str, str]],
        *,
        retrieval_only: bool = False,
        progress: Progress = None,
        debug_workers: bool = False,
    ) -> SarpResult:
        self._validate_config()
        if not sources:
            raise ValueError("Pass at least one source.")
        run_id, started = _now_id(), time.perf_counter()
        source_names = [name for name, _ in sources]
        chunks = chunk_sources(sources, self.config.chunk_words, self.config.overlap_words)
        _progress(progress, f"Sources: {len(source_names)}")
        _progress(progress, f"Chunks: {len(chunks)}")

        trace_context = self._trace_context()
        attributes_context = (
            propagate_attributes(session_id=run_id, tags=["sarp", "swarm-retrieval"])
            if self._tracing_enabled()
            else nullcontext()
        )
        with trace_context as trace:
            with attributes_context:
                if trace:
                    trace.update(
                        input={"query": query, "source_count": len(source_names), "chunk_count": len(chunks)},
                        metadata=self.public_config() | {"run_id": run_id},
                    )
                retrieval_started = time.perf_counter()
                decisions = await self.retrieve(query, chunks, progress, debug_workers)
                selected = [decision for decision in decisions if decision.decision == "relevant"]
                answer = "Retrieval-only run; main synthesis skipped."
                timings = {"retrieval": _elapsed_ms(retrieval_started)}
                if not retrieval_only:
                    synthesis_started = time.perf_counter()
                    answer = await self.synthesize(query, chunks, selected)
                    timings["synthesis"] = _elapsed_ms(synthesis_started)
                timings["total"] = _elapsed_ms(started)
                return SarpResult(
                    run_id=run_id,
                    trace_id=getattr(trace, "trace_id", None),
                    status="retrieved" if retrieval_only else "complete",
                    query=query,
                    source=_source_label(source_names),
                    sources=source_names,
                    config=self.public_config(),
                    timings_ms=timings,
                    decisions=decisions,
                    selected_chunks=selected,
                    answer=answer,
                )

    async def retrieve(
        self,
        query: str,
        chunks: list[Chunk],
        progress: Progress = None,
        debug_workers: bool = False,
    ) -> list[Decision]:
        semaphore = asyncio.Semaphore(self.config.concurrency)

        async def scan(chunk: Chunk) -> Decision:
            async with semaphore:
                decision = await self.classify(query, chunk, debug_workers)
                _progress(progress, f"scanned {chunk.id}: {decision.decision}")
                return decision

        return await asyncio.gather(*(scan(chunk) for chunk in chunks))

    async def classify(self, query: str, chunk: Chunk, debug_workers: bool = False) -> Decision:
        started = time.perf_counter()
        raw = await self.call_model(
            self.config.swarm_model,
            [
                {"role": "system", "content": self.config.worker_system_prompt},
                {"role": "user", "content": worker_prompt(query, chunk)},
            ],
            max_tokens=self.config.worker_max_tokens,
            response_format={"type": "json_object"},
        )
        if debug_workers:
            print(f"raw {chunk.id}: {' '.join(raw.split())[:240]}", flush=True)
        parsed = parse_json(raw)
        spans = [
            span
            for span in parsed.get("evidence_spans", [])
            if isinstance(span, str) and span and span in chunk.text
        ]
        decision = str(parsed.get("decision", "irrelevant")).strip().lower()
        decision = "relevant" if decision == "relevant" and spans else "irrelevant"
        return Decision(
            chunk_id=chunk.id,
            word_start=chunk.word_start,
            word_end=chunk.word_end,
            decision=decision,
            source=chunk.source,
            reason=str(parsed.get("reason", "")),
            evidence_spans=spans,
            latency_ms=_elapsed_ms(started),
            raw_output=raw if debug_workers else None,
        )

    async def synthesize(
        self,
        query: str,
        chunks: list[Chunk],
        selected: list[Decision],
    ) -> str:
        if not selected:
            return "I could not find any relevant chunks in the exhaustive scan."
        chunk_by_id = {chunk.id: chunk for chunk in chunks}
        context, remaining = [], self.config.max_context_words
        for decision in selected:
            chunk = chunk_by_id.get(decision.chunk_id)
            if not chunk or remaining <= 0:
                continue
            words = chunk.text.split()[:remaining]
            remaining -= len(words)
            context.append(
                f"[{chunk.id}] source={chunk.source} words={chunk.word_start}-{chunk.word_end}\n"
                f"reason={decision.reason}\n"
                f"evidence={' | '.join(decision.evidence_spans)}\n"
                f"{' '.join(words)}"
            )
        return await self.call_model(
            self.config.main_model,
            [
                {"role": "system", "content": self.config.main_system_prompt},
                {
                    "role": "user",
                    "content": f"Query: {query}\n\nSelected chunks:\n\n" + "\n\n---\n\n".join(context),
                },
            ],
            max_tokens=self.config.main_max_tokens,
        )

    async def call_model(
        self,
        model: str,
        messages: list[dict],
        *,
        max_tokens: int,
        response_format: dict | None = None,
    ) -> str:
        client = AsyncOpenAI(api_key=self._api_key(), base_url=self.config.base_url)
        request = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if response_format:
            request["response_format"] = response_format
        if self.config.include_usage:
            request["extra_body"] = {"usage": {"include": True}}

        for attempt in range(self.config.max_retries + 1):
            try:
                completion = await client.chat.completions.create(**request)
                return completion.choices[0].message.content or ""
            except Exception:
                if attempt == self.config.max_retries:
                    raise
                await asyncio.sleep(self.config.retry_backoff_seconds)
        raise RuntimeError("unreachable")

    def public_config(self) -> dict:
        return {
            "swarm_model": self.config.swarm_model,
            "main_model": self.config.main_model,
            "base_url": self.config.base_url,
            "chunk_words": self.config.chunk_words,
            "overlap_words": self.config.overlap_words,
            "concurrency": self.config.concurrency,
            "max_context_words": self.config.max_context_words,
            "worker_max_tokens": self.config.worker_max_tokens,
            "main_max_tokens": self.config.main_max_tokens,
            "max_retries": self.config.max_retries,
            "retry_backoff_seconds": self.config.retry_backoff_seconds,
            "trace": self.config.trace,
        }

    def _api_key(self) -> str:
        key = self.config.api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("SARP_API_KEY")
        if not key:
            raise ValueError("Set OPENROUTER_API_KEY or pass SarpConfig(api_key=...).")
        return key

    def _tracing_enabled(self) -> bool:
        return bool(
            self.config.trace
            and os.getenv("LANGFUSE_PUBLIC_KEY")
            and os.getenv("LANGFUSE_SECRET_KEY")
        )

    def _trace_context(self):
        if not self._tracing_enabled():
            return nullcontext(None)
        return get_client().start_as_current_observation(as_type="agent", name="sarp.workflow")

    def _validate_config(self) -> None:
        if min(self.config.chunk_words, self.config.concurrency, self.config.max_context_words) <= 0:
            raise ValueError("chunk_words, concurrency, and max_context_words must be positive.")
        if self.config.overlap_words < 0 or self.config.overlap_words >= self.config.chunk_words:
            raise ValueError("overlap_words must be smaller than chunk_words.")


async def ask_async(
    query: str,
    *,
    text: str | None = None,
    path: str | Path | None = None,
    paths: list[str | Path] | None = None,
    config: SarpConfig | None = None,
    retrieval_only: bool = False,
) -> SarpResult:
    if sum(value is not None for value in [text, path, paths]) != 1:
        raise ValueError("Pass exactly one of text=, path=, or paths=.")
    engine = Sarp(config)
    if paths is not None:
        return await engine.ask_files(query, paths, retrieval_only=retrieval_only)
    if path is not None:
        return await engine.ask_file(query, path, retrieval_only=retrieval_only)
    return await engine.ask_text(query, text or "", retrieval_only=retrieval_only)


def ask(
    query: str,
    *,
    text: str | None = None,
    path: str | Path | None = None,
    paths: list[str | Path] | None = None,
    config: SarpConfig | None = None,
    retrieval_only: bool = False,
) -> SarpResult:
    return asyncio.run(
        ask_async(
            query,
            text=text,
            path=path,
            paths=paths,
            config=config,
            retrieval_only=retrieval_only,
        )
    )


def read_text(path: str | Path) -> str:
    return re.sub(r"\s+", " ", Path(path).read_text(encoding="utf-8").replace("\u2028", "\n")).strip()


def chunk_text(
    text: str,
    chunk_words: int = 1000,
    overlap_words: int = 150,
    *,
    source: str = "memory",
) -> list[Chunk]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words.")
    words, step = text.split(), chunk_words - overlap_words
    return [
        Chunk(
            id=f"chunk_{index + 1:03d}",
            index=index + 1,
            word_start=start,
            word_end=min(start + chunk_words, len(words)) - 1,
            text=" ".join(words[start : start + chunk_words]),
            source=source,
        )
        for index, start in enumerate(range(0, len(words), step))
    ]


def chunk_sources(
    sources: list[tuple[str, str]],
    chunk_words: int = 1000,
    overlap_words: int = 150,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in sources:
        for chunk in chunk_text(text, chunk_words, overlap_words, source=source):
            chunks.append(
                Chunk(
                    id=f"chunk_{len(chunks) + 1:03d}",
                    index=len(chunks) + 1,
                    word_start=chunk.word_start,
                    word_end=chunk.word_end,
                    text=chunk.text,
                    source=source,
                )
            )
    return chunks


def worker_prompt(query: str, chunk: Chunk) -> str:
    return "\n".join(
        [
            f"Query: {query}",
            f"Chunk id: {chunk.id}",
            f"Source: {chunk.source}",
            f"Word range: {chunk.word_start}-{chunk.word_end}",
            "Chunk:",
            '"""',
            chunk.text,
            '"""',
            'Return JSON only: {"decision":"relevant | irrelevant","reason":"short reason","evidence_spans":["exact quote"]}',
        ]
    )


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text or "", re.S)
        return json.loads(match.group(0)) if match else {
            "decision": "irrelevant",
            "reason": "No JSON returned.",
            "evidence_spans": [],
        }


def save_result(result: SarpResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def decisions_from_dicts(values: list[dict]) -> list[Decision]:
    return [
        Decision(
            chunk_id=value["chunk_id"],
            word_start=value["word_start"],
            word_end=value["word_end"],
            decision=value["decision"],
            source=value.get("source", ""),
            reason=value.get("reason", ""),
            evidence_spans=list(value.get("evidence_spans", [])),
            latency_ms=value.get("latency_ms"),
            raw_output=value.get("raw_output"),
        )
        for value in values
    ]


def _now_id() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _progress(progress: Progress, message: str) -> None:
    if progress:
        progress(message)


def _source_label(sources: list[str]) -> str:
    return sources[0] if len(sources) == 1 else f"{len(sources)} sources"
