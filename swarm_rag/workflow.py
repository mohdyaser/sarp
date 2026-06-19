from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langfuse import get_client, propagate_attributes

from .book import load_book_text
from .chunking import Chunk, chunk_by_words
from .json_utils import parse_worker_json_like
from .models import WorkerDecision
from .openrouter import chat_completion, create_openrouter_client

DEFAULT_SWARM_MODEL = "google/gemma-4-26b-a4b-it:nitro"
DEFAULT_MAIN_MODEL = "google/gemma-4-31b-it:free"


async def run_workflow(options: Any) -> dict[str, Any]:
    langfuse = get_client()
    run_id = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    started_at = time.perf_counter()

    with langfuse.start_as_current_observation(
        as_type="agent",
        name="recall-first-rag",
    ) as agent:
        with propagate_attributes(
            session_id=run_id,
            tags=["recall-first", "swarm", "openrouter", "python"],
            metadata={"app": "sarb", "workflow": "query-retrieval-main-final"},
        ):
            agent.update(
                input={
                    "query": options.query,
                    "book": str(options.book),
                    "chunk_words": options.chunk_words,
                    "overlap_words": options.overlap_words,
                },
                metadata={
                    "swarm_model": options.swarm_model,
                    "main_model": options.main_model,
                },
            )

            print(f"Book: {options.book}", flush=True)
            text = load_book_text(options.book)
            chunks = chunk_by_words(text, options.chunk_words, options.overlap_words)
            if options.limit_chunks is not None:
                chunks = chunks[: options.limit_chunks]

            print(
                f"Chunks: {len(chunks)} ({options.chunk_words} words, "
                f"{options.overlap_words} overlap)",
                flush=True,
            )
            print(f"Swarm model: {options.swarm_model}", flush=True)
            print(f"Main model: {options.main_model}", flush=True)
            print(
                "Langfuse tracing: "
                f"{'enabled' if _has_langfuse_credentials() else 'disabled'}",
                flush=True,
            )

            client = create_openrouter_client()

            print(f"Scanning chunks with concurrency {options.concurrency}...", flush=True)
            retrieval_started = time.perf_counter()
            decisions = await run_swarm_retrieval(
                client=client,
                chunks=chunks,
                query=options.query,
                model=options.swarm_model,
                concurrency=options.concurrency,
                progress=not options.quiet,
                debug_workers=options.debug_workers,
                timeout_seconds=options.worker_timeout_seconds,
            )
            retrieval_ms = _elapsed_ms(retrieval_started)
            selected = select_chunks(chunks, decisions, options.include_maybe)
            print(
                f"Selected: {len(selected)}/{len(chunks)} chunks in {retrieval_ms}ms",
                flush=True,
            )

            result = _build_result(
                run_id=run_id,
                trace_id=getattr(agent, "trace_id", None),
                query=options.query,
                book=options.book,
                swarm_model=options.swarm_model,
                main_model=options.main_model,
                chunk_words=options.chunk_words,
                overlap_words=options.overlap_words,
                chunks=chunks,
                decisions=decisions,
                selected=selected,
                timings_ms={
                    "retrieval": retrieval_ms,
                    "synthesis": None,
                    "total": _elapsed_ms(started_at),
                },
                answer=None,
                status="retrieved",
            )
            checkpoint_path = await write_retrieval_checkpoint(result)
            print(f"Saved retrieval checkpoint: {checkpoint_path}", flush=True)

            if options.retrieval_only:
                result["answer"] = "Retrieval-only run; main synthesis skipped."
                agent.update(
                    output={
                        "selected_chunks": len(selected),
                        "status": "retrieved",
                        "checkpoint": str(checkpoint_path),
                    }
                )
                return result

            if options.before_main_sleep_seconds:
                print(
                    "Sleeping "
                    f"{options.before_main_sleep_seconds:g}s before main model call "
                    "to let provider rate limits reset...",
                    flush=True,
                )
                await asyncio.sleep(options.before_main_sleep_seconds)

            synthesis_started = time.perf_counter()
            answer = await synthesize_answer(
                client=client,
                query=options.query,
                selected=selected,
                model=options.main_model,
                max_context_words=options.max_context_words,
                timeout_seconds=options.main_timeout_seconds,
            )
            synthesis_ms = _elapsed_ms(synthesis_started)
            result["timings_ms"]["synthesis"] = synthesis_ms
            result["timings_ms"]["total"] = _elapsed_ms(started_at)
            result["answer"] = answer
            result["status"] = "complete"

            agent.update(
                output={
                    "selected_chunks": len(selected),
                    "answer": answer,
                    "timings_ms": result["timings_ms"],
                }
            )
            return result


async def run_synthesis_from_checkpoint(options: Any) -> dict[str, Any]:
    started_at = time.perf_counter()
    checkpoint = json.loads(Path(options.from_retrieval).read_text(encoding="utf-8"))
    query = options.query or checkpoint["query"]
    book = Path(checkpoint["book"])
    chunking = checkpoint["chunking"]
    chunks = chunk_by_words(
        load_book_text(book),
        chunking["chunk_words"],
        chunking["overlap_words"],
    )
    chunk_by_id = {chunk.id: chunk for chunk in chunks}
    decisions = [
        WorkerDecision(**decision)
        for decision in checkpoint["decisions"]
    ]
    selected = [
        (chunk_by_id[decision.chunk_id], decision)
        for decision in decisions
        if decision.chunk_id in chunk_by_id and decision.selected(True)
    ]
    selected.sort(key=lambda item: item[0].index)

    client = create_openrouter_client()
    if options.before_main_sleep_seconds:
        print(
            f"Sleeping {options.before_main_sleep_seconds:g}s before main model call...",
            flush=True,
        )
        await asyncio.sleep(options.before_main_sleep_seconds)

    synthesis_started = time.perf_counter()
    answer = await synthesize_answer(
        client=client,
        query=query,
        selected=selected,
        model=options.main_model or checkpoint["models"]["main"],
        max_context_words=options.max_context_words,
        timeout_seconds=options.main_timeout_seconds,
    )
    result = dict(checkpoint)
    result["run_id"] = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    result["query"] = query
    result["models"]["main"] = options.main_model or checkpoint["models"]["main"]
    result["timings_ms"] = dict(result.get("timings_ms", {}))
    result["timings_ms"]["synthesis"] = _elapsed_ms(synthesis_started)
    result["timings_ms"]["total"] = _elapsed_ms(started_at)
    result["answer"] = answer
    result["status"] = "complete"
    return result


async def run_swarm_retrieval(
    *,
    client: Any,
    chunks: list[Chunk],
    query: str,
    model: str,
    concurrency: int,
    progress: bool,
    debug_workers: bool,
    timeout_seconds: float,
) -> list[WorkerDecision]:
    langfuse = get_client()

    with langfuse.start_as_current_observation(
        as_type="retriever",
        name="exhaustive-swarm-retrieval",
    ) as retriever:
        started_at = time.perf_counter()
        retriever.update(
            input={
                "query": query,
                "chunk_count": len(chunks),
                "model": model,
                "concurrency": concurrency,
            },
            metadata={
                "strategy": "exhaustive_llm_scan",
                "failure_policy": "fail_open_maybe",
            },
        )

        decisions = await _map_with_concurrency(
            chunks,
            concurrency,
            lambda chunk: classify_chunk(
                client=client,
                chunk=chunk,
                query=query,
                model=model,
                debug_workers=debug_workers,
                timeout_seconds=timeout_seconds,
            ),
            progress=progress,
        )
        counts = _count_decisions(decisions)
        retriever.update(
            output={
                "counts": counts,
                "selected_chunk_ids": [
                    decision.chunk_id
                    for decision in decisions
                    if decision.decision != "irrelevant"
                ],
                "latency_ms": _elapsed_ms(started_at),
            }
        )
        return decisions


async def classify_chunk(
    *,
    client: Any,
    chunk: Chunk,
    query: str,
    model: str,
    debug_workers: bool,
    timeout_seconds: float,
) -> WorkerDecision:
    started_at = time.perf_counter()
    content = ""

    try:
        completion = await asyncio.wait_for(
            chat_completion(
                client,
                model=model,
                max_tokens=300,
                name="swarm-relevance-check",
                metadata={"stage": "retrieval", "chunk_id": chunk.id},
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are one worker in a recall-first document scan. "
                            "Return JSON only. Be biased toward recall, but stay "
                            "query-specific. A chunk is not relevant just because "
                            "it shares character names, genre, or general setting. "
                            "Choose relevant when the chunk directly answers the "
                            "query or contains concrete evidence for it. "
                            "Choose irrelevant only when the chunk clearly cannot "
                            "help. evidence_spans must be exact short quotes copied "
                            "from the chunk, and each quote must be the text that "
                            "makes the chunk relevant to this query."
                        ),
                    },
                    {
                        "role": "user",
                        "content": "\n".join(
                            [
                                f"Query: {query}",
                                "",
                                f"Chunk id: {chunk.id}",
                                f"Word range: {chunk.word_start}-{chunk.word_end}",
                                "",
                                "Chunk:",
                                '"""',
                                chunk.text,
                                '"""',
                                "",
                                "Return exactly this JSON shape:",
                                '{"decision":"relevant | irrelevant","reason":"short reason","evidence_spans":["exact quote"]}',
                                "Do not include markdown, comments, extra keys, or placeholder evidence.",
                            ]
                        ),
                    },
                ],
            ),
            timeout=timeout_seconds,
        )
        content = completion.choices[0].message.content or ""
        if debug_workers:
            print(
                f"  raw {chunk.id}: {_compact_snippet(content, 240)}",
                flush=True,
            )
        return _normalize_worker_decision(
            chunk=chunk,
            raw=parse_worker_json_like(content),
            latency_ms=_elapsed_ms(started_at),
            raw_output=content if debug_workers else None,
        )
    except Exception as error:
        if debug_workers:
            print(
                f"  worker failure {chunk.id}: {error}; raw={_compact_snippet(content, 500)}",
                flush=True,
            )
        return WorkerDecision(
            chunk_id=chunk.id,
            word_start=chunk.word_start,
            word_end=chunk.word_end,
            decision="maybe",
            reason=f"Worker failed open: {error}",
            evidence_spans=[],
            confidence=0.0,
            latency_ms=_elapsed_ms(started_at),
            error=str(error),
            raw_output=content if debug_workers else None,
        )


async def synthesize_answer(
    *,
    client: Any,
    query: str,
    selected: list[tuple[Chunk, WorkerDecision]],
    model: str,
    max_context_words: int,
    timeout_seconds: float,
) -> str:
    langfuse = get_client()

    with langfuse.start_as_current_observation(
        as_type="chain",
        name="main-agent-synthesis",
    ) as chain:
        context = build_selected_context(selected, max_context_words)
        chain.update(
            input={
                "query": query,
                "selected_chunk_count": len(selected),
                "context_word_count": _count_words(context),
                "model": model,
            }
        )

        if not selected:
            answer = "I could not find any relevant chunks in the exhaustive scan."
            chain.update(output=answer)
            return answer

        completion = await asyncio.wait_for(
            chat_completion(
                client,
                model=model,
                max_tokens=1200,
                name="main-answer-synthesis",
                metadata={"stage": "final_answer"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are the main agent in a workflow. "
                            "Answer the user's query using only the selected chunks. "
                            "Cite chunk ids in square brackets, e.g. [chunk_012]. "
                            "If the selected chunks do not support an answer, say "
                            "what is missing."
                        ),
                    },
                    {
                        "role": "user",
                        "content": "\n".join(
                            [
                                f"Query: {query}",
                                "",
                                "Selected chunks from exhaustive swarm retrieval:",
                                context,
                            ]
                        ),
                    },
                ],
            ),
            timeout=timeout_seconds,
        )
        answer = completion.choices[0].message.content or "The main model returned an empty answer."
        answer = answer.strip()
        chain.update(output=answer)
        return answer


def select_chunks(
    chunks: list[Chunk], decisions: list[WorkerDecision], include_maybe: bool
) -> list[tuple[Chunk, WorkerDecision]]:
    chunk_by_id = {chunk.id: chunk for chunk in chunks}
    rank = {"relevant": 0, "maybe": 1, "irrelevant": 2}
    selected = [
        (chunk_by_id[decision.chunk_id], decision)
        for decision in decisions
        if decision.chunk_id in chunk_by_id and decision.selected(include_maybe)
    ]
    selected.sort(key=lambda item: (rank[item[1].decision], item[0].index))
    return selected


def build_selected_context(
    selected: list[tuple[Chunk, WorkerDecision]], max_context_words: int
) -> str:
    blocks: list[str] = []
    remaining = max_context_words

    for chunk, decision in selected:
        if remaining <= 0:
            break
        words = chunk.text.split()
        clipped = " ".join(words[:remaining])
        remaining -= min(len(words), remaining)
        blocks.append(
            "\n".join(
                [
                    f"[{chunk.id}] words {chunk.word_start}-{chunk.word_end}",
                    f"decision={decision.decision}; confidence={decision.confidence if decision.confidence is not None else 'n/a'}",
                    f"reason={decision.reason}",
                    "evidence="
                    + (" | ".join(decision.evidence_spans) if decision.evidence_spans else "none"),
                    "text:",
                    clipped,
                ]
            )
        )

    return "\n\n---\n\n".join(blocks)


async def write_run_result(result: dict[str, Any], runs_dir: str | Path = "runs") -> Path:
    output_dir = Path(runs_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = _slugify(result["query"])[:60] or "query"
    timestamp = result["run_id"].replace(":", "-").replace(".", "-")
    output_path = output_dir / f"{timestamp}-{slug}.json"

    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (output_dir / "latest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return output_path


async def write_retrieval_checkpoint(result: dict[str, Any]) -> Path:
    output_dir = Path("runs").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(result["query"])[:60] or "query"
    timestamp = result["run_id"].replace(":", "-").replace(".", "-")
    output_path = output_dir / f"{timestamp}-{slug}.retrieval.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (output_dir / "latest-retrieval.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return output_path


def _build_result(
    *,
    run_id: str,
    trace_id: str | None,
    query: str,
    book: str | Path,
    swarm_model: str,
    main_model: str,
    chunk_words: int,
    overlap_words: int,
    chunks: list[Chunk],
    decisions: list[WorkerDecision],
    selected: list[tuple[Chunk, WorkerDecision]],
    timings_ms: dict[str, int | None],
    answer: str | None,
    status: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "trace_id": trace_id,
        "status": status,
        "query": query,
        "book": str(Path(book).expanduser().resolve()),
        "models": {
            "swarm": swarm_model,
            "main": main_model,
        },
        "chunking": {
            "chunk_words": chunk_words,
            "overlap_words": overlap_words,
            "chunk_count": len(chunks),
        },
        "timings_ms": timings_ms,
        "decisions": [asdict(decision) for decision in decisions],
        "selected_chunks": [
            {
                "chunk_id": chunk.id,
                "word_start": chunk.word_start,
                "word_end": chunk.word_end,
                "decision": decision.decision,
                "reason": decision.reason,
                "evidence_spans": decision.evidence_spans,
                "confidence": decision.confidence,
            }
            for chunk, decision in selected
        ],
        "answer": answer,
    }


async def _map_with_concurrency(
    items: list[Chunk],
    concurrency: int,
    mapper: Any,
    *,
    progress: bool,
) -> list[WorkerDecision]:
    queue: asyncio.Queue[tuple[int, Chunk]] = asyncio.Queue()
    for index, item in enumerate(items):
        queue.put_nowait((index, item))

    results: list[WorkerDecision | None] = [None] * len(items)
    completed = 0
    counts = {"relevant": 0, "maybe": 0, "irrelevant": 0}

    async def worker() -> None:
        nonlocal completed
        while True:
            try:
                index, item = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                decision = await mapper(item)
                results[index] = decision
                counts[decision.decision] = counts.get(decision.decision, 0) + 1
                completed += 1
                if progress:
                    print(
                        f"  scanned {completed}/{len(items)} "
                        f"(rel={counts['relevant']}, maybe={counts['maybe']}, "
                        f"irr={counts['irrelevant']})",
                        flush=True,
                    )
            finally:
                queue.task_done()

    await asyncio.gather(
        *(worker() for _ in range(max(1, min(concurrency, len(items) or 1))))
    )
    return [decision for decision in results if decision is not None]


def _normalize_worker_decision(
    *, chunk: Chunk, raw: dict[str, Any], latency_ms: int, raw_output: str | None
) -> WorkerDecision:
    decision = raw.get("decision")
    if decision not in {"relevant", "maybe", "irrelevant"}:
        decision = "maybe"

    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        reason = "No reason returned."

    evidence = raw.get("evidence_spans")
    if not isinstance(evidence, list):
        evidence = []
    evidence_spans = [
        str(span).strip()
        for span in evidence
        if (
            isinstance(span, str)
            and span.strip()
            and span.strip() != "exact quote"
            and span.strip() in chunk.text
        )
    ][:3]

    confidence = raw.get("confidence")
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = None

    if decision != "irrelevant" and not evidence_spans:
        decision = "irrelevant"
        reason = f"{reason.strip()} Downgraded: no exact evidence quote was returned."
        confidence = 0.0

    return WorkerDecision(
        chunk_id=chunk.id,
        word_start=chunk.word_start,
        word_end=chunk.word_end,
        decision=decision,
        reason=reason.strip()[:500],
        evidence_spans=evidence_spans,
        confidence=confidence,
        latency_ms=latency_ms,
        raw_output=raw_output,
    )


def _count_decisions(decisions: list[WorkerDecision]) -> dict[str, int]:
    counts = {"relevant": 0, "maybe": 0, "irrelevant": 0}
    for decision in decisions:
        counts[decision.decision] = counts.get(decision.decision, 0) + 1
    return counts


def _elapsed_ms(started_at: float) -> int:
    return round((time.perf_counter() - started_at) * 1000)


def _count_words(text: str) -> int:
    return len(text.split())


def _slugify(value: str) -> str:
    return "".join(char if char.isalnum() else "-" for char in value.lower()).strip("-")


def _has_langfuse_credentials() -> bool:
    import os

    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def _compact_snippet(value: str, limit: int) -> str:
    compact = " ".join((value or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."
