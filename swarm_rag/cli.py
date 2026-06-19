from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(".env"))

from langfuse import get_client  # noqa: E402

from .workflow import DEFAULT_MAIN_MODEL, DEFAULT_SWARM_MODEL, run_workflow, write_run_result  # noqa: E402


@dataclass(frozen=True)
class Options:
    query: str
    book: Path
    chunk_words: int
    overlap_words: int
    concurrency: int
    max_context_words: int
    swarm_model: str
    main_model: str
    include_maybe: bool
    limit_chunks: int | None
    quiet: bool
    debug_workers: bool
    worker_timeout_seconds: float
    main_timeout_seconds: float
    before_main_sleep_seconds: float
    retrieval_only: bool
    from_retrieval: Path | None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    try:
        if args.from_retrieval:
            from .workflow import run_synthesis_from_checkpoint

            result = asyncio.run(run_synthesis_from_checkpoint(args))
        else:
            result = asyncio.run(run_workflow(args))
        output_path = asyncio.run(write_run_result(result))

        print("\nAnswer:\n")
        print(result["answer"])
        print(f"\nSaved run: {output_path}")
        if result.get("trace_id"):
            print(f"Trace id: {result['trace_id']}")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        try:
            get_client().flush()
        except Exception as error:
            print(f"Langfuse flush warning: {error}", file=sys.stderr)


def parse_args(argv: list[str]) -> Options:
    parser = argparse.ArgumentParser(
        description="Recall-first swarm retrieval over a local book."
    )
    parser.add_argument("query", nargs="*", help="Question to ask over the book.")
    parser.add_argument("--book", default="alice.txt", type=Path)
    parser.add_argument(
        "--chunk-words", default=int(os.getenv("CHUNK_WORDS", "1000")), type=int
    )
    parser.add_argument(
        "--overlap-words", default=int(os.getenv("OVERLAP_WORDS", "150")), type=int
    )
    parser.add_argument(
        "--concurrency", default=int(os.getenv("SWARM_CONCURRENCY", "8")), type=int
    )
    parser.add_argument(
        "--max-context-words",
        default=int(os.getenv("MAX_CONTEXT_WORDS", "12000")),
        type=int,
    )
    parser.add_argument("--swarm-model", default=os.getenv("SWARM_MODEL", DEFAULT_SWARM_MODEL))
    parser.add_argument("--main-model", default=os.getenv("MAIN_MODEL", DEFAULT_MAIN_MODEL))
    parser.add_argument("--only-relevant", action="store_true")
    parser.add_argument("--limit-chunks", type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run only the swarm retrieval stage and save a checkpoint.",
    )
    parser.add_argument(
        "--from-retrieval",
        type=Path,
        help="Run only final synthesis from a saved retrieval checkpoint.",
    )
    parser.add_argument(
        "--worker-timeout-seconds",
        default=float(os.getenv("WORKER_TIMEOUT_SECONDS", "45")),
        type=float,
    )
    parser.add_argument(
        "--main-timeout-seconds",
        default=float(os.getenv("MAIN_TIMEOUT_SECONDS", "120")),
        type=float,
    )
    parser.add_argument(
        "--before-main-sleep-seconds",
        default=float(os.getenv("BEFORE_MAIN_SLEEP_SECONDS", "0")),
        type=float,
        help="Pause after retrieval before the main model call; useful for free-tier rate windows.",
    )
    parser.add_argument(
        "--debug-workers",
        action="store_true",
        help="Print raw worker output snippets for JSON/debug failures.",
    )

    namespace = parser.parse_args(argv)
    query = " ".join(namespace.query).strip()
    if not query and namespace.from_retrieval is None:
        parser.error("query is required")
    if namespace.chunk_words <= 0:
        parser.error("--chunk-words must be positive")
    if namespace.overlap_words < 0:
        parser.error("--overlap-words must be non-negative")
    if namespace.overlap_words >= namespace.chunk_words:
        parser.error("--overlap-words must be smaller than --chunk-words")
    if namespace.concurrency <= 0:
        parser.error("--concurrency must be positive")
    if namespace.max_context_words <= 0:
        parser.error("--max-context-words must be positive")
    if namespace.limit_chunks is not None and namespace.limit_chunks <= 0:
        parser.error("--limit-chunks must be positive")
    if namespace.worker_timeout_seconds <= 0:
        parser.error("--worker-timeout-seconds must be positive")
    if namespace.main_timeout_seconds <= 0:
        parser.error("--main-timeout-seconds must be positive")
    if namespace.before_main_sleep_seconds < 0:
        parser.error("--before-main-sleep-seconds must be non-negative")

    return Options(
        query=query,
        book=namespace.book,
        chunk_words=namespace.chunk_words,
        overlap_words=namespace.overlap_words,
        concurrency=namespace.concurrency,
        max_context_words=namespace.max_context_words,
        swarm_model=namespace.swarm_model,
        main_model=namespace.main_model,
        include_maybe=not namespace.only_relevant,
        limit_chunks=namespace.limit_chunks,
        quiet=namespace.quiet,
        debug_workers=namespace.debug_workers,
        worker_timeout_seconds=namespace.worker_timeout_seconds,
        main_timeout_seconds=namespace.main_timeout_seconds,
        before_main_sleep_seconds=namespace.before_main_sleep_seconds,
        retrieval_only=namespace.retrieval_only,
        from_retrieval=namespace.from_retrieval,
    )


if __name__ == "__main__":
    raise SystemExit(main())
