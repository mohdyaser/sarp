from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from langfuse import get_client

load_dotenv()

from .core import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_MAIN_MODEL,
    DEFAULT_SWARM_MODEL,
    Sarp,
    SarpConfig,
    SarpResult,
    chunk_sources,
    decisions_from_dicts,
    read_text,
    save_result,
)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    try:
        result = asyncio.run(run(args))
        path = save_outputs(result, args.runs_dir)
        print("\nAnswer:\n")
        print(result.answer)
        print(f"\nSaved run: {path}")
        if result.trace_id:
            print(f"Trace id: {result.trace_id}")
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


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sarp",
        description="SARP: exhaustive swarm retrieval over local text.",
    )
    parser.add_argument("query", nargs="*", help="Question to ask over the source text.")
    parser.add_argument("--book", default=os.getenv("SARP_BOOK"), type=Path, help="Single source file. Defaults to alice.txt.")
    parser.add_argument("--files", default=_env_paths("SARP_FILES"), nargs="+", type=Path, help="One or more source files. Overrides --book.")
    parser.add_argument("--chunk-words", default=_env_int("SARP_CHUNK_WORDS", 1000), type=int)
    parser.add_argument("--overlap-words", default=_env_int("SARP_OVERLAP_WORDS", 150), type=int)
    parser.add_argument("--concurrency", default=_env_int("SARP_CONCURRENCY", 4), type=int)
    parser.add_argument("--max-context-words", default=_env_int("SARP_MAX_CONTEXT_WORDS", 2500), type=int)
    parser.add_argument("--worker-max-tokens", default=_env_int("SARP_WORKER_MAX_TOKENS", 300), type=int)
    parser.add_argument("--main-max-tokens", default=_env_int("SARP_MAIN_MAX_TOKENS", 700), type=int)
    parser.add_argument("--max-retries", default=_env_int("SARP_MAX_RETRIES", 4), type=int)
    parser.add_argument("--retry-backoff-seconds", default=float(os.getenv("SARP_RETRY_BACKOFF_SECONDS", "10")))
    parser.add_argument("--swarm-model", default=os.getenv("SARP_SWARM_MODEL", DEFAULT_SWARM_MODEL))
    parser.add_argument("--main-model", default=os.getenv("SARP_MAIN_MODEL", DEFAULT_MAIN_MODEL))
    parser.add_argument("--api-key", default=os.getenv("SARP_API_KEY"))
    parser.add_argument("--base-url", default=os.getenv("SARP_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--runs-dir", default=Path(os.getenv("SARP_RUNS_DIR", "runs")), type=Path)
    parser.add_argument("--from-retrieval", type=Path, help="Synthesize from a saved retrieval checkpoint.")
    parser.add_argument("--retrieval-only", action="store_true", help="Scan chunks and skip final synthesis.")
    parser.add_argument("--debug-workers", action="store_true", help="Print raw worker snippets.")
    parser.add_argument("--no-trace", action="store_true", help="Disable Langfuse tracing.")
    args = parser.parse_args(argv)
    args.query = " ".join(args.query).strip()
    if not args.query and not args.from_retrieval:
        parser.error("query is required")
    if min(args.chunk_words, args.concurrency, args.max_context_words) <= 0:
        parser.error("--chunk-words, --concurrency, and --max-context-words must be positive")
    if args.overlap_words < 0 or args.overlap_words >= args.chunk_words:
        parser.error("--overlap-words must be smaller than --chunk-words")
    return args


async def run(args: argparse.Namespace) -> SarpResult:
    config = config_from_args(args)
    engine = Sarp(config)
    if args.from_retrieval:
        checkpoint = json.loads(args.from_retrieval.read_text(encoding="utf-8"))
        query = args.query or checkpoint["query"]
        sources = checkpoint.get("sources") or [checkpoint["source"]]
        saved_config = checkpoint.get("config", {})
        chunks = chunk_sources(
            [(source, read_text(source)) for source in sources],
            saved_config.get("chunk_words", config.chunk_words),
            saved_config.get("overlap_words", config.overlap_words),
        )
        decisions = decisions_from_dicts(checkpoint["decisions"])
        selected = [decision for decision in decisions if decision.decision == "relevant"]
        answer = await engine.synthesize(query, chunks, selected)
        return SarpResult(
            run_id=_now_id(),
            trace_id=checkpoint.get("trace_id"),
            status="complete",
            query=query,
            source=sources[0] if len(sources) == 1 else f"{len(sources)} sources",
            sources=sources,
            config=engine.public_config(),
            timings_ms=dict(checkpoint.get("timings_ms", {})),
            decisions=decisions,
            selected_chunks=selected,
            answer=answer,
        )
    return await engine.ask_files(
        args.query,
        source_paths(args),
        retrieval_only=args.retrieval_only,
        progress=lambda message: print(message, flush=True),
        debug_workers=args.debug_workers,
    )


def config_from_args(args: argparse.Namespace) -> SarpConfig:
    return SarpConfig(
        swarm_model=args.swarm_model,
        main_model=args.main_model,
        api_key=args.api_key,
        base_url=args.base_url,
        chunk_words=args.chunk_words,
        overlap_words=args.overlap_words,
        concurrency=args.concurrency,
        max_context_words=args.max_context_words,
        worker_max_tokens=args.worker_max_tokens,
        main_max_tokens=args.main_max_tokens,
        max_retries=args.max_retries,
        retry_backoff_seconds=args.retry_backoff_seconds,
        trace=not args.no_trace,
    )


def save_outputs(result: SarpResult, runs_dir: Path) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(char if char.isalnum() else "-" for char in result.query.lower()).strip("-")[:60] or "query"
    stamp = result.run_id.replace(":", "-").replace(".", "-")
    path = runs_dir / f"{stamp}-{slug}.json"
    save_result(result, path)
    save_result(result, runs_dir / "latest.json")
    if result.status == "retrieved":
        save_result(result, runs_dir / "latest-retrieval.json")
    return path


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_paths(name: str) -> list[Path] | None:
    value = os.getenv(name)
    return [Path(path) for path in value.split(os.pathsep) if path] if value else None


def source_paths(args: argparse.Namespace) -> list[Path]:
    return args.files or [args.book or Path("alice.txt")]


def _now_id() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
