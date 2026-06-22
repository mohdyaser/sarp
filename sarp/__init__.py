"""SARP: Swarm Augmented Retrieval aPproach."""

from .core import (
    DEFAULT_MAIN_MODEL,
    DEFAULT_SWARM_MODEL,
    Chunk,
    Decision,
    Sarp,
    SarpConfig,
    SarpResult,
    ask,
    ask_async,
    chunk_sources,
    chunk_text,
    parse_json,
    read_text,
    save_result,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MAIN_MODEL",
    "DEFAULT_SWARM_MODEL",
    "Chunk",
    "Decision",
    "Sarp",
    "SarpConfig",
    "SarpResult",
    "ask",
    "ask_async",
    "chunk_sources",
    "chunk_text",
    "parse_json",
    "read_text",
    "save_result",
]
