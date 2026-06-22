# SARP Agent Context

SARP is the Swarm Augmented Retrieval aPproach. It is a Python package for recall-first retrieval over bounded text corpora.

Instead of vector top-k retrieval, SARP splits one or more sources into overlapping chunks. A swarm worker LLM scans every chunk and returns a JSON relevance decision with exact evidence spans. The main LLM then answers using only selected chunks.

## Current Package Shape

- Package: `sarp`
- Backward-compatible legacy package: `swarm_rag`
- CLI entry point after install: `sarp`
- Main implementation: `sarp/core.py`
- CLI wrapper: `sarp/cli.py`
- README image: `assets/sarp-banner.png` with the Arabic word `سرب`
- Logo crop: `assets/sarp-logo.png`
- Original pre-Arabic banner backup: `assets/sarp-banner-original.png`
- Package metadata: `pyproject.toml`

The public API exports:

- `SarpConfig`
- `Sarp`
- `ask`
- `ask_async`
- `chunk_text`
- `read_text`
- `save_result`

## Common Commands

Install locally:

```bash
python3 -m pip install -e .
```

Run the CLI:

```bash
sarp "How does Alice get into Looking-glass House?" --book alice.txt
```

Run over multiple files:

```bash
sarp "Which files mention doors or thresholds?" --files alice.txt pan.txt romeo.txt
```

Run retrieval only:

```bash
sarp "How does Alice get into Looking-glass House?" --book alice.txt --concurrency 2 --retrieval-only
```

Run final synthesis from a checkpoint:

```bash
sarp --from-retrieval runs/latest-retrieval.json
```

Legacy command still works:

```bash
python3 -m swarm_rag.cli "How does Alice get into Looking-glass House?"
```

Run tests:

```bash
python3 -m unittest discover -s tests
```

Build a wheel:

```bash
python3 -m pip wheel . --no-deps --no-build-isolation -w dist
```

## Environment

`.env` is intentionally ignored. It can contain:

```bash
OPENROUTER_API_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_BASE_URL=...
```

SARP also accepts `SARP_*` environment variables for CLI defaults, including:

- `SARP_BOOK`
- `SARP_FILES`
- `SARP_SWARM_MODEL`
- `SARP_MAIN_MODEL`
- `SARP_CONCURRENCY`
- `SARP_CHUNK_WORDS`
- `SARP_OVERLAP_WORDS`
- `SARP_MAX_CONTEXT_WORDS`
- `SARP_RUNS_DIR`

## Defaults

- Default book for CLI demos: `alice.txt`
- Multi-file CLI: `--files file1.txt file2.txt`, which overrides `--book`
- Multi-file API: `Sarp.ask_files(...)` or `ask(..., paths=[...])`
- Default swarm model: `google/gemma-4-26b-a4b-it:nitro`
- Default main model: `google/gemma-4-31b-it:free`
- Chunking: 1000 words with 150-word overlap
- Worker decisions are evidence-gated: a relevant decision without an exact chunk quote is downgraded to irrelevant.
- Langfuse tracing wraps the workflow when Langfuse credentials are present.

## Known Gotchas

- OpenRouter free models can rate-limit. Prefer retrieval-only plus checkpointed synthesis while experimenting.
- Do not log API keys. `SarpResult.to_dict()` stores public config only.
- Keep `pan.txt` and `romeo.txt` alone unless the user asks; they appear to be user-added sample data.
- Avoid reintroducing JS. The project is now Python package first.
