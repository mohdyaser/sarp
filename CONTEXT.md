# Recall-First Swarm RAG POC

This project is a small Python proof of concept for exhaustive, recall-first retrieval over a bounded document.

Instead of vector top-k retrieval, the book is split into overlapping word chunks. A swarm worker LLM reads every chunk and returns a JSON relevance decision. The main LLM then answers from the selected chunks only.

## Current Working Run

Use the included `alice.txt` sample book:

```bash
python3 -m swarm_rag.cli "How does Alice get into Looking-glass House?"
```

The latest good retrieval used:

```bash
python3 -m swarm_rag.cli "How does Alice get into Looking-glass House?" \
  --swarm-model google/gemma-4-26b-a4b-it:nitro \
  --concurrency 2 \
  --worker-timeout-seconds 60 \
  --retrieval-only
```

Then:

```bash
python3 -m swarm_rag.cli --from-retrieval runs/latest-retrieval.json --max-context-words 2500
```

On `alice.txt`, this scanned 35 chunks and selected 3.

## Environment

`.env` is intentionally ignored. It should contain:

```bash
OPENROUTER_API_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_BASE_URL=...
```

Install dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

Run tests:

```bash
python3 -m unittest discover -s tests
```

## Design Notes

- Default book: `alice.txt`.
- Default swarm model: `google/gemma-4-26b-a4b-it:nitro`.
- Default main model: `google/gemma-4-31b-it:free`.
- Chunking is simple word-window chunking, currently 1000 words with 150-word overlap.
- Worker decisions are evidence-gated: non-irrelevant decisions without an exact quote from the chunk are downgraded.
- Retrieval checkpoints are saved to `runs/latest-retrieval.json` so final synthesis can be retried without rescanning.
- Langfuse tracing wraps the workflow and OpenAI-compatible OpenRouter calls.

## Important Gotchas

- Do not pass Langfuse/OpenAI `name` or `metadata` fields directly into OpenRouter chat requests. That caused repeated 429/provider errors with the final model. Use surrounding Langfuse observations for names/metadata instead.
- OpenRouter free models can rate-limit. Prefer retrieval-only plus checkpointed synthesis when experimenting.
- The old JS prototype was deleted. Keep this repo Python-only unless there is a strong reason to reintroduce JS.
