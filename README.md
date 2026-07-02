<p align="center">
  <img src="assets/sarp-banner.png" alt="SARP banner with Arabic سرب logo mark, swarm workers scanning chunks, and selected evidence flowing to a main agent">
</p>

# SARP

**SARP** is the **Swarm Augmented Retrieval aPproach**: a recall-first retrieval pattern where many small LLM workers scan document chunks exhaustively, then a main LLM answers from the chunks that workers marked relevant.

SARP succeeds where RAG fails. RAG depends on Top-k chunks, meaning that for scattered information and cross-document details, vital context can be lost. Additionally, RAG struggles with contradicting sources that are semantically similar but logically opposing. Finally, RAG often fails in non-semantic use cases, such as exact-match keyword or ID lookups.

Traditional RAG usually asks an index for the top-k chunks. SARP asks every chunk, "Do you directly help answer this query?" That makes it useful when missing a low-ranked chunk is more expensive than spending extra latency and tokens.


## How It Works

```text
query -> overlapping chunks -> swarm worker per chunk -> selected evidence -> main agent -> final answer
```

1. Split the source text into overlapping word chunks.
2. Send each chunk to a swarm worker model with the user query.
3. Require every worker to return JSON with a relevance decision and exact evidence quotes.
4. Downgrade "relevant" decisions that do not include exact quoted evidence from the chunk.
5. Send only selected chunks to the main model for the final answer.

## Install

From this repo:

```bash
python3 -m pip install -e .
```

Or install dependencies only:

```bash
python3 -m pip install -r requirements.txt
```

SARP uses OpenRouter's OpenAI-compatible API by default.

```bash
export OPENROUTER_API_KEY="..."
```

## Python Quickstart

Synchronous use:

```python
from sarp import SarpConfig, ask

result = ask(
    "How does Alice get into Looking-glass House?",
    path="alice.txt",
    config=SarpConfig(
        swarm_model="google/gemma-4-26b-a4b-it:nitro",
        main_model="google/gemma-4-31b-it:free",
        concurrency=4,
    ),
)

print(result.answer)
print([chunk.chunk_id for chunk in result.selected_chunks])
```

Multiple files:

```python
from sarp import SarpConfig, ask

result = ask(
    "what are all conversations starters between romeo and juliet",
    paths=["alice.txt", "pan.txt", "romeo.txt"],
    config=SarpConfig(concurrency=6),
)

for chunk in result.selected_chunks:
    print(chunk.source, chunk.chunk_id, chunk.evidence_spans)
```

Async use:

```python
from sarp import Sarp, SarpConfig

engine = Sarp(SarpConfig(chunk_words=1000, overlap_words=150))
result = await engine.ask_files("give me all conversations between alice and the queen", ["alice.txt", "pan.txt"])
```

Custom agent instructions:

```python
from sarp import SarpConfig

config = SarpConfig(
    worker_system_prompt="Return relevant only when this chunk contains direct evidence.",
    main_system_prompt="Answer tersely and cite chunk ids in square brackets.",
)
```

## Configuration

| Setting | Default | Purpose |
| --- | --- | --- |
| `swarm_model` | `google/gemma-4-26b-a4b-it:nitro` | Model used by each chunk-scanning worker. |
| `main_model` | `google/gemma-4-31b-it:free` | Model used to synthesize the final answer. |
| `api_key` | `OPENROUTER_API_KEY` or `SARP_API_KEY` | API key for the OpenAI-compatible provider. |
| `base_url` | `https://openrouter.ai/api/v1` | Provider base URL. |
| `chunk_words` | `1000` | Words per chunk. |
| `overlap_words` | `150` | Word overlap between adjacent chunks. |
| `concurrency` | `4` | Number of worker calls in flight. |
| `max_context_words` | `2500` | Maximum selected context sent to the main model. |
| `worker_system_prompt` | Built in | Swarm relevance policy. |
| `main_system_prompt` | Built in | Final-answer policy. |
| `trace` | `True` | Enables Langfuse tracing when credentials exist. |

Most CLI flags also have `SARP_*` environment variable equivalents, for example `SARP_FILES`, `SARP_SWARM_MODEL`, `SARP_MAIN_MODEL`, `SARP_CONCURRENCY`, and `SARP_RUNS_DIR`. `SARP_FILES` uses your OS path separator.

