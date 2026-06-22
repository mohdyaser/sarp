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

Langfuse tracing is optional. If these are present, SARP records a workflow trace and instrumented OpenAI-compatible model calls:

```bash
export LANGFUSE_PUBLIC_KEY="..."
export LANGFUSE_SECRET_KEY="..."
export LANGFUSE_BASE_URL="https://cloud.langfuse.com"
```

## CLI Quickstart

```bash
sarp "How does Alice get into Looking-glass House?" --book alice.txt
```

Scan multiple files in one query:

```bash
sarp "Which passages mention a strange doorway?" --files alice.txt pan.txt romeo.txt
```

Use a separate retrieval checkpoint when rate limits are tight:

```bash
sarp "How does Alice get into Looking-glass House?" \
  --book alice.txt \
  --swarm-model google/gemma-4-26b-a4b-it:nitro \
  --main-model google/gemma-4-31b-it:free \
  --concurrency 2 \
  --retrieval-only

sarp --from-retrieval runs/latest-retrieval.json
```

The legacy prototype command still works:

```bash
python3 -m swarm_rag.cli "How does Alice get into Looking-glass House?"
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
    "Which files contain evidence about doors or thresholds?",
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
result = await engine.ask_files("What is the key evidence?", ["alice.txt", "pan.txt"])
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

## Performance Compared To RAG

SARP is not a free lunch. It buys recall by spending more inference.

| Dimension | SARP | Typical vector RAG |
| --- | --- | --- |
| Retrieval cost | Per-query cost grows with every chunk: roughly `N * worker_call + final_answer_call`. No embedding index is required. | Indexing has an upfront embedding cost. Per-query retrieval is cheap, then the main model sees only top-k chunks. |
| Speed | Roughly `ceil(N / concurrency) * worker_latency + main_latency`. More concurrency helps until provider rate limits dominate. | Usually much faster: vector lookup is milliseconds, optional reranking adds latency, then one main-model call. |
| Recall | Every chunk is assessed, so recall is not capped by top-k ranking. Recall is still bounded by worker model quality and prompt strictness. | Recall is capped by embedding quality, chunking, top-k, filters, and any reranker. A low-ranked chunk can disappear completely. |
| Accuracy | Can improve answers when the important evidence would not rank high in vector search. Can degrade if workers mark too many weak chunks relevant. | Strong when semantic similarity aligns with the question. Can hallucinate or miss details when retrieval drops the decisive chunk. |
| Best fit | Bounded corpora, audits, books, policies, legal-style review, high-recall research passes. | Large corpora, user-facing low latency, repeated queries, high throughput production search. |

Useful cost formula:

```text
SARP query cost ~= chunks * worker_input_tokens + chunks * worker_output_tokens + selected_context_tokens + final_answer_tokens
RAG query cost  ~= query_embedding + vector_lookup + top_k_context_tokens + final_answer_tokens
```

Current POC smoke run on `alice.txt`: 35 chunks scanned, 3 selected for the question "How does Alice get into Looking-glass House?" This is a functional smoke result, not a general benchmark. A fair benchmark should compare SARP against a vector RAG baseline on the same corpus, questions, answer rubric, and model budget.

## Output

Runs are saved as JSON under `runs/` by default:

```text
runs/latest.json
runs/latest-retrieval.json
runs/<timestamp>-<query>.json
```

The JSON includes the answer, source list, selected chunks, worker decisions, timing data, public config, and trace id when Langfuse tracing is active. API keys are not written to run files.

## Limitations

- SARP is alpha software and intentionally simple.
- Worker calls can be expensive on long corpora.
- Provider rate limits matter. Lower `concurrency` or use `--retrieval-only` checkpoints when testing free models.
- Exact evidence gating improves precision but may reject useful paraphrased worker judgments.
- The default chunker is word-window based. Swap it when your corpus needs structure-aware chunking.

## Development

```bash
python3 -m unittest discover -s tests
python3 -m py_compile sarp/core.py sarp/cli.py
```

Build a local wheel:

```bash
python3 -m pip wheel . --no-deps --no-build-isolation -w dist
```
