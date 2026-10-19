# PDF Reader Agent — Interview Prep Guide

A local RAG (Retrieval-Augmented Generation) chatbot that **natively ingests PDF, Markdown, and Text files** and answers questions about them with citations — powered by
free-tier LLMs via OpenRouter and fully local embeddings. Features both a **rich CLI** and a **Streamlit web UI**.

---

## Table of Contents

1. [Elevator Pitch](#1-elevator-pitch)
2. [The Problem & Why RAG](#2-the-problem--why-rag)
3. [High-Level Architecture](#3-high-level-architecture)
4. [Tech Stack & Justification of Every Choice](#4-tech-stack--justification)
5. [Component Deep Dive](#5-component-deep-dive)
   - 5.1 `config.py`
   - 5.2 `ingest.py`
   - 5.3 `retriever.py`
   - 5.4 `llm.py`
   - 5.5 `agent.py`
   - 5.6 `cli.py`
6. [End-to-End Data Flow Walkthrough](#6-end-to-end-data-flow)
7. [Design Decisions & Trade-offs](#7-design-decisions--trade-offs)
8. [Core Concepts You Must Know Cold](#8-core-concepts)
9. [Bugs & Challenges Faced During the Build (Interview Stories)](#9-bugs--challenges)
10. [Limitations & Roadmap (V2)](#10-limitations--roadmap)
11. [Likely Interview Questions + Strong Answers](#11-interview-qa)
12. [Live Demo Script](#12-demo-script)

---

## 1. Elevator Pitch

> "I built a document Q&A agent using a RAG pipeline. You feed it markdown notes
> converted from a paper; it splits the document at heading boundaries into
> semantically meaningful chunks, embeds them locally with a small ONNX model into
> a persistent ChromaDB vector store, and on each question retrieves the top-k most
> similar chunks via approximate nearest-neighbor search, packs them into a
> grounded prompt, and streams a cited answer from a free-tier OpenRouter model.
> Retrieval is 100% local and free; only ~1k tokens per question hit the LLM."

One sentence version: **"It's retrieval-augmented generation over personal
documents with local embeddings, a persistent vector store, streaming CLI UX,
and automatic model failover."**

---

## 2. The Problem & Why RAG

**Problem:** "I'm reading a paper/PDF and want to ask questions about *it*, not
the general internet. LLMs don't know my document, and pasting a whole document
into every prompt wastes tokens and may exceed context limits."

**Three possible approaches and why RAG won:**

| Approach | How it works | Why not / why yes |
|---|---|---|
| **Fine-tuning** | Train model weights on the doc | Absurd for one doc: expensive, slow, catastrophic-forgetting risk, needs retraining per doc, still can hallucinate |
| **Long context stuffing** | Paste entire doc into every prompt | Simple but: pays full token cost *every question* (13 KB ≈ 3.5k tokens), free-tier models often have small contexts, quality degrades ("lost in the middle" problem), no citations |
| **RAG ✅** | Embed doc once; retrieve only relevant slices per question | Pay once at ingestion (~free), then ~800–1200 tokens per question, naturally produces citations, scales to any doc size |

**Key insight to articulate:** RAG converts an unbounded input problem into a
fixed-size retrieval problem. Cost per query is constant regardless of library size.

---

## 3. High-Level Architecture

```
                         INGESTION (once per document)
┌──────────────┐   ┌───────────────────┐   ┌─────────────────────────┐
│  PDF/MD/TXT  │──▶│ parse_pdf_         │──▶│ _split_text()           │
│  file        │   │ sections() /       │   │ 1200 chars, 150 overlap │
└──────────────┘   │ parse_markdown_    │   └───────────┬─────────────┘
                   │ sections()         │                │
                   └───────────────────┘                ▼
                                                         ▼
                               ┌──────────────────────────────────────┐
                               │ ChromaDB PersistentClient            │
                               │  • default EF = ONNX MiniLM-L6-v2    │
                               │  • 384-dim embeddings, local CPU     │
                               │  • HNSW index, persisted to disk     │
                               │  • metadata: source/heading/index    │
                               └──────────────────┬───────────────────┘
                                                  │
                         QUERY TIME (per question)│
                                                  ▼
  user question ──▶ embed query ──▶ ANN top-k=5 ──▶ numbered excerpts [1..5]
                                                         │
         ┌───────────────────────────────────────────────┘
         ▼
  system prompt (grounding rules) + last-12 history + context block
         │
         ▼
  OpenRouter chat.completions (stream=True)
    primary: gemma-4-31b:free → fallbacks: gpt-oss-20b → nemotron → glm-5.2
         │
         ▼
  token generator ──▶ Rich Live(Markdown()) rendered live in terminal
         │                                         │
         ▼                                         ▼
  CLI: cited answer + [n] citations          Web UI: Streamlit chat with
  /sources re-shows raw excerpts               expandable source panels
```

Two distinct phases — say this explicitly in interviews:

1. **Ingestion phase** (expensive-ish, done once): parse → chunk → embed → persist
2. **Query phase** (cheap, done per question): embed query → search → prompt → stream

---

## 4. Tech Stack & Justification

Every choice here has a *reason*. Interviewers care about the why.

| Choice | What | Why this over alternatives |
|---|---|---|
| **Python 3.12 + venv** | Runtime | De-facto language of the ML/AI ecosystem; venv isolates deps reproducibly |
| **ChromaDB 1.5.9** | Vector store | Embedded (in-process, zero infra — no Docker/server like Qdrant/Milvus/Weaviate), persistent to disk by default, has built-in default embedding function, perfect for single-user local apps |
| **ONNX MiniLM-L6-v2** (Chroma default EF) | Embeddings, 384-dim | Runs on CPU via onnxruntime, ~90 MB download once, zero API cost, decent quality. Alternative considered: OpenAI embeddings (better quality but costs tokens + network dependency); sentence-transformers (needs PyTorch, ~2 GB install) |
| **OpenRouter** | LLM gateway | One OpenAI-compatible API for dozens of providers; has genuinely free models (`:free` suffix) |
| **openai SDK (v1.x)** | API client | OpenRouter is OpenAI-compatible — just swap `base_url`; get retries/streaming types free |
| **Rich** | Terminal rendering | Live-updating Markdown panels, spinners, syntax coloring |
| **prompt_toolkit** | Input UX | Arrow-key history persisted to file, proper Windows terminal handling |
| **python-dotenv** | Secrets | `.env` file, gitignored, keeps keys out of source control |
| **PyMuPDF (fitz)** | PDF parsing | Native PDF text extraction with font/style metadata for heading detection; faster and more reliable than pdfplumber; no external dependencies |
| **Streamlit** | Web UI | Rapid prototyping of data apps; built-in chat components, file upload, session state; zero frontend code required |

**Streaming choice:** server-sent events (SSE) under the hood; consumed as a
Python **generator** so UI updates per-token instead of blocking for full response.
Perceived latency drops from ~5–10 s (full answer) to <1 s (first token).

---

## 5. Component Deep Dive

### 5.1 `config.py` — single source of truth

```python
BASE_DIR = Path(__file__).resolve().parent.parent   # project root, CWD-independent
DOCS_DIR / DB_DIR ... .mkdir(parents=True, exist_ok=True)   # self-healing dirs
MODEL_NAME = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
CHUNK_SIZE, CHUNK_OVERLAP = 1200, 150
TOP_K, HISTORY_MESSAGES = 5, 12
assert CHUNK_SIZE > CHUNK_OVERLAP   # fail fast at import, not at runtime
```

Talking points:
- **All tunables in one place**, env-overridable → 12-factor style config.
- `Path(__file__)` anchoring means the app works from any working directory.
- Directories created on import — idempotent bootstrap.
- The `assert` encodes a real invariant: overlap only makes sense if smaller than
  the window (the sliding step is `size - overlap`, which must be > 0).

### 5.2 `ingest.py` — the document pipeline

This is where most of the retrieval-quality engineering lives.

**(a) Heading-aware sectioning** (`parse_markdown_sections`):

```python
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
```

- Walks lines; on a heading it *flushes* the current buffer as a finished section.
- Maintains a **path stack**: `# A`, `## B`, `### C` → heading path `"A > B > C"`,
  using the slice trick `path[:level-1] + [title]` — a level-2 heading after a
  level-3 correctly pops back up the hierarchy.
- Sections carry their heading path as metadata → every chunk is *self-describing*
  even when retrieved out of order. This is what powers `/sources` titles.

**Why semantic boundaries matter:** cutting text every N characters blindly can
slice a sentence in half and orphan its meaning. Headings are natural topic
boundaries the author already made for us — we exploit document structure instead
of fighting it.

**(b) Overlap splitting** (`_split_text`) for oversized sections:

```python
end = min(start + size, n)
if end < n:                       # try to land on a paragraph/newline break
    cut = text.rfind("\n\n", start, end)
    if cut == -1 or cut <= start + size // 2:
        cut = text.rfind("\n", start, end)
    if cut != -1 and cut > start + size // 2:
        end = cut                 # don't cut mid-thought unless unavoidable
start = max(end - overlap, start + 1)   # slide back 150 chars, never stall
```

- Sliding window of 1200 chars stepping back 150 → consecutive chunks share
  context, so an idea spanning a boundary survives in at least one chunk intact.
- `max(end - overlap, start + 1)` guarantees forward progress → **no infinite loop**
  (classic bug when overlap ≥ size).
- Prefers `\n\n` breaks, falls back to `\n`, only hard-cuts mid-sentence if a
  paragraph exceeds the whole window (e.g., a wall of text).
- The `size // 2` guard prevents degenerate tiny chunks.

**(c) Idempotent ingestion** — re-loading the same file never duplicates:

```python
existing = collection.get(where={"source": source})
if existing["ids"]:
    collection.delete(ids=existing["ids"])
...
collection.upsert(ids=[f"{source}::{i}", ...], ...)
```

- Deterministic IDs (`filename::global_index`) + delete-before-insert + upsert =
  **load twice, store once**. State convergence matters in any storage system.

**(d) Batched writes:** chunks are upserted in batches of 50 — fewer round-trips
into the embedding function and the HNSW index.

Real numbers from testing: the 13 KB aging-faces notes → **40 chunks**;
demo handbook → 8 chunks; total store 48.

**(e) Native PDF parsing** (`parse_pdf_sections`):

```python
def parse_pdf_sections(pdf_path: Path) -> list[tuple[str, str]]:
    doc = fitz.open(pdf_path)
    # Extract text blocks with font metadata (size, bold, font name)
    blocks = page.get_text("dict")["blocks"]
    # Heuristic: larger font + bold = heading
    # Level by font size: >20 = H1, >17 = H2, else H3
```

- Uses **PyMuPDF (fitz)** to extract structured text with font metadata (`get_text("dict")`)
- **Heading detection via typography**: larger font size + bold weight = likely heading
- Three heading levels inferred from font size thresholds (configurable)
- Produces same `(heading_path, content)` format as markdown parser → **unified chunking pipeline**
- Preserves page order; inserts blank lines between pages as paragraph breaks
- No external OCR needed for text-based PDFs (scanned docs would need Tesseract — roadmap item)

**Why not pdfplumber/pdfminer?** PyMuPDF is faster (C++ backend via MuPDF), handles complex layouts better, and exposes font metadata directly — critical for our heuristic heading detection.

### 5.3 `retriever.py` — search layer

```python
res = self._collection.query(query_texts=[query], n_results=k, where=where)
```

- Thin wrapper over ChromaDB; the interesting parts:
  - `total_chunks == 0` guard → returns `[]` instead of crashing Chroma with
    `n_results=0`.
  - `where={"source": ...}` → ChromaDB **metadata filtering** (exact-match pre-filter),
    ready for multi-document scoping.
  - Returns rich dicts: `{id, text, source, heading, distance}` — the agent layer
    shouldn't know ChromaDB's response shape.
  - `all_chunks_sorted(source)` orders by `chunk_index` → used by `/summary` to
    reconstruct the document in original order (vector search deliberately does
    NOT preserve reading order).
- **Distance metric note (good nuance!):** Chroma's default space is **L2** on
  unnormalized MiniLM embeddings (we observed distances ~0.76–1.68; lower =
  more similar). Switching to cosine similarity is a one-liner
  (`metadata={"hnsw:space": "cosine"}`) and is on the roadmap — for ranking
  purposes the ordering is nearly identical; cosine just normalizes for length.

**Under the hood (know this):** Chroma uses **HNSW** (Hierarchical Navigable Small
World) — a graph-based **approximate nearest neighbor (ANN)** index. Exact kNN is
O(n·d) per query; HNSW trades a little recall for O(log n)-ish search, which is
why vector search stays fast at millions of vectors.

### 5.4 `llm.py` — provider client with automatic failover

```python
FALLBACK_MODELS = ["openai/gpt-oss-20b:free", "nvidia/nemotron-3-super-120b-a12b:free", "z-ai/glm-5.2:free"]
_RETRYABLE = ("rate limited", "rate_limit", "429", "404", "unavailable")
```

Loop over `[MODEL_NAME] + FALLBACK_MODELS`:

```python
for model in candidates:
    emitted = False                    # MUST be set BEFORE try — bug story below
    try:
        stream = client.chat.completions.create(model=model, ..., stream=True)
        for event in stream:
            if delta.content: emitted = True; yield delta.content
        return                          # success → stop
    except Exception as exc:
        if not emitted and any(m in str(exc).lower() for m in _RETRYABLE):
            continue                    # transparently try next model
        raise                           # non-retryable or mid-stream failure
raise last_error
```

Design points to call out:

- **Why fallback exists:** during live testing the primary `llama-3.3-70b:free`
  returned **404 "unavailable for free"** (model retired), and gemma returned
  **429** because `:free` models share one upstream provider pool across ALL
  OpenRouter users globally. Free tiers *will* fail transiently — resilience is
  not optional, it's the core requirement of building on free infrastructure.
- **`max_retries=0`:** we disable SDK-level retries because *we* implement a
  smarter retry (different model, not same model again).
- **The `emitted` flag:** if tokens were ALREADY streamed to the user and *then*
  the stream died, falling back would duplicate partial output — so mid-stream
  failures propagate instead of retrying. Fail-fast vs. fail-over distinction.
- **String-matching on error text** is pragmatic but fragile; production would
  match on structured `error.code`. Honest trade-off to mention.
- Streaming = SSE; the function is a **generator**, so the caller controls the loop
  (pull-based) — clean composition with the Rich UI and easy to unit-test.

### 5.5 `agent.py` — the RAG orchestrator

**System prompt (the anti-hallucination contract):**

```
Answer using ONLY the numbered context excerpts.
Cite excerpt numbers in square brackets, e.g. [1] or [2][4].
If the context does not contain the answer, say you could not find it.
```

Each rule maps to a failure mode:
- "ONLY excerpts" → blocks parametric-knowledge hallucination
- "numbered + square brackets" → makes answers **auditable** (`/sources`)
- explicit refusal instruction → models default to guessing; you must give
  permission to say "not found"

**Context packing** (`_context_block`): excerpts become numbered blocks with
provenance headers:

```
[2] source: aging_faces_paper_notes.md | section: 1. Overview
<chunk text>

---
```

Empty-retrieval case gets an explicit "(No document excerpts available...)" line
so the model doesn't invent content from nothing.

**Memory management:** `history[-12:]` — keep last 6 exchanges verbatim. Full
transcript grows unboundedly and would eventually blow the context window AND
dilute the current context block. Trimming is the simplest bounded-memory policy.
(V2 idea: rolling summary of evicted turns.)

**Separation of concerns:** `retrieve()` is public and called separately by the
CLI *before* streaming starts — so the spinner honestly reflects the retrieval
phase, and hits are reusable (e.g., `/sources`).

**Summary path** (`summary_stream`): different task shape — no retrieval, instead
reconstruct the whole doc in order, cap at 24k chars, single map-style call with
a summarization-specific system prompt. Recognizing that Q&A and summarization
need *different prompts and data access patterns* is good system thinking.

### 5.6 `cli.py` — presentation layer

- **Streaming markdown:** `rich.live.Live(Markdown(reply))` re-renders the
  accumulated reply on every token — the answer visually "types itself out"
  while ending up fully formatted (bold, bullets, headings).
- **Honest spinners:** `console.status()` wraps the *retrieval* phase specifically,
  because that's the part with perceptible latency the UI can't render into.
- **Slash commands** (`/load /docs /sources /summary /clear /model /help /exit`)
  parsed with `split(maxsplit=1)`; `/exit` raises `SystemExit(0)` caught at the
  REPL boundary — clean single-exit-point control flow.
- **Persistent history:** `PromptSession(history=FileHistory(...))` → arrow-key
  recall survives restarts.
- **Path resolution** (`_resolve_doc_path`): absolute-or-relative path first,
  then fall back to `data/docs/` → friendly ergonomics.
- **Windows encoding fix** in `main()`:

```python
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="replace")
```

  Models occasionally emit glyphs outside cp1252 (e.g. `【`). Without this,
  printing crashes with `UnicodeEncodeError`. Story in §9.

### 5.7 `app.py` — Streamlit web UI

```python
# Key patterns:
st.chat_message(role).markdown(content)          # Native chat bubbles
st.chat_input("Ask...")                          # Bottom input bar
st.file_uploader(type=["pdf","md","txt"])        # Drag-and-drop upload
with st.spinner("Ingesting..."): ingest_file()   # Async-friendly spinner
with st.expander("Sources"): ...                 # Collapsible source panels
st.session_state.messages                        # Persistent chat history
```

- **Zero frontend code** — Streamlit handles React rendering, WebSocket updates, state management
- **Chat-first UX**: `st.chat_message` + `st.chat_input` = production-ready chat interface in ~20 lines
- **File upload → ingest → chat** flow in sidebar; main area stays clean for conversation
- **Source transparency**: expandable panels show exact retrieved chunks with distances — mirrors CLI `/sources`
- **Session state** persists chat history across reruns; agent instance cached via `@st.cache_resource`
- **Summary button** in sidebar calls `agent.summary_stream()` for full-document map-reduce
- **Trade-off**: Streamlit is single-user, synchronous, not suitable for high-concurrency production — but ideal for demos, internal tools, and prototypes

---

## 6. End-to-End Data Flow

Concrete trace of a real question against the real indexed document:

```
1. User: "How many faces are in the database and what age ranges do they span?"

2. RETRIEVE (local, ~50ms)
   • query embedded by MiniLM → 384-dim vector
   • HNSW search over 48 stored chunk vectors, k=5
   • top hits included:
       dist 0.77 → "1. Overview"          ← contains "62 individuals × 3 stages"
       dist 0.95 → "Age ranges" section   ← contains 18–35 / 36–64 / 65+

3. PROMPT ASSEMBLY
   system  : grounding rules
   history : []                      (first turn)
   user    : Context excerpts [1..5] + the question

4. GENERATE (network, ~2-5s, streamed)
   POST openrouter.ai/api/v1/chat/completions { stream: true }
   → SSE chunks → generator yields tokens
   → primary model rate-limited (429) → silent fallback to next free model

5. RENDER: Live(Markdown) repaints per token

6. ANSWER:
   "The database contains 186 face images (62 individuals × 3 age stages) [2]..."
   Citations map back to retrievable evidence; /sources shows the raw excerpts.
```

Token accounting per question: system (~90) + 5 excerpts (~700–900) + question +
history + answer ⇒ **~1,000–1,300 tokens**, versus ~3,500+ for whole-doc stuffing
— on a free tier, that difference is the difference between working and not.

---

## 7. Design Decisions & Trade-offs

| Decision | Value chosen | Trade-off analysis |
|---|---|---|
| Chunk size | 1200 chars (~300 tokens) | Bigger = more context per hit but diluted embeddings (one vector must represent many ideas → worse matching). Smaller = precise matching but fragmented context. 300–500 tokens is the common sweet spot |
| Overlap | 150 chars (~12%) | Insurance against boundary-cutting ideas; costs storage duplication. Too much overlap → near-duplicate chunks polluting top-k |
| Top-K | 5 | Enough coverage, bounded prompt size. More K = higher token cost + "needle in a haystack" degradation. V2: vary K or add relevance threshold on distance |
| Embeddings | local MiniLM 384-dim | Free/private/offline vs. ~20% worse retrieval than frontier API embedders. Right call for personal docs; upgrade path exists |
| Temperature | 0.2 | Factuality over creativity; not 0 because some variance helps phrasing and low temp avoids repetition loops in small models |
| Memory | last 12 messages, drop older | O(1) prompt growth; loses far-back context. Alternatives: rolling summary (lossy compression), vectorizing old turns (complexity) |
| Vector store | embedded ChromaDB | Zero-ops persistence; not multi-user/concurrent-safe at scale — fine, this is single-user by design |
| Distance | default L2 | Works; cosine slightly more principled for text; one-line change later |
| IDs | deterministic `file::idx` + delete-then-upsert | Idempotent reloads; slight write amplification |

Meta-point interviewers love: *"Every default here is a hypothesis; the V2 plan
includes an evaluation harness (RAGAS: faithfulness, answer relevancy, context
precision) so tuning becomes measurement instead of vibes."*

---

## 8. Core Concepts

**Embedding:** mapping text → dense vector such that semantic similarity ≈ geometric
proximity. MiniLM-L6-v2 outputs 384 dims. Trained contrastively: similar sentences
pulled together, dissimilar pushed apart.

**Vector database:** stores embeddings + metadata, indexes them for fast ANN search,
supports metadata filtering. ChromaDB = embedded (library, not service), persistent,
HNSW-based.

**HNSW / ANN:** graph index where each node links to approximate neighbors;
search greedily descends through hierarchy layers. Sub-linear query time, tiny
recall loss. Exact kNN doesn't scale.

**Chunking strategies (be ready to list):** fixed-size sliding window (baseline),
recursive character splitting, structure-aware (our heading approach — best when
structure exists), semantic chunking (split where embedding similarity between
sentences drops), late chunking / contextual retrieval (prepend chunk-level
context generated by an LLM).

**Grounding & citation:** constraining generation to retrieved evidence with
traceable references; the two combined turn "trust me" output into auditable output.

**Hallucination mitigation stack (ours):** restricted-context prompt + explicit
permission to refuse + low temperature + citations + human-auditable `/sources`.

**RAG vs long context:** RAG = constant cost, scalable, citable, but can miss
(recall risk). Long context = sees everything, but cost ∝ doc size, degraded
attention over long spans, no citations. Hybrid patterns exist (retrieve to find
region, then expand neighbors).

**Generator-based streaming:** producer yields tokens lazily; consumer renders as
they arrive. Decouples transport (SSE) from presentation; enables mid-stream abort.

---

## 9. Bugs & Challenges

Real failures encountered while building — each is a STAR-format interview story.

**Story 1 — Model retirement (404).**
First test call failed: `llama-3.3-70b-instruct:free` had been retired from the
free tier *between writing the code and running it*. Lesson: external
dependencies rot. Fix: queried `/api/v1/models` dynamically, listed currently-free
models, picked a new default — and realized one static default is fragile, which
motivated the fallback chain.

**Story 2 — Shared-pool rate limiting (429).**
New default also failed intermittently: free models route through a shared
upstream provider pool throttled across all OpenRouter users. Fix: automatic
failover loop across multiple free models with retryable-error classification.
Extra design nuance: only fail-over if nothing was streamed yet (`emitted` flag),
otherwise users would see duplicated partial answers.

**Story 3 — The UnboundLocalError ordering bug.**
First version of the failover loop initialized `emitted = False` inside `try`,
after the network call. When the call itself raised, the `except` handler touched
an unbound variable → crash masked the real 429. Lesson: state used by an error
handler must be initialized before the guarded region. Classic exception-safety bug.

**Story 4 — Windows console encoding (UnicodeEncodeError).**
Model emitted `【` (CJK bracket); Windows console defaulted to cp1252 →
`charmap` codec crash mid-answer. Fix: `sys.stdout.reconfigure(encoding="utf-8",
errors="replace")` at startup. Also nudged the prompt to demand ASCII `[n]`
citations. Lesson: LLM output is adversarially Unicode; sanitize at the
presentation boundary, not just in the prompt.

**Story 5 — PowerShell quoting (dev-env friction).**
Inline Python with f-string quotes got eaten by PowerShell's parser → switched to
script files for smoke tests. Small thing, but shows debugging discipline:
isolate, reproduce, fix the harness.

**Also worth mentioning:** disabled Chroma telemetry
(`Settings(anonymized_telemetry=False)`), kept the key in gitignored `.env`
(secrets hygiene), UTF-8 `errors="ignore"` on file reads for messy conversions.

---

## 10. Limitations & Roadmap

**Current limitations (say these proactively — it shows judgment):**

1. ~~Input must be markdown — relies on an external PDF→MD conversion step~~ **✅ Done: native PDF parsing via PyMuPDF**
2. Single-collection search — no per-query document routing/scoping yet (`where` filter support is built but not exposed as a command)
3. No reranking — top-k by bi-encoder similarity only
4. No evaluation metrics — tuning is heuristic
5. In-memory conversation only — lost on exit (CLI); web UI persists in session only
6. Synchronous I/O — fine for CLI/Streamlit, would need async for a production web tier
7. PDF heading detection is heuristic-based (font size/style) — may miss headings in unusual layouts

**V2 roadmap, prioritized:**

| Feature | What it adds |
|---|---|
| ~~Native PDF parsing (PyMuPDF/pdfplumber)~~ | ~~Drop the manual MD-conversion step; page-number metadata → `[p.12]` citations~~ **✅ DONE** |
| Hybrid search (BM25 + vectors, RRF fusion) | Catch exact terms (IDs, error codes) that embeddings miss |
| Cross-encoder reranking | Retrieve k=25 cheaply, rerank to 5 precisely |
| Query rewriting / HyDE | LLM rewrites vague follow-ups into standalone search queries ("what about the warranty?" → resolves referent) |
| `/pages 5-10` scoped Q&A | Metadata range filters (already half-built via `where`) |
| RAGAS evaluation harness | Faithfulness / relevancy / context precision → principled parameter tuning |
| OCR pipeline (Tesseract) | Scanned documents |
| Rolling-summary memory | Long sessions without context blowout |
| pytest suite with fake LLM + tmp_path Chroma | Regression safety for the pipeline |
| **Production web tier (FastAPI + React/Next.js)** | Multi-user, auth, async, websockets, horizontal scaling |
| **Page-number citations** | Extract page numbers from PDF → `[p.12]` citations for precise grounding |

---

## 11. Interview Q&A

**Q: Why RAG and not fine-tuning?**
A: Fine-tuning teaches style/skills, not facts, and bakes in a snapshot — new
doc means retraining, plus cost and hallucination risk remain. RAG keeps knowledge
external and fresh: embed once, retrieve per query, cite sources, delete instantly.
For factual document Q&A, retrieval beats weight-editing on every axis.

**Q: Walk me through what happens when I press Enter.**
A: (Give the §6 trace verbatim — question → 384-dim embedding → HNSW top-5 →
numbered context block + trimmed history → streaming completion via SSE with
failover → live markdown render → cited answer.) Practice this until it's 60
seconds, smooth, with numbers.

**Q: How do you prevent hallucination?**
A: Layered: (1) prompt restricts answers to provided excerpts, (2) explicit
refusal permission for missing info, (3) temperature 0.2, (4) mandatory numeric
citations, (5) `/sources` lets me audit exactly what the model saw. None are
perfect alone; together they make wrong answers detectable rather than invisible.

**Q: Why chunk at 1200/150? Would you change it?**
A: ~300-token chunks balance embedding specificity (shorter = sharper vector)
against context completeness (longer = fewer fragments). 150-char overlap guards
boundary cuts at ~12% redundancy. But these are hypotheses — the honest answer is
I'd tune them against a retrieval evaluation set rather than folklore defaults.

**Q: What happens if the document is huge — memory concerns?**
A: Ingestion is batched (50 chunks/write) and streaming-parsed per section, so
memory holds one section at a time, not the whole corpus. Search is index-backed,
not brute-force. Summary caps reconstruction at 24k chars. True million-page scale
would want a client-server vector DB and incremental indexing.

**Q: Why local embeddings instead of an embedding API?**
A: Three reasons: cost (zero tokens — matches my free-tier constraint), latency
(no network hop at query time), privacy (documents never leave the machine for
the retrieval path). Trade-off: MiniLM trails frontier embedders on retrieval
benchmarks; if quality mattered more than those three, I'd switch the embedding
function — ChromaDB abstracts that behind one interface.

**Q: Your fallback chain — how does it decide to fail over?**
A: Classify the exception against retryable markers (429/404/rate-limit/
unavailable) and only rotate if zero tokens were already emitted — otherwise
partial output duplication would corrupt the UX. Mid-stream failures propagate.
I disable the SDK's internal retries since model-switching supersedes same-model
retrying.

**Q: What's the hardest bug you hit?**
A: (Pick Story 3 — the UnboundLocalError — tell it as: symptom looked like the
429 was crashing the handler, root cause was initialization ordering relative to
the try region, fix was hoisting `emitted = False` above the try. Then mention the
general principle: error-handler state must be initialized before the guarded block.)

**Q: If two people asked about different documents, would this work?**
A: The store supports it (metadata filtering exists), but there's no routing yet:
every query searches everything. Next step would be either a router agent picking
the source, or hybrid: search-all then rerank within matched sources.

**Q: How would you test this?**
A: Unit: chunking invariants (coverage, overlap bounds, heading paths, idempotent
reload), retriever against a seeded temp-path Chroma, llm with a fake generator.
Integration: golden-question set with expected source sections. Quality: RAGAS
metrics. Currently it's manually smoke-tested — adding the harness is my first V2 item.

---

## 12. Demo Script

**CLI Demo:**
```powershell
cd C:\Users\DANISH\Desktop\pdf_reader_agent
.venv\Scripts\python -m agent.cli
```

1. Banner shows model + indexed-chunk count → "already persistent from last run"
2. `/docs` → lists ingested files with chunk counts
3. Ask: *"How many faces are in the database?"* → streamed markdown answer with `[n]` citations
4. `/sources` → panels showing the exact retrieved excerpts + distances → "this is the audit trail"
5. Follow-up referencing earlier turn → shows conversation memory
6. `/summary` → whole-document map pass
7. `/load some_new_file.pdf` → spinner → chunk count → ask a question about the new doc immediately
8. Mention: "retrieval is entirely local; only ~1k tokens per question hit the free API"

**Web UI Demo:**
```powershell
cd C:\Users\DANISH\Desktop\pdf_reader_agent
.venv\Scripts\streamlit run app.py
```

1. Browser opens at `http://localhost:8501` — clean chat interface with sidebar
2. Drag-and-drop a PDF in sidebar → click "Ingest Document" → toast shows chunk count
3. Type question in chat input → streaming answer with citations appears
4. Click "Show Sources" → expandable panels with exact retrieved chunks + distances
5. Click "Generate Summary" in sidebar → full document summary in chat
6. Mention: "Same RAG backend, zero frontend code — Streamlit handles all rendering"

---

## Quick Reference — File Map

| File | Lines of interest | Role |
|---|---|---|
| `agent/config.py` | all | Env-driven settings, path bootstrap, invariant assert |
| `agent/ingest.py` | regex, path-stack flush, `_split_text`, `parse_pdf_sections`, delete+upsert | Structure-aware chunking (MD + PDF), idempotent ingestion |
| `agent/retriever.py` | `search()`, `all_chunks_sorted()` | ANN search wrapper, ordered reconstruction |
| `agent/llm.py` | failover loop, `emitted` flag | Resilient streaming provider client |
| `agent/agent.py` | system prompt, `_context_block`, `[-12:]` | Grounded orchestration + bounded memory |
| `agent/cli.py` | `Live(Markdown)`, slash commands, UTF-8 fix | Presentation, command surface, encoding safety |
| `app.py` | `st.chat_message`, `st.file_uploader`, `@st.cache_resource` | Streamlit web UI — chat, upload, sources, summary |
| `data/db/` | — | Persistent vector store (gitignored) |
| `.env` | — | Key + overrides (gitignored, never committed) |
