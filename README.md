# fbench-rag

Question answering over company financial filings (10-K, 10-Q, 8-K, earnings releases and decks) with page-level citations, computed figures and honest "not in the documents" answers. No RAG framework: every stage is a small script, and every change was measured before it was kept.

Built on a [FinanceBench](https://github.com/patronus-ai/financebench) subset (22 PDFs, PepsiCo and Amcor), then tested live by uploading Tesla 2026 filings the way a client would — arbitrary file names, no metadata.

## Results

| Test | Result |
|---|---|
| FinanceBench, 20 real analyst questions | **19/20** (the one miss is a disputed reference answer) |
| Evidence page among the top 5 sources (FinanceBench) | 35% → **90%** over the project |
| Synthetic test set v4, 133 questions | 89% → **133/133** |
| Harder synthetic set v5, 63 questions (derived metrics, quarter vs. year, whole 8-K, unanswerable) | **61–63/63** |
| Live test: 4 Tesla filings, own questions, checked by hand against the PDFs | **17/18** |
| Cost / latency per answer | ~$0.002–0.003 / 10–18 s |

At ~99% accuracy a one- or two-question difference between runs is noise, so decisions were made on retrieval metrics and on tracing individual failures.

## How it works

```mermaid
flowchart LR
  subgraph Indexing["Indexing (once per document version)"]
    P[Parse<br/>PyMuPDF / Docling per page] --> N[Normalize + chunk<br/>section paths, metadata]
    N --> S[Table skeleton<br/>labels, not numbers]
    S --> Q[(Qdrant<br/>dense + BM25)]
  end
  subgraph Answering["Answering (per question)"]
    A[Analyze<br/>company, fiscal year] --> D[Decompose<br/>sub-questions]
    D --> H[Hybrid search<br/>RRF, 20 candidates]
    H --> R[LLM rerank<br/>top 5]
    R --> G[Generate<br/>cited answer]
    G --> C[Check<br/>grounding + completeness]
  end
  Q --> H
```

- **Parsing** routes each page by type: plain text → PyMuPDF / pymupdf4llm, tables and scans → Docling. Results are cached by file hash.
- **Normalization** keeps a section path per chunk (`10-Q › Item 2 › Cash flows`), including period headings such as "Fourth-Quarter 2022", so a quarterly figure is not mistaken for an annual one.
- **Table skeleton:** table chunks are indexed by title, column headers and row labels without the numbers (numbers make tables invisible to both embeddings and BM25); the generator still receives the full table.
- **Incremental indexing:** a document version is `(sha256, INDEX_VERSION)`. New, changed and deleted PDFs — and changes to the processing code — reindex only what is affected, with no stale chunks left behind.
- **Query analysis** extracts the company and fiscal years (Amcor's year ends June 30; prior-year quarters live in next year's filings) and filters before searching.
- **Decomposition** splits questions that need figures from different statements or periods: a balance at a date and a flow over a period are always separate sub-questions.
- **Hybrid search** runs dense vectors and BM25 (Qdrant full-text index) in one query, fused with RRF; an LLM reranker scores 20 candidates 0–3 and passes the top 5. Small 8-Ks are passed whole.
- **Uploads:** an LLM reads the first pages to detect company, document type and period, so clients just drop files.

## Evaluation without an answer key

A real client has documents but no questions with correct answers, so the test sets were built from the corpus:

- **Synthetic questions** (Claude Sonnet) are generated from specific pages, so each carries its evidence pages and reference answer. A critic (Haiku, 96% agreement with 71 hand-labelled questions) drops ambiguous questions, hints and false premises; "unanswerable" questions are dropped if our own search finds an answer.
- **Judges:** Haiku grades answers against the reference, Sonnet re-checks only failures, a canary (a deliberately wrong answer) checks the judge.
- **Production monitoring** with no reference answer (`s18_reference_free.py`, `POST /api/check`):
  - *grounding* — every claim (fact, calculation, statement of absence) is checked against the sources the generator saw. Custom, because library faithfulness metrics pass claims that merely don't *contradict* the context;
  - *completeness* — did the answer give what was asked: full / partial / none. Added after the live test: every wrong answer was an omission, which grounding cannot see. It caught 3 of 3 wrong live answers, false alarms dropped 11 → 1.
  - Flags send an answer to a human; they are not a verdict.

## Repository layout

Scripts are numbered in the order they were built; each has a docstring with its purpose and usage.

| Scripts | Stage |
|---|---|
| `s00`–`s03` | download FinanceBench, compare parsers, route pages, parse with cache |
| `s04`–`s06` | inspect, normalize, chunk |
| `s07_index.py` | incremental indexing into Qdrant |
| `s08`–`s11`, `s16`, `s19` | retrieval eval, query analysis, rerank, answer, hybrid search, whole-document context |
| `s12`–`s15`, `s17` | synthetic test sets, critic, evaluation run, decomposition |
| `s18_reference_free.py` | grounding + completeness checks |
| `s20_ingest.py` | client uploads with LLM metadata detection |
| `app.py`, `static/` | FastAPI app and web page |
| `test_*.py` | regression tests (normalization, incremental indexing) |

## Running locally

Requires Python 3.12+, Docker (for Qdrant) and an [OpenRouter](https://openrouter.ai) key (Claude models via the Anthropic provider; embeddings `text-embedding-3-small`).

```bash
pip install -r requirements.txt docling      # docling: best table parsing, needs 2–4 GB RAM
docker run -d -p 6333:6333 -v $PWD/qdrant_storage:/qdrant/storage qdrant/qdrant:v1.20.0
export OPENROUTER_API_KEY=sk-or-...

python s00_download.py              # FinanceBench PDFs for PepsiCo + Amcor -> data/raw
python s07_index.py                 # parse, chunk, embed, index
uvicorn app:app --port 8000         # http://localhost:8000
```

Or upload your own PDFs on the page — any file names.

Evaluation: `python s14_eval_testset.py` (synthetic set), `python s11_answer.py` (FinanceBench), `python s18_reference_free.py` (reference-free metrics), `pytest` for the regression tests.

### Settings

Defaults are the measured best; each switch exists so a change can be measured on its own.

| Variable | Default | Meaning |
|---|---|---|
| `INDEX_MODE` | `skeleton` | `plain` indexes tables with their numbers |
| `RETRIEVAL` | `hybrid` | `dense` disables BM25 |
| `DECOMPOSE` | `1` | split questions into sub-questions |
| `ANALYZER` | `2` | query analyzer with document-year rules (`1` = earlier version) |
| `DOC_EXPAND` | `1` | pass small 8-Ks whole |
| `N_CANDIDATES` | `20` | candidates sent to the reranker |
| `QDRANT_URL` | `http://localhost:6333` | |

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/upload` | queue PDFs for background ingestion (metadata → parse → index) |
| `GET /api/documents` | indexed documents and upload job status |
| `POST /api/ask` | `{"question"}` → answer with citations, sources with pages, sub-questions, cost |
| `POST /api/check/{answer_id}` | grounding and completeness check of an answer |
| `POST /api/feedback` | thumbs up/down with a comment |
| `GET /pdf/{doc_name}` | the PDF; citations link to `#page=N` |
| `GET /health` | liveness |

Answers, checks and feedback are logged to `out/app/*.jsonl`.

## Deployment

`compose.yml` runs the app and Qdrant; the app joins an external `proxy` network behind a shared Caddy (HTTPS, basic auth), Qdrant stays internal. Deploy = `git push`, then `./deploy.sh` on the server.

The production image has no Docling: the target VPS has 1.6 GB RAM. Existing documents use the parse cache copied from a dev machine (`rsync out/parsed`), so reindexing costs no parsing and no embeddings. Table pages of new uploads fall back to pymupdf4llm; for best quality, parse locally and rsync the cache.

## Known limitations

- Quarterly cash-flow figures from 10-Qs (reported year-to-date only) depend on query wording to find the previous quarter's total.
- Run-to-run variation of one or two questions from sub-question wording and reranker ties.
- The completeness check misses an answer that computes a figure when a directly stated one exists in another document; the grounding check verifies numbers, not period labels.
- Adding a company changes the analyzer prompt, so run the regression sets after each new document set.
- Answers are kept in process memory for `/check` and `/feedback`; a restart forgets them (logs remain).