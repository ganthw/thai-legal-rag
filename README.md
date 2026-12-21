# Thai Legal RAG

A web app for searching Thai Supreme Court judgments (คำพิพากษาศาลฎีกา, "Dika") and comparing them with
retrieval-augmented generation (RAG). It retrieves from about 114,000 judgments and answers in Thai. Every
answer cites the judgments it used.

The app has three modes:

- **Compare RAG**: one question goes to four pipelines side by side (Non RAG, Naive RAG, Advanced RAG,
  Advanced RAG + Decomposition). The user can then rate each answer from 0 to 5 for research.
- **Chat**: a multi-turn assistant. An LLM router decides on each turn whether to search the judgments,
  and rewrites the search query from the conversation.
- **Case files**: the user uploads their own case documents (PDF, DOCX, TXT or scanned images). The app reads
  them, with OCR for scans, then summarises the case, splits it into legal issues, and compares it with similar
  Supreme Court precedents.

> **Status: paused (December 2026).** This is a university research prototype. The public deployment
> ran from October to December 2026 and has been taken down. The code is complete and runs locally;
> `deploy/` documents how it was hosted.

---

## How retrieval works

```
question ──► (optional) LLM decomposes it into sub-issues
          ──► hybrid search: dense (bge-m3, fine-tuned on Thai law) + sparse (bge-m3 lexical head), fused with RRF
          ──► legal heuristics: exact case-number lookup, statute-section (มาตรา) candidates, duplicate-record removal
          ──► cross-encoder rerank (bge-reranker-v2-m3)
          ──► top-k cases (headnote summary + matching passages) ──► LLM writes a cited answer in Thai
```

- **Chunking**: judgments are split along their legal structure (complaint, trial court, appeal court,
  Supreme Court, outcome), giving about 550,000 chunks. Each chunk carries a header with the case number and
  area of law. The embedder and the reranker both see that header.
- **Four compared pipelines**: by default every RAG pipeline gives the LLM the same number of cases (k = 5),
  so the comparison isolates the retrieval method.

  | Card | Retrieval |
  |---|---|
  | Non RAG | none (the LLM answers from its own knowledge) |
  | Naive RAG | dense search over the chunk index only |
  | Advanced RAG | hybrid dense + sparse, legal heuristics, cross-encoder rerank |
  | Advanced RAG + Decomposition | Advanced RAG run per sub-issue; the sub-issues take turns picking cases |
- **Old-law warning**: the prompts make the model state the year of each judgment it cites. It must also warn
  that statutes quoted in old judgments may since have been amended.

## Models

| Role | Model |
|---|---|
| Dense + sparse encoder | [`VISAI-AI/nitibench-ccl-human-finetuned-bge-m3`](https://huggingface.co/VISAI-AI/nitibench-ccl-human-finetuned-bge-m3) |
| Reranker | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| LLM | [`typhoon-ai/typhoon2.5-qwen3-4b`](https://huggingface.co/typhoon-ai/typhoon2.5-qwen3-4b) (vLLM on RunPod, or Ollama locally) |
| OCR for scanned uploads | [`typhoon-ai/typhoon-ocr1.5-2b`](https://huggingface.co/typhoon-ai/typhoon-ocr1.5-2b) |

The project was built to run on modest hardware. The web server is a CPU-only 16 GB machine. All GPU work
(encoding queries, reranking, generation and OCR) runs on serverless GPU workers (RunPod) that cost nothing
while idle.

## Repository layout

```
embedding_index/   builds corpus.jsonl from the raw judgments; registry of embedding models
rag_pipeline/      shared RAG code: chunking, dense/sparse/hybrid retrieval, rerank, prompts,
                   case-file analysis, RunPod client, and the GPU worker image (worker/)
rag_webapp/        FastAPI web app: compare / chat / case files, accounts (SQLite), research ratings, /admin report
deploy/            deploy script with release folders and rollback, smoke test, systemd + Caddy config,
                   server and RunPod setup guides
```

The three code folders are layers: `rag_webapp` imports `rag_pipeline`, and `rag_pipeline` reads from
`embedding_index`. They find each other as sibling folders, so keep the top-level layout as it is.

## Data (not included)

The repository contains code only. These are not in git:

- `judgments_json/`: the raw judgments, one JSON file per case, with an `index.csv` and a `judgments.jsonl`.
  Fields: `docid`, `year`, `case_number`, `sections.law` (cited statute sections), `sections.short_text`
  (headnote) and `sections.long_text` (full judgment). They were collected from the Supreme Court's public
  judgment search. Check the source's terms of use before you reuse them.
- `embedding_index/data/`, `rag_pipeline/data/`, `rag_pipeline/embeddings/`: the generated corpus, chunks and
  indexes. Rebuild them with the scripts described in `embedding_index/README.md` and `rag_pipeline/README.md`.
  Building the chunk embeddings takes a GPU and several hours, and the build can be resumed if interrupted.
- `rag_webapp/data/app.db`: the SQLite database of users, chats and ratings. It is created on first run.

## Running locally

Requires Python 3.11 and the data and indexes above.

```bash
pip install -r rag_pipeline/requirements.txt -r rag_webapp/requirements.txt
cp .env.example .env        # then edit; every setting is optional
cd rag_webapp
python server.py            # http://127.0.0.1:8000/
```

The LLM has two backends, chosen with `RAG_LLM_BACKEND`:

- **`ollama`** (the default): fully local. Run `ollama serve` and pull `scb10x/typhoon2.5-qwen3-4b`. The
  encoder and reranker then load in-process. On a small GPU, set `RAG_RETRIEVAL_DEVICE=cpu` so they don't
  compete with Ollama for VRAM.
- **`runpod`**: the encoder, reranker and LLM run on one RunPod Serverless worker, set with
  `RAG_MODEL_ENDPOINT` and `RUNPOD_API_KEY`. Scanned uploads need a second, OCR endpoint
  (`RAG_OCR_ENDPOINT`). To build the worker image, see `deploy/runpod.md`.

Sign-up is open by default. Set `RAG_REGISTRATION_CLOSED=1` to close it and create accounts with
`python manage_users.py` instead.

> On Windows with a Thai locale, set `PYTHONIOENCODING=utf-8` when a script prints Thai. Otherwise the output
> is silently garbled.

## Tests

```bash
(cd rag_webapp   && python -m unittest discover -s tests)   # web app (~240 tests; no GPU or LLM needed)
(cd rag_pipeline && python -m unittest discover -s tests)   # pipeline (~80 tests)
python rag_webapp/tests/e2e_ui.py                         # browser end-to-end test (Playwright, optional)
```

The tests never read `.env`, so they cannot wake a paid GPU endpoint by accident.

## Deployment

`deploy/` holds the production setup that was used:

- `deploy.sh`: runs the tests for a release tag, uploads it as a release folder, keeps one previous release
  for a 12-second rollback, and backs up the database before switching
- `smoke.py`: an end-to-end check against the live site
- systemd units (app, daily DB backup, RunPod watchdog) and a Caddy reverse proxy with automatic HTTPS
- `server-setup.md` and `runpod.md`: how to set up the server and the GPU endpoints from scratch

Server addresses and account names in these files are placeholders such as `<server-ip>` and
`<dockerhub-user>`. Fill them in before use.

## Notes

- The LLM answers in Thai. Answers are research output, **not legal advice**. Always read the cited judgment
  and the current statute.
- Uploaded case files are deleted right after their text is read; only the extracted text and its chunks are
  stored. In the RunPod setup, queries and document text are processed on a third-party cloud GPU.
- Version history is in `CHANGELOG.md` (in Thai).

## Acknowledgements

This project builds on NitiBench and its legal fine-tune of bge-m3 (by VISAI AI), the
[Typhoon](https://opentyphoon.ai) models, BAAI's bge-m3 and bge-reranker, and the Thai Supreme Court's
public judgment database.

## License

No license has been chosen yet, so all rights are reserved. Please ask before reusing the code.
