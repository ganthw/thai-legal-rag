# Thai Supreme Court (Dika) Judgment Embeddings

> **Status 2026-10-07:** renamed from `embedding_project/`. The four dense doc-level indexes and `build_embeddings.py` / `merge_embeddings.py` / `evaluate_models.py` / `search_demo.py` have been deleted. The chunk index in `rag_pipeline/` replaces them. This folder now only provides `data/corpus.jsonl` and `src/models_config.py`; `embeddings/bm25/` and `build_bm25.py` were deleted 2026-10-09 (rag_pipeline uses bge-m3-nitibench's sparse head instead). The sections below are the original record.

A small project to understand the dataset in `../judgments_json` /
`../judgments_txt` and build a working semantic search prototype over it
using sentence embeddings.

## The dataset

`judgments_json/` contains 120,195 Thai Supreme Court ("ฎีกา" / Dika) case
files, one JSON per case, named `<case_number_in_year>-<year_in_BE>.json`
(Buddhist Era year, e.g. `1448-2513.json` = คำพิพากษาศาลฎีกาที่ 1448/2513).
`judgments_txt/` holds a plain-text rendering of the same cases.

Each JSON record:

```json
{
  "docid": "32514",
  "year": 2513,
  "case_number": "คำพิพากษาศาลฎีกาที่ 1448/2513",
  "page_num": 4101,
  "sections": {
    "title": "...",
    "litigant": "...",
    "law": "ป.อ. มาตรา 295 ป.วิ.อ. มาตรา 182",   // statutes cited
    "short_text": "...",                          // headnote / legal principle summary
    "long_text": "...",                           // full judgment narrative
    "judge": "(...)",
    "primarycourt": "...",
    ...
  }
}
```

Key findings from exploring it:
- Files span case years ~2464-2569 BE (~1921-2026 CE). The earliest cases
  (esp. `year: 0`) are empty placeholder templates with no real content.
- Of 120,195 files, **119,030 have usable text** (law citation and/or
  headnote and/or judgment body); 1,165 are empty placeholders and were
  dropped.
- All files are legitimately UTF-8. (If you ever see Thai text as mojibake
  when working on this in a terminal, it's almost always the *console*
  codepage — Windows Thai locales default to cp874 — not the file itself;
  see the "encoding gotcha" note below.)
- `short_text` is a concise judicial headnote (the legal principle the case
  stands for) and `law` lists the statutes applied — together these are a
  much denser, more search-relevant signal than the full `long_text`
  narrative, so they're what gets embedded (see `src/build_corpus.py`).

## Approach

1. **`src/build_corpus.py`** - scans `judgments_json/`, builds
   `data/corpus.jsonl` with one cleaned record per case:
   `embed_text = law + short_text` (falls back to a slice of `long_text`
   for the small number of old cases with no headnote).
2. **`src/build_embeddings.py`** - encodes `embed_text` with a chosen model
   from `src/models_config.py` on GPU. Runs in resumable shards (15,000
   docs/shard, or an explicit `--range start end` for finer control) so a
   single long process isn't required end-to-end.
3. **`src/merge_embeddings.py`** - concatenates a model's shards into
   `embeddings/<model>/embeddings.npy` + `meta.jsonl` and builds a
   `faiss.IndexFlatIP` (exact cosine similarity, since vectors are
   L2-normalized) at `embeddings/<model>/index.faiss`.
4. **`src/build_bm25.py`** - builds a classic lexical baseline over the
   same `embed_text` field, for comparison against the two dense models.
5. **`src/search_demo.py`** - given a model key (`e5-base`, `e5-large`,
   `bge-m3`, `bge-m3-nitibench`, or `bm25`) and a Thai query, returns the
   top-k most similar cases.
6. **`src/evaluate_models.py`** - quantitatively compares all five (see
   below).

### Why e5 needs "query: " / "passage: " prefixes

`multilingual-e5-base` was trained as an *asymmetric* retrieval model:
queries and passages are encoded slightly differently, and the prefixes are
how the model tells them apart (`bge-m3` and BM25 don't need this).
Dropping them measurably hurts retrieval quality - it's part of the
model's contract, not decoration.

### Why FAISS `IndexFlatIP` instead of IVF/HNSW

At ~119K vectors, exact brute-force search is fast enough (<1s/query) and
gives exact nearest neighbors. An approximate index would only be worth the
added complexity at much larger scale.

## Model comparison: e5-base vs. e5-large vs. bge-m3 vs. bge-m3-nitibench vs. BM25

Five retrieval approaches were compared on the exact same 119,030-doc
corpus and `embed_text` field - only the ranking method differs:

| Model | Type | Dim | max tokens | Notes |
|---|---|---|---|---|
| [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base) | dense, neural | 768 | 512 | asymmetric query/passage prefixes |
| [`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large) | dense, neural | 1024 | 512 | larger e5, same prefix contract |
| [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | dense, neural | 1024 | 8192 | larger model, no prefix needed |
| [`VISAI-AI/nitibench-ccl-human-finetuned-bge-m3`](https://huggingface.co/VISAI-AI/nitibench-ccl-human-finetuned-bge-m3) | dense, neural | 1024 | 8192 | bge-m3 finetuned on Thai legal citation data |
| BM25 (`rank_bm25` + `pythainlp` word segmentation) | sparse, lexical | - | - | classic keyword baseline, no GPU |

*(A sixth candidate, `paraphrase-multilingual-mpnet-base-v2`, was dropped
before embedding - measured token lengths showed its 128-token limit would
silently truncate the majority of our headnotes, an unfair handicap for a
straight comparison.)*

### Quantitative: Precision@5 via a statute-overlap proxy

There's no human-labeled query-relevance test set for this data, so the
evaluation harness (`src/evaluate_models.py`) builds a **proxy** relevance
signal from data already in the corpus, rather than inventing labels:

1. Sample 500 cases that have both a headnote (`short_text`) and at least
   one identifiable `มาตรา <number>` citation (103,597/119,030 qualify).
2. Use each sampled case's own headnote **as the query** (leave-one-out,
   "query-by-example" - simulating "a user typed roughly what this case
   is about").
3. Retrieve the top-5 nearest documents (excluding the query case itself)
   from each system.
4. A hit counts as **relevant** if it shares at least one cited statute
   number with the query case.
5. Report **Precision@5** (avg. fraction of top-5 that are relevant) and
   **Hit Rate@5** (fraction of queries with ≥1 relevant hit).

Results (500 queries, full corpus):

| Model | Precision@5 | Hit Rate@5 | Query encode | Search |
|---|---|---|---|---|
| e5-base | 0.616 | 0.908 | ~14ms/query | ~0.7ms/query |
| e5-large | 0.643 | 0.932 | ~45ms/query | ~1ms/query |
| bge-m3 | 0.607 | 0.918 | ~121ms/query | ~1ms/query |
| bge-m3-nitibench | 0.637 | 0.918 | ~155ms/query | ~1.2ms/query |
| **BM25** | **0.671** | **0.934** | - | ~1.7s/query* |

*\*BM25 here uses `rank_bm25`, a pure-Python library that does a linear
scan per query term rather than an inverted index - a production BM25
(Elasticsearch/Lucene) would be orders of magnitude faster. The slowness
is a library implementation detail, not an inherent property of BM25
ranking itself.*

Both larger/domain-adapted models improved on their base: e5-large beat
e5-base on both P@5 and Hit Rate@5, and bge-m3-nitibench (finetuned on
Thai legal citation data) beat plain bge-m3 by 3 points of P@5 at the
same Hit Rate@5. Neither closed the gap to BM25 on *this* metric though -
consistent with the "Qualitative" section below, since the proxy still
structurally rewards lexical/citation overlap over conceptual matching,
which is exactly the axis legal-domain finetuning targets least directly.

**BM25 scores highest on this specific metric - but that's a property of
the metric, not proof BM25 is the better search engine here.** The proxy
query is *literally the case's own headnote*, so cases sharing a statute
number very often also share boilerplate legal phrasing (Thai legal
writing reuses fixed formulas per offense type) - exactly the scenario
pure lexical matching is strongest at. This benchmark rewards *exact
term overlap* more than it rewards *conceptual* matching.

### Qualitative: where this metric's blind spot shows up

Two side-by-side queries make the gap concrete:

**"เมาแล้วขับรถชนคนตาย"** (drunk driving causing death) - BM25's #1 hit
was a case that *literally* says "จำเลยขับรถไฟโดยเมาและเร็วเกินขนาด...
เป็นเหตุให้ถึงตาย" (defendant drove [a train] drunk and too fast...
causing death) - a near-perfect lexical match. Both neural models
returned relevant traffic-death cases too, but ranked general negligent-
driving cases higher than this one, since none of their top hits use the
word "เมา" (drunk) explicitly.

**"นินทาว่าร้ายทำให้เสียชื่อเสียงในโซเชียล"** (gossiping/slandering
someone on social media) - "โซเชียล" is a modern loanword that cannot
lexically match any older case text. BM25's top hits were all
newspaper-defamation cases from the 1950s-90s (matched via the shared
word "เสียชื่อเสียง"/reputation). **e5-base's #1 hit was a 2024 case
about a Facebook page post** ("จำเลยโพสต์ในเพจ...") - a genuinely
on-point modern case that shares almost no vocabulary with the query
besides the core legal concept. bge-m3 also stayed on-topic (defamation)
but, like BM25, surfaced older verbal-insult cases rather than the
social-media-specific one.

**Takeaway**: the statute-overlap proxy metric is a reasonable *first
pass* but structurally favors lexical matching, because "query = the
document's own words" is close to a best-case scenario for BM25. The
qualitative check suggests dense embeddings (e5-base in particular) have
a real edge exactly where it matters most in practice - queries phrased
differently than the source documents, including newer terminology that
didn't exist when older cases were written. A fairer quantitative
benchmark would need queries phrased *independently* of the target
document's wording (e.g., real user search logs, or LLM-paraphrased
headnotes), not the exact-headnote-as-query setup used here.

## Running it

```bash
pip install numpy sentence-transformers faiss-cpu tqdm pythainlp rank_bm25

python src/build_corpus.py                              # -> data/corpus.jsonl

python src/build_embeddings.py e5-base 15000 1        # embeds one 15k-doc shard per run (repeat until done)
python src/merge_embeddings.py e5-base                # -> embeddings/e5-base/{embeddings.npy,meta.jsonl,index.faiss}

python src/build_embeddings.py bge-m3 15000 1         # same, for the other neural models
python src/merge_embeddings.py bge-m3
python src/build_embeddings.py e5-large 5000 1        # smaller shard size = shorter runs, see note below
python src/merge_embeddings.py e5-large
python src/build_embeddings.py bge-m3-nitibench 5000 1
python src/merge_embeddings.py bge-m3-nitibench

python src/build_bm25.py                              # -> embeddings/bm25/{bm25_index.pkl,meta.jsonl}

python src/search_demo.py e5-base "ฟ้องหย่าและแบ่งสินสมรส"   # ad-hoc query
python src/search_demo.py bge-m3                              # built-in example queries
python src/search_demo.py bm25 "ฆ่าคนตายโดยเจตนา"

python src/evaluate_models.py 500                     # full 5-way comparison -> evaluation_results.json
python src/evaluate_models.py 500 bm25                # or one model at a time (resumable, see below)
```

`build_corpus.py` and `build_embeddings.py` both accept a leading integer
argument to run on a small subset first (e.g. `python src/build_corpus.py 2000`)
- useful for a quick sanity check before committing to the full ~119K-doc
  run. Full-corpus timing on a single consumer GPU (RTX 2060 6GB):
  e5-base ~20 min, bge-m3 ~70 min (larger model, smaller batch size),
  BM25 build ~3 min (CPU only, no GPU needed).

### A note on flaky long-running background jobs

While building this, background shell commands running longer than
roughly 10-15 minutes were occasionally killed by the harness for reasons
that weren't fully diagnosable (not GPU crashes - `nvidia-smi` and a raw
CUDA smoke test both looked fine when it happened). Rather than fight
that, both `build_embeddings.py` (shard-based, plus `--range` for manual
sub-shards) and `evaluate_models.py`'s BM25 path (chunk-based, saving to
`embeddings/bm25/eval_progress.jsonl` every 100 queries) are designed to
**checkpoint frequently and skip already-completed work on re-run** -
so a kill costs at most one shard/chunk of progress, not the whole job.
If you're re-running any of this and it gets interrupted, just re-run the
same command; it resumes automatically.

## Encoding gotcha (Windows + Thai locale)

On this machine the system codepage is cp874 (Thai). Python's `print()`
inherits that as the encoding for redirected stdout, so piping a script's
output to a file with plain `> out.txt` silently mis-encodes Thai text
(no error, just wrong bytes). `search_demo.py` calls
`sys.stdout.reconfigure(encoding="utf-8")` at startup to force correct
output regardless of console codepage - worth keeping in mind for any new
script here that prints Thai to stdout.

## Ideas for extending this

- **Build a fairer benchmark**: the current evaluation uses each case's own
  headnote as its query, which structurally favors lexical matching (see
  "Model comparison" above). A better test would use queries phrased
  independently of the target text - real user search logs if available,
  or LLM-paraphrased headnotes as a proxy.
- **Hybrid retrieval**: combine BM25 and a dense model's scores (e.g.
  reciprocal rank fusion) - the qualitative examples above suggest they
  have complementary strengths (BM25 for exact terminology/citations,
  dense models for paraphrase/conceptual and modern-vs-archaic wording
  gaps).
- Add a reranker (cross-encoder) on top of the top-k results for higher
  precision.
- Cluster the embeddings (e.g. k-means or HDBSCAN) to explore how cases
  group by legal area without supervision.
- Use `long_text` (not just the headnote) with a chunking strategy for
  cases with no `short_text`, to improve coverage of the ~1% of cases that
  currently fall back to a raw text slice.
- Swap `rank_bm25` for a real inverted-index implementation (e.g.
  `bm25s`, or Elasticsearch/Lucene) if BM25 needs to be fast in practice,
  not just as an offline comparison baseline.
