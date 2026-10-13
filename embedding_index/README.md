# embedding_index — corpus + model registry for rag_pipeline

This folder provides two things to `../rag_pipeline/`, which uses it read-only:

| File | What it is |
|---|---|
| `src/build_corpus.py` | reads `../judgments_json/judgments.jsonl` → `data/corpus.jsonl` (one cleaned record per case) |
| `data/corpus.jsonl` | ~1GB, not in git — rebuild with the command below |
| `src/models_config.py` | embedding model registry (`hf_name`, query/passage prefix, batch size, dim). rag_pipeline uses `bge-m3-nitibench` (`VISAI-AI/nitibench-ccl-human-finetuned-bge-m3`) |

```bash
pip install tqdm
python src/build_corpus.py          # full corpus
python src/build_corpus.py 2000     # quick check on the first 2,000 records
```

## corpus.jsonl

Fields: `docid`, `case_number`, `year`, `law`, `short_text`, `long_text_preview`, `embed_text`.

- `embed_text = law + short_text` (the cited statutes plus the headnote). Together these give a denser, more search-relevant signal than the full `long_text`. Old cases with no headnote fall back to a slice of `long_text`.
- Empty placeholder records (mostly `year: 0`) are skipped.
- rag_pipeline's doc-level sparse matrix (`build_doc_sparse.py`) is built from `embed_text`.

## Encoding gotcha (Windows + Thai locale)

The data is all valid UTF-8. On this machine the console codepage is cp874 (Thai), and Python's `print()` inherits it for redirected stdout. Piping Thai output to a file with `> out.txt` then silently writes the wrong bytes.

Any script that prints Thai should call `sys.stdout.reconfigure(encoding="utf-8")` at startup.
