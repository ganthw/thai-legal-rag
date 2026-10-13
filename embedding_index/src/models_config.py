"""
Registry of embedding models being compared in this project.

query_prefix / passage_prefix: some models (the e5 family) are trained
asymmetrically and need distinct prefixes for queries vs. the documents
being indexed. Models without that requirement just use empty strings.
"""

MODELS = {
    "e5-base": {
        "hf_name": "intfloat/multilingual-e5-base",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "batch_size": 128,
        "dim": 768,
    },
    "bge-m3": {
        "hf_name": "BAAI/bge-m3",
        "query_prefix": "",
        "passage_prefix": "",
        "batch_size": 32,
        "dim": 1024,
    },
    "e5-large": {
        "hf_name": "intfloat/multilingual-e5-large",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "batch_size": 64,
        "dim": 1024,
    },
    "bge-m3-nitibench": {
        # Human-finetuned on Thai legal (citation) data, on top of BAAI/bge-m3.
        # Same architecture/dim/no-prefix contract as bge-m3 - sentence-transformers
        # loads it as a plain dense encoder (its sparse/ColBERT heads are unused here).
        "hf_name": "VISAI-AI/nitibench-ccl-human-finetuned-bge-m3",
        "query_prefix": "",
        "passage_prefix": "",
        "batch_size": 32,
        "dim": 1024,
    },
    "mpnet": {
        "hf_name": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "query_prefix": "",
        "passage_prefix": "",
        "batch_size": 128,
        "dim": 768,
    },
}


def get_model_config(key):
    if key not in MODELS:
        raise ValueError(f"Unknown model key '{key}'. Choices: {list(MODELS)}")
    return MODELS[key]
