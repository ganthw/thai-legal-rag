"""
Which RAG modules a retrieval run switches on. pipeline.retrieve() reads
these flags to pick its path; rag_webapp builds its presets from this class.
"""
from dataclasses import dataclass


@dataclass
class ModuleConfig:
    name: str
    chunking: bool = False        # search the chunk index instead of the headnote-only view
    hybrid: bool = False          # lexical + dense chunk retrieval fused with RRF
    lexical: str = "sparse"       # hybrid's lexical side: bge-m3-nitibench sparse head (BM25 retired 2026-10-09)
    rerank: bool = False          # cross-encoder rerank of the fused pool
    query_rewrite: bool = False   # LLM paraphrases, retrieved and fused per variant
    top_k: int = 5                # passages handed to generation
    rerank_pool_size: int = 40    # candidates pulled before reranking
    n_query_variants: int = 3     # rewrites generated in addition to the original
