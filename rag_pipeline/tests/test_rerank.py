"""rerank_candidates: what the cross-encoder reads for each candidate and the
order it returns. The reranker itself is faked (no model, no RunPod)."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("RAG_ENV_FILE", os.devnull)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retrieval.rerank import rerank_candidates, rerank_text  # noqa: E402


class FakeReranker:
    def __init__(self, scores):
        self.scores, self.texts = scores, None

    def score(self, query, texts):
        self.texts = texts
        return self.scores


class RerankTests(unittest.TestCase):
    def test_text_carries_the_embedding_header(self):
        c = {"case_number": "1234/2560", "law": "ประมวลกฎหมายอาญา มาตรา 341", "text": "จำเลยหลอกขายของ"}
        self.assertEqual(rerank_text(c), "1234/2560 ประมวลกฎหมายอาญา: จำเลยหลอกขายของ")
        self.assertEqual(rerank_text({"case_number": "5/2500", "law": "", "text": "t"}), "5/2500: t")
        self.assertEqual(rerank_text({"case_number": "", "law": None, "text": "t"}), "t")

    def test_scores_and_order(self):
        cands = [{"case_number": "1/2560", "law": "", "text": "a", "score": 0.9},
                 {"case_number": "2/2560", "law": "", "text": "b", "score": 0.1}]
        reranker = FakeReranker([0.2, 0.8])
        out = rerank_candidates("q", cands, reranker)
        self.assertEqual(reranker.texts, ["1/2560: a", "2/2560: b"])
        self.assertEqual([(c["text"], c["score"], c["rerank_score"]) for c in out], [("b", 0.8, 0.8), ("a", 0.2, 0.2)])
        self.assertEqual(cands[0]["score"], 0.9)  # inputs untouched
        self.assertEqual(rerank_candidates("q", [], reranker), [])


if __name__ == "__main__":
    unittest.main()
