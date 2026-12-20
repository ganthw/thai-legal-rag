"""rerank_candidates: what the cross-encoder reads for each candidate and the
order it returns. The reranker itself is faked (no model, no RunPod)."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ.setdefault("RAG_ENV_FILE", os.devnull)
SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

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

    def test_needs_no_index_building_packages(self):
        """The web server doesn't install pythainlp (v2.2.4 broke the reranked cards by importing chunk_builder)."""
        code = ("import sys; sys.modules['pythainlp'] = None; sys.path.insert(0, sys.argv[1]); "
                "from retrieval.rerank import rerank_text; print(rerank_text({'case_number': '1/2560', 'law': 'ป.อ. มาตรา 1', 'text': 't'}))")
        out = subprocess.run([sys.executable, "-c", code, str(SRC)], capture_output=True, text=True, encoding="utf-8",
                             env=dict(os.environ, RAG_ENV_FILE=os.devnull, PYTHONIOENCODING="utf-8"))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "1/2560 ป.อ.: t")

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
