"""
Unit tests for the remote query-encoder/reranker path: the RunPod client
(runsync, cold-start polling, errors), RemoteEncoder's cache, and the
worker handler's input validation. No network, no models, no GPU.

Run from rag_pipeline/:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "worker"))

import numpy as np  # noqa: E402

from retrieval import remote_models  # noqa: E402
from retrieval.remote_models import (RemoteEncoder, RemoteModelError, RemoteReranker,  # noqa: E402
                                     RunPodClient)
import handler  # noqa: E402  (rag_pipeline/worker/handler.py; models load lazily, so importing is cheap)


def client_with(responses):
    c = RunPodClient("https://api.runpod.ai/v2/abc/", "key", timeout=30)
    c._request = MagicMock(side_effect=responses)
    return c


class RunPodClientTests(unittest.TestCase):
    def test_completed_on_runsync(self):
        c = client_with([{"status": "COMPLETED", "output": {"scores": [1.0]}}])
        self.assertEqual(c.run({"op": "rerank"}), {"scores": [1.0]})
        url, payload = c._request.call_args.args
        self.assertEqual(url, "https://api.runpod.ai/v2/abc/runsync")
        self.assertEqual(payload, {"input": {"op": "rerank"}})

    @patch.object(remote_models, "POLL_INTERVAL_SEC", 0)
    def test_cold_start_polls_status(self):
        c = client_with([{"status": "IN_QUEUE", "id": "j1"}, {"status": "IN_PROGRESS", "id": "j1"},
                         {"status": "COMPLETED", "id": "j1", "output": {"ok": True}}])
        self.assertEqual(c.run({"op": "warmup"}), {"ok": True})
        self.assertEqual(c._request.call_args.args, ("https://api.runpod.ai/v2/abc/status/j1",))

    def test_failed_job_raises(self):
        c = client_with([{"status": "FAILED", "error": "CUDA OOM"}])
        with self.assertRaisesRegex(RemoteModelError, "CUDA OOM"):
            c.run({"op": "encode"})

    def test_handler_error_output_raises(self):
        c = client_with([{"status": "COMPLETED", "output": {"error": "query must be a non-empty string"}}])
        with self.assertRaisesRegex(RemoteModelError, "non-empty"):
            c.run({"op": "encode"})

    @patch.object(remote_models, "POLL_INTERVAL_SEC", 0)
    def test_gives_up_after_timeout(self):
        c = client_with([{"status": "IN_QUEUE", "id": "j1"}] * 3)
        c.timeout = 0
        with self.assertRaisesRegex(RemoteModelError, "did not answer"):
            c.run({"op": "warmup"})


class RemoteEncoderTests(unittest.TestCase):
    def test_one_call_serves_dense_and_sparse(self):
        client = MagicMock()
        client.run.return_value = {"dense": [0.6, 0.8], "sparse": {"17": 0.5, "4": 0.25}}
        enc = RemoteEncoder(client)
        dense = enc.dense("q")
        self.assertEqual(dense.shape, (1, 2))
        self.assertEqual(dense.dtype, np.float32)
        self.assertEqual(enc.sparse("q"), {17: 0.5, 4: 0.25})  # token ids back to int
        enc.dense("q")
        client.run.assert_called_once_with({"op": "encode", "query": "q"})

    def test_cache_is_bounded(self):
        client = MagicMock()
        client.run.return_value = {"dense": [1.0], "sparse": {}}
        enc = RemoteEncoder(client, cache_size=2)
        for q in ("a", "b", "c", "a"):
            enc.dense(q)
        self.assertEqual(client.run.call_count, 4)  # "a" was evicted by "c"


class RemoteRerankerTests(unittest.TestCase):
    def test_scores(self):
        client = MagicMock()
        client.run.return_value = {"scores": [0.1, 0.9]}
        scores = RemoteReranker(client).score("q", ["t1", "t2"])
        np.testing.assert_allclose(scores, [0.1, 0.9])
        client.run.assert_called_once_with({"op": "rerank", "query": "q", "texts": ["t1", "t2"]})

    def test_empty_texts_skip_the_call(self):
        client = MagicMock()
        self.assertEqual(len(RemoteReranker(client).score("q", [])), 0)
        client.run.assert_not_called()


class WorkerHandlerTests(unittest.TestCase):
    def setUp(self):
        self.models = MagicMock()
        self.models.encode.return_value = {"dense": [1.0], "sparse": {}}
        self.models.rerank.return_value = {"scores": [0.5]}

    def run_op(self, inp):
        return handler.handle({"input": inp}, models=self.models)

    def test_warmup(self):
        self.assertEqual(self.run_op({"op": "warmup"}), {"ok": True})

    def test_encode(self):
        self.assertEqual(self.run_op({"op": "encode", "query": "ลูกจ้าง"}), {"dense": [1.0], "sparse": {}})
        self.models.encode.assert_called_once_with("ลูกจ้าง")

    def test_rerank(self):
        self.assertEqual(self.run_op({"op": "rerank", "query": "q", "texts": ["t"]}), {"scores": [0.5]})

    def test_bad_inputs_return_errors(self):
        bad = [
            {"op": "nope"},
            {"op": "encode"},
            {"op": "encode", "query": "   "},
            {"op": "encode", "query": "x" * (handler.MAX_QUERY_CHARS + 1)},
            {"op": "rerank", "query": "q", "texts": "not a list"},
            {"op": "rerank", "query": "q", "texts": ["t"] * (handler.MAX_RERANK_TEXTS + 1)},
        ]
        for inp in bad:
            with self.subTest(inp=str(inp)[:60]):
                self.assertIn("error", self.run_op(inp))
        self.models.encode.assert_not_called()
        self.models.rerank.assert_not_called()


if __name__ == "__main__":
    unittest.main()
