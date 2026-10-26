"""
Unit tests for the remote model path: the RunPod client (runsync, cold-start
polling, streaming, cancel, errors), RemoteEncoder's cache, RemoteLLM, and
the worker's input validation + op routing. No network, no models, no GPU.

Run from rag_pipeline/:
    python -m unittest discover -s tests -v
"""
import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "worker"))

import numpy as np  # noqa: E402

from retrieval import remote_models  # noqa: E402
from retrieval.remote_models import (RemoteEncoder, RemoteLLM, RemoteModelError, RemoteReranker,  # noqa: E402
                                     RemoteStream, RunPodClient)
import handler  # noqa: E402  (rag_pipeline/worker/handler.py; models load lazily, so importing is cheap)
import llm  # noqa: E402  (rag_pipeline/worker/llm.py; vLLM is only imported when the engine loads)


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


class RemoteEncoderManyTests(unittest.TestCase):
    def test_encodes_every_text_in_order_without_caching(self):
        client = MagicMock()
        client.run.side_effect = lambda inp: {"dense": [float(len(inp["query"])), 0.0], "sparse": {"7": 0.5}}
        done = []
        enc = RemoteEncoder(client)
        out = enc.encode_many(["a", "bbb", "cc"], workers=2, on_done=done.append)
        self.assertEqual([d[0] for d, _ in out], [1.0, 3.0, 2.0])
        self.assertEqual(out[0][1], {7: 0.5})
        self.assertEqual(done, [1, 2, 3])
        self.assertEqual(len(enc._cache), 0)


class RemoteOCRTests(unittest.TestCase):
    def test_sends_the_image_and_the_official_prompt(self):
        client = MagicMock()
        client.run.return_value = {"choices": [{"message": {"content": "# คำฟ้อง"}}]}
        ocr = remote_models.RemoteOCR(client, "typhoon-ai/typhoon-ocr1.5-2b")
        self.assertEqual(ocr.page_text(b"\x89PNGdata"), "# คำฟ้อง")
        job = client.run.call_args.args[0]
        self.assertEqual(job["openai_route"], "/v1/chat/completions")
        content = job["openai_input"]["messages"][0]["content"]
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,iVBOR"))
        self.assertEqual(content[1]["text"], remote_models.TYPHOON_OCR_PROMPT)
        self.assertEqual(job["openai_input"]["model"], "typhoon-ai/typhoon-ocr1.5-2b")

    def test_empty_answer_raises(self):
        client = MagicMock()
        client.run.return_value = {"object": "error"}
        with self.assertRaises(RemoteModelError):
            remote_models.RemoteOCR(client, "m").page_text(b"x")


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


class StreamingWorkerOutputTests(unittest.TestCase):
    """The combined worker streams every op, so outputs are lists of pieces."""

    def test_run_returns_last_piece_of_a_list(self):
        c = client_with([{"status": "COMPLETED", "output": [{"dense": [1.0], "sparse": {}}]}])
        self.assertEqual(c.run({"op": "encode"}), {"dense": [1.0], "sparse": {}})

    def test_run_all_pieces(self):
        pieces = [{"text": "ก"}, {"text": "ข"}, {"done": True}]
        c = client_with([{"status": "COMPLETED", "output": pieces}])
        self.assertEqual(c.run({"op": "generate"}, all_pieces=True), pieces)

    def test_error_piece_raises(self):
        c = client_with([{"status": "COMPLETED", "output": [{"error": "no LLM"}]}])
        with self.assertRaisesRegex(RemoteModelError, "no LLM"):
            c.run({"op": "generate"})

    @patch.object(remote_models, "STREAM_POLL_INTERVAL_SEC", 0)
    def test_stream_yields_pieces_until_completed(self):
        c = client_with([{"status": "IN_QUEUE", "stream": []},
                         {"status": "IN_PROGRESS", "stream": [{"output": {"text": "a"}}, {"output": {"text": "b"}}]},
                         {"status": "COMPLETED", "stream": [{"output": {"done": True}}]}])
        self.assertEqual(list(c.stream("j1")), [{"text": "a"}, {"text": "b"}, {"done": True}])
        self.assertEqual(c._request.call_args.args, ("https://api.runpod.ai/v2/abc/stream/j1",))

    def test_stream_failed_job_raises(self):
        c = client_with([{"status": "FAILED", "error": "OOM"}])
        with self.assertRaisesRegex(RemoteModelError, "OOM"):
            list(c.stream("j1"))

    def test_stream_of_a_job_that_returned_an_error_raises_it(self):
        # bad input: the handler returns its error instead of yielding, so /stream has nothing
        c = client_with([{"status": "COMPLETED", "stream": []},
                         {"status": "COMPLETED", "output": [{"error": "max_tokens must be an integer in 1..2048"}]}])
        with self.assertRaisesRegex(RemoteModelError, "max_tokens"):
            list(c.stream("j1"))
        self.assertEqual(c._request.call_args.args, ("https://api.runpod.ai/v2/abc/status/j1",))


class RemoteLLMTests(unittest.TestCase):
    def test_generate_joins_pieces_and_maps_stats(self):
        client = MagicMock()
        client.run.return_value = [{"text": "สวัส"}, {"text": "ดี"},
                                   {"done": True, "model": "m", "prompt_tokens": 9, "completion_tokens": 4,
                                    "elapsed_sec": 2.0}]
        gen = RemoteLLM(client).generate("p", max_tokens=300, json_mode=True)
        self.assertEqual(gen["response"], "สวัสดี")
        self.assertEqual((gen["prompt_eval_count"], gen["eval_count"], gen["tokens_per_sec"]), (9, 4, 2.0))
        sent = client.run.call_args.args[0]
        self.assertEqual((sent["op"], sent["max_tokens"], sent["json"]), ("generate", 300, True))

    def test_stream_tokens_then_done(self):
        client = MagicMock()
        client.start.return_value = "j1"
        client.stream.return_value = iter([{"text": "a"}, {"text": "b"},
                                           {"done": True, "prompt_tokens": 3, "completion_tokens": 2}])
        with RemoteLLM(client).open_stream("p") as stream:
            events = list(stream)
        self.assertEqual(events[:2], [("token", "a"), ("token", "b")])
        self.assertEqual(events[2][0], "done")
        self.assertEqual(events[2][1]["response"], "ab")
        self.assertTrue(client.start.call_args.args[0]["stream"])
        client.cancel.assert_not_called()  # it finished, nothing to cancel

    def test_closing_early_cancels_the_job(self):
        client = MagicMock()
        client.start.return_value = "j1"
        client.stream.return_value = iter([{"text": "a"}, {"text": "b"}])
        with RemoteLLM(client).open_stream("p") as stream:
            next(iter(stream))  # user hits Stop after the first token
        client.cancel.assert_called_once_with("j1")

    def test_stream_without_done_raises(self):
        client = MagicMock()
        client.stream.return_value = iter([{"text": "a"}])
        with self.assertRaisesRegex(RemoteModelError, "ended before"):
            list(RemoteStream(client, "j1"))


class WorkerLLMTests(unittest.TestCase):
    def test_parse_generate_input(self):
        opts = llm.parse_generate_input({"prompt": "q", "json": 1})
        self.assertEqual(opts, {"prompt": "q", "max_tokens": llm.DEFAULT_NEW_TOKENS, "temperature": 0.2,
                                "json": True, "stream": False})
        bad = [{}, {"prompt": " "}, {"prompt": "x" * (llm.MAX_PROMPT_CHARS + 1)},
               {"prompt": "q", "max_tokens": 0}, {"prompt": "q", "max_tokens": llm.MAX_NEW_TOKENS + 1},
               {"prompt": "q", "max_tokens": True}, {"prompt": "q", "temperature": 3}]
        for inp in bad:
            with self.subTest(inp=str(inp)[:60]), self.assertRaises(ValueError):
                llm.parse_generate_input(inp)

    def test_resolve_cached_model(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(llm.resolve_cached_model("org/name", root))
            snap = os.path.join(root, "models--org--name", "snapshots", "abc123")
            os.makedirs(snap)
            self.assertEqual(llm.resolve_cached_model("org/name", root), snap)  # no refs/main: first snapshot
            os.makedirs(os.path.join(root, "models--org--name", "refs"))
            os.makedirs(os.path.join(root, "models--org--name", "snapshots", "def456"))
            with open(os.path.join(root, "models--org--name", "refs", "main"), "w") as f:
                f.write("def456\n")
            self.assertTrue(llm.resolve_cached_model("org/name", root).endswith("def456"))


def collect(job):
    async def run():
        return [piece async for piece in handler.job_handler(job)]
    return asyncio.run(run())


class WorkerJobHandlerTests(unittest.TestCase):
    def setUp(self):
        models = MagicMock()
        models.encode.return_value = {"dense": [1.0], "sparse": {}}
        p = patch.object(handler, "get_models", return_value=models)
        p.start()
        self.addCleanup(p.stop)

    def test_encode_is_one_piece(self):
        self.assertEqual(collect({"input": {"op": "encode", "query": "q"}}), [{"dense": [1.0], "sparse": {}}])

    @patch.object(handler, "_llm", None)
    def test_without_llm(self):
        self.assertEqual(collect({"input": {"op": "warmup"}}), [{"ok": True, "llm": None}])
        self.assertIn("error", collect({"input": {"op": "generate", "prompt": "q"}})[0])

    def test_generate_streams_the_llm_pieces(self):
        class FakeLLM:
            model_id = "m"

            async def generate(self, opts):
                yield {"text": opts["prompt"]}
                yield {"done": True}

        with patch.object(handler, "_llm", FakeLLM()):
            self.assertEqual(collect({"input": {"op": "generate", "prompt": "hi", "stream": True}}),
                             [{"text": "hi"}, {"done": True}])
            self.assertIn("error", collect({"input": {"op": "generate", "prompt": ""}})[0])

    def test_llm_failure_is_reported_not_raised(self):
        class BrokenLLM:
            model_id = "m"

            async def ensure_loaded(self):
                raise RuntimeError("not in the model cache")

            async def generate(self, opts):
                raise RuntimeError("CUDA OOM")
                yield  # pragma: no cover -- makes this an async generator

        with patch.object(handler, "_llm", BrokenLLM()):
            self.assertIn("model cache", collect({"input": {"op": "warmup"}})[0]["error"])
            self.assertIn("CUDA OOM", collect({"input": {"op": "generate", "prompt": "q"}})[0]["error"])


if __name__ == "__main__":
    unittest.main()
