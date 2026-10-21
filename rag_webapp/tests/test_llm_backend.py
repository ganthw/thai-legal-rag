"""
Unit tests for the LLM backend switch in server.py (RAG_LLM_BACKEND=ollama |
runpod) and the per-call usage log (db.llm_usage): every generation path
records who used how many tokens, and the runpod backend talks to RemoteLLM
instead of Ollama -- without ever waking the GPU for status checks.

RemoteLLM and Ollama are always mocked; uses a throwaway database.

Run from rag_webapp/:
    python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["RAG_ENV_FILE"] = os.devnull  # ignore the developer's .env (RunPod settings)
import db  # noqa: E402
import server  # noqa: E402
from test_server import make_handler  # noqa: E402

GEN = {"response": "คำตอบ", "model": "typhoon", "elapsed_sec": 1.5, "tokens_per_sec": 20.0,
       "eval_count": 30, "prompt_eval_count": 900}


class EnvFileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / ".env"

    def test_reads_values_skips_comments_and_strips_quotes(self):
        self.path.write_text('# comment\n\nRAG_LLM_BACKEND=runpod\nRUNPOD_API_KEY = "rpa_x=y"\n'
                             "RAG_PORT='8011'\nnot a setting\nEMPTY=\n", encoding="utf-8")
        env = {}
        server.load_env_file(self.path, env)
        self.assertEqual(env, {"RAG_LLM_BACKEND": "runpod", "RUNPOD_API_KEY": "rpa_x=y",
                               "RAG_PORT": "8011", "EMPTY": ""})

    def test_real_environment_wins(self):
        self.path.write_text("RAG_PORT=8011\n", encoding="utf-8")
        env = {"RAG_PORT": "9000"}
        server.load_env_file(self.path, env)
        self.assertEqual(env["RAG_PORT"], "9000")

    def test_missing_file_is_fine(self):
        env = {}
        server.load_env_file(self.path, env)
        self.assertEqual(env, {})


class UsageStoreTestCase(unittest.TestCase):
    def setUp(self):
        fast_hash = patch("db.PBKDF2_ITERATIONS", 1000)
        fast_hash.start()
        self.addCleanup(fast_hash.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = db.Store(Path(self._tmp.name) / "app.db")
        old_store, server._store = server._store, self.store
        self.addCleanup(setattr, server, "_store", old_store)
        self.user = self.store.create_user("alice", "secret1")
        server._request_ctx.user_id = self.user["id"]
        self.addCleanup(setattr, server._request_ctx, "user_id", None)


class UsageSummaryTests(UsageStoreTestCase):
    def test_summary_counts_users_calls_and_tokens(self):
        self.store.create_user("bob", "secret2")
        self.store.record_llm_usage(self.user["id"], "chat", "m", 100, 20, 1.0)
        self.store.record_llm_usage(self.user["id"], "chat_router", "m", 50, 5)
        self.store.record_llm_usage(None, "chat", "m", 10, 1)
        s = self.store.usage_summary()
        self.assertEqual((s["users"], s["active_users"], s["calls"]), (2, 1, 3))
        self.assertEqual((s["prompt_tokens"], s["completion_tokens"]), (160, 26))
        self.assertEqual(s["by_source"]["chat"], {"calls": 2, "prompt_tokens": 110, "completion_tokens": 21})

    def test_deleted_user_keeps_the_rows(self):
        self.store.record_llm_usage(self.user["id"], "chat", "m", 100, 20)
        with self.store._connect() as conn:
            conn.execute("DELETE FROM users WHERE id = ?", (self.user["id"],))
        self.assertEqual(self.store.usage_summary()["calls"], 1)


class OllamaBackendUsageTests(UsageStoreTestCase):
    @patch("server.ollama_generate", return_value=dict(GEN))
    def test_generate_records_usage(self, _gen):
        server.llm_generate("typhoon", "p", "compare_naive")
        s = self.store.usage_summary()
        self.assertEqual(s["by_source"], {"compare_naive": {"calls": 1, "prompt_tokens": 900,
                                                            "completion_tokens": 30}})
        self.assertEqual(s["active_users"], 1)

    @patch("server.ollama_request")
    def test_json_records_tokens_of_every_attempt(self, req):
        req.side_effect = [{"response": "not json", "prompt_eval_count": 40, "eval_count": 7},
                           {"response": '{"ok": 1}', "prompt_eval_count": 40, "eval_count": 3}]
        self.assertEqual(server.llm_generate_json("typhoon", "p", "decompose"), {"ok": 1})
        self.assertEqual(self.store.usage_summary()["by_source"]["decompose"],
                         {"calls": 1, "prompt_tokens": 80, "completion_tokens": 10})

    def test_stream_records_usage_on_done(self):
        stream = [("token", "a"), ("done", dict(GEN))]
        with patch("server.iter_ollama_stream", return_value=iter(stream)):
            self.assertEqual(list(server.iter_llm_stream(MagicMock(), "typhoon", 0, "chat")), stream)
        self.assertEqual(self.store.usage_summary()["by_source"]["chat"]["completion_tokens"], 30)

    def test_usage_failure_never_breaks_a_reply(self):
        with patch.object(self.store, "record_llm_usage", side_effect=OSError("disk full")), \
                patch("server.ollama_generate", return_value=dict(GEN)):
            self.assertEqual(server.llm_generate("typhoon", "p", "chat")["response"], "คำตอบ")


@patch("server.LLM_BACKEND", "runpod")
class RunPodBackendTests(UsageStoreTestCase):
    def setUp(self):
        super().setUp()
        self.llm = MagicMock()
        p = patch("server.get_remote_llm", return_value=self.llm)
        p.start()
        self.addCleanup(p.stop)

    def test_generate_goes_to_the_worker(self):
        self.llm.generate.return_value = dict(GEN)
        with patch("server.ollama_generate") as ollama:
            self.assertEqual(server.llm_generate("whatever-the-ui-sent", "p", "chat")["response"], "คำตอบ")
        ollama.assert_not_called()
        self.assertEqual(self.llm.generate.call_args.kwargs["max_tokens"], server.GEN_OPTIONS["num_predict"])
        self.assertEqual(self.store.usage_summary()["calls"], 1)

    def test_json_retries_on_the_worker(self):
        self.llm.generate.side_effect = [dict(GEN, response="```json\n{\"a\": 1}\n```")]
        self.assertEqual(server.llm_generate_json("m", "p", "chat_router"), {"a": 1})
        self.assertTrue(self.llm.generate.call_args.kwargs["json_mode"])
        row = self.store.usage_summary()["by_source"]["chat_router"]
        self.assertEqual((row["prompt_tokens"], row["completion_tokens"]), (900, 30))

    def test_open_stream_uses_the_worker(self):
        stream = MagicMock(t0=123.0)
        self.llm.open_stream.return_value = stream
        self.assertEqual(server.llm_open_stream("m", "p"), (stream, 123.0))

    def test_models_list_never_calls_the_endpoint(self):
        with patch("server.ollama_request") as ollama:
            self.assertEqual(server.llm_models(), [{"name": server.REMOTE_LLM_MODEL, "size": 0}])
        ollama.assert_not_called()
        self.llm.generate.assert_not_called()

    def test_unreachable_endpoint_is_a_502(self):
        self.llm.generate.side_effect = server.RemoteModelError("cannot reach model endpoint")
        h = make_handler(body={"model": "m", "prompt": "q"})
        h._handle_generate_nonrag()
        status, obj = h._sent[0]
        self.assertEqual(status, 502)
        self.assertIn("LLM endpoint", obj["error"])


class WarmupRouteTests(unittest.TestCase):
    def test_warmup_pings_the_worker(self):
        h = make_handler(path="/api/warmup", body={})
        with patch.object(server.retrieval_models, "warmup_async") as warm:
            h.do_POST()
        warm.assert_called_once()
        self.assertEqual(h._sent, [(200, {"ok": True})])

    def test_warmup_needs_a_login(self):
        h = make_handler(path="/api/warmup", body={}, user=None)
        with patch.object(server.retrieval_models, "warmup_async") as warm:
            h.do_POST()
        warm.assert_not_called()
        self.assertEqual(h._sent[0][0], 401)


if __name__ == "__main__":
    unittest.main()
