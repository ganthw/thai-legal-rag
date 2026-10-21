"""
Unit tests for rag_webapp/server.py's business logic: Ollama
JSON-response parsing/retry, query decomposition (Modular RAG), the
case_number dedup applied before showing sources to the user, and HTTP
status/error-message mapping for every failure path.

Ollama itself is always mocked (via `server.ollama_request` /
`server.ollama_generate` / `server.ollama_generate_json`) and no retrieval
model is ever loaded -- these tests need no GPU, no `ollama serve`, and no
embeddings on disk, so they're meant to run before every deploy (and in CI)
as a fast first line of defense, on top of manual smoke-testing the real
endpoints with Ollama actually running.

Run from the repo root:
    python -m unittest rag_webapp.tests.test_server -v
Or directly:
    python "rag_webapp/tests/test_server.py"
"""
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["RAG_ENV_FILE"] = os.devnull  # ignore the developer's .env (RunPod settings)
import db  # noqa: E402
import server  # noqa: E402

TEST_USER = {"id": 1, "username": "tester"}


def setUpModule():
    # Never touch the real data/app.db: every test in this module shares a throwaway one.
    global _tmpdir
    _tmpdir = tempfile.TemporaryDirectory()
    server._store = db.Store(Path(_tmpdir.name) / "test.db")


def tearDownModule():
    server._store = None
    _tmpdir.cleanup()


def make_handler(path="/api/generate", body=None, user=TEST_USER):
    """Build a server.Handler instance without a real socket.

    BaseHTTPRequestHandler.__init__ normally parses a live connection and
    immediately dispatches the request, so it can't be used to set up a
    handler for a single method call. Bypass it via __new__ and set only
    the attributes do_GET/do_POST/_handle_* actually touch. `_send_json` is
    replaced with a recorder instead of being left to write real HTTP
    response bytes, so assertions read (status, obj) pairs directly.
    `user` is who the request is logged in as (None = anonymous); auth
    itself is covered against the real session store in AuthTests.
    """
    h = server.Handler.__new__(server.Handler)
    h.path = path
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    h.rfile = io.BytesIO(payload)
    h.headers = {"Content-Length": str(len(payload))}
    h.wfile = io.BytesIO()
    h.client_address = ("127.0.0.1", 0)
    h._sent = []
    h._send_json = MagicMock(side_effect=lambda obj, status=200, headers=None: h._sent.append((status, obj)))
    h._current_user = MagicMock(return_value=user)
    return h


class OllamaGenerateJsonTests(unittest.TestCase):
    """format=json responses aren't always clean JSON in practice -- small
    local models wrap them in ```json fences fairly often despite the
    format constraint (see server.py's docstring for ollama_generate_json)."""

    @patch("server.ollama_request")
    def test_parses_clean_json(self, mock_req):
        mock_req.return_value = {"response": '{"sub_queries": ["a", "b"]}'}
        result = server.ollama_generate_json("some-model", "prompt")
        self.assertEqual(result, {"sub_queries": ["a", "b"]})
        mock_req.assert_called_once()

    @patch("server.ollama_request")
    def test_strips_code_fence(self, mock_req):
        mock_req.return_value = {"response": '```json\n{"sub_queries": ["a"]}\n```'}
        result = server.ollama_generate_json("some-model", "prompt")
        self.assertEqual(result, {"sub_queries": ["a"]})

    @patch("server.ollama_request")
    def test_raises_after_exhausting_retries(self, mock_req):
        mock_req.return_value = {"response": "not json at all"}
        with self.assertRaises(RuntimeError):
            server.ollama_generate_json("some-model", "prompt", retries=1)
        self.assertEqual(mock_req.call_count, 2)  # 1 try + 1 retry


class OllamaGenerateTests(unittest.TestCase):
    @patch("server.ollama_request")
    def test_computes_tokens_per_sec(self, mock_req):
        mock_req.return_value = {
            "response": "answer text", "eval_count": 100, "eval_duration": 2_000_000_000,  # 2s
            "prompt_eval_count": 50,
        }
        result = server.ollama_generate("some-model", "prompt")
        self.assertEqual(result["response"], "answer text")
        self.assertEqual(result["tokens_per_sec"], 50.0)
        self.assertEqual(result["prompt_eval_count"], 50)

    @patch("server.ollama_request")
    def test_tokens_per_sec_none_when_no_duration(self, mock_req):
        mock_req.return_value = {"response": "x", "eval_count": 0, "eval_duration": 0}
        result = server.ollama_generate("some-model", "prompt")
        self.assertIsNone(result["tokens_per_sec"])

    @patch("server.ollama_request")
    def test_same_num_ctx_on_every_call(self, mock_req):
        """A differing num_ctx makes Ollama reload the model, so generation
        and the JSON calls (router, decomposition) must send the same one."""
        mock_req.return_value = {"response": "{}"}
        server.ollama_generate("some-model", "prompt")
        server.ollama_generate_json("some-model", "prompt")
        sent = [c.args[1]["options"]["num_ctx"] for c in mock_req.call_args_list]
        self.assertEqual(sent, [server.NUM_CTX, server.NUM_CTX])


class OllamaBaseUrlTests(unittest.TestCase):
    def test_default(self):
        self.assertEqual(server.ollama_base_url(None), "http://127.0.0.1:11434")

    def test_ollama_style_values(self):
        self.assertEqual(server.ollama_base_url("0.0.0.0"), "http://127.0.0.1:11434")
        self.assertEqual(server.ollama_base_url("0.0.0.0:11500"), "http://127.0.0.1:11500")
        self.assertEqual(server.ollama_base_url("gpu-box:11434"), "http://gpu-box:11434")

    def test_full_url_kept(self):
        self.assertEqual(server.ollama_base_url("https://llm.example.com:443/"),
                         "https://llm.example.com:443")
        self.assertEqual(server.ollama_base_url("https://llm.example.com"), "https://llm.example.com")


class ModularRagDecomposeTests(unittest.TestCase):
    """_decompose must never take down the whole request just because the
    small local LLM returned junk -- it should fall back to the original
    question instead."""

    def setUp(self):
        self.rag = server.ModularRag()

    @patch("server.ollama_generate_json")
    def test_truncates_to_max_sub_queries(self, mock_gen):
        mock_gen.return_value = {"sub_queries": ["q1", "q2", "q3", "q4", "q5", "q6"]}
        result = self.rag._decompose("original question", "some-model")
        self.assertEqual(result, ["q1", "q2", "q3", "q4"])
        self.assertEqual(len(result), server.MAX_SUB_QUERIES)

    @patch("server.ollama_generate_json")
    def test_falls_back_to_original_question_on_empty_list(self, mock_gen):
        mock_gen.return_value = {"sub_queries": []}
        result = self.rag._decompose("original question", "some-model")
        self.assertEqual(result, ["original question"])

    @patch("server.ollama_generate_json")
    def test_falls_back_to_original_question_on_exception(self, mock_gen):
        mock_gen.side_effect = RuntimeError("LLM returned garbage")
        result = self.rag._decompose("original question", "some-model")
        self.assertEqual(result, ["original question"])

    @patch("server.ollama_generate_json")
    def test_drops_blank_sub_queries(self, mock_gen):
        mock_gen.return_value = {"sub_queries": ["real question", "  ", "", None]}
        result = self.rag._decompose("original question", "some-model")
        self.assertEqual(result, ["real question"])


class HandleGenerateNonragTests(unittest.TestCase):
    """/api/generate -- the plain Non-RAG passthrough to Ollama."""

    def test_missing_model_returns_400(self):
        h = make_handler(body={"prompt": "hi"})
        h._handle_generate_nonrag()
        status, obj = h._sent[0]
        self.assertEqual(status, 400)
        self.assertIn("error", obj)

    def test_missing_prompt_returns_400(self):
        h = make_handler(body={"model": "some-model"})
        h._handle_generate_nonrag()
        status, _ = h._sent[0]
        self.assertEqual(status, 400)

    def test_invalid_json_body_returns_400(self):
        h = make_handler()
        h.rfile = io.BytesIO(b"{not valid json")
        h.headers = {"Content-Length": str(len(h.rfile.getvalue()))}
        h._handle_generate_nonrag()
        status, _ = h._sent[0]
        self.assertEqual(status, 400)

    @patch("server.ollama_generate")
    def test_success_forwards_ollama_result(self, mock_gen):
        mock_gen.return_value = {"response": "answer", "model": "m", "elapsed_sec": 1.0,
                                  "tokens_per_sec": 10.0, "eval_count": 5, "prompt_eval_count": 3}
        h = make_handler(body={"model": "m", "prompt": "hi"})
        h._handle_generate_nonrag()
        status, obj = h._sent[0]
        self.assertEqual(status, 200)
        self.assertEqual(obj["response"], "answer")

    @patch("server.ollama_generate")
    def test_ollama_down_returns_502_with_actionable_message(self, mock_gen):
        mock_gen.side_effect = ConnectionRefusedError("no server")
        h = make_handler(body={"model": "m", "prompt": "hi"})
        h._handle_generate_nonrag()
        status, obj = h._sent[0]
        self.assertEqual(status, 502)
        self.assertIn("ollama serve", obj["error"])

    @patch("server.ollama_generate")
    def test_ollama_http_error_returns_502(self, mock_gen):
        mock_gen.side_effect = urllib.error.HTTPError(
            "http://x", 500, "Internal Error", {}, io.BytesIO(b"boom"))
        h = make_handler(body={"model": "m", "prompt": "hi"})
        h._handle_generate_nonrag()
        status, obj = h._sent[0]
        self.assertEqual(status, 502)
        self.assertIn("500", obj["error"])


class HandleGenerateRagTests(unittest.TestCase):
    """Shared handler behind /api/generate_naive|advanced|modular: request
    validation, retrieval-failure and generation-failure error mapping, and
    the case_number dedup applied to the 'retrieved' list shown to the user
    (the corpus has some duplicate-content docs under distinct docids --
    generation itself still sees the full, undeduped list; only display is
    deduped)."""

    @staticmethod
    def _fake_rag(passages, extra=None):
        rag = MagicMock()
        rag.retrieve_and_build_prompt.return_value = ("built prompt", passages, extra or {})
        return rag

    def test_missing_fields_returns_400(self):
        h = make_handler(body={"model": "m"})
        h._handle_generate_rag(self._fake_rag([]), "Naive RAG")
        status, _ = h._sent[0]
        self.assertEqual(status, 400)

    def test_retrieval_failure_returns_502(self):
        rag = MagicMock()
        rag.retrieve_and_build_prompt.side_effect = RuntimeError("retriever failed to load")
        h = make_handler(body={"model": "m", "prompt": "q"})
        h._handle_generate_rag(rag, "Naive RAG")
        status, obj = h._sent[0]
        self.assertEqual(status, 502)
        self.assertIn("retriever failed to load", obj["error"])

    @patch("server.ollama_generate")
    def test_generation_failure_returns_502(self, mock_gen):
        mock_gen.side_effect = ConnectionRefusedError("down")
        rag = self._fake_rag([{"case_number": "1/2500", "year": 2500, "score": 0.9}])
        h = make_handler(body={"model": "m", "prompt": "q"})
        h._handle_generate_rag(rag, "Naive RAG")
        status, _ = h._sent[0]
        self.assertEqual(status, 502)

    @patch("server.ollama_generate")
    def test_dedups_by_case_number(self, mock_gen):
        mock_gen.return_value = {"response": "answer"}
        passages = [
            {"case_number": "1/2500", "year": 2500, "score": 0.9},
            {"case_number": "1/2500", "year": 2500, "score": 0.7},  # dup docid, same case_number
            {"case_number": "2/2510", "year": 2510, "score": 0.5},
        ]
        h = make_handler(body={"model": "m", "prompt": "q"})
        h._handle_generate_rag(self._fake_rag(passages), "Naive RAG")
        status, obj = h._sent[0]
        self.assertEqual(status, 200)
        self.assertEqual([r["case_number"] for r in obj["retrieved"]], ["1/2500", "2/2510"])

    @patch("server.ollama_generate")
    def test_retrieved_carries_docid_and_matched_text(self, mock_gen):
        mock_gen.return_value = {"response": "answer"}
        passages = [{"case_number": "1/2500", "year": 2500, "score": 0.9, "docid": "123", "text": "chunk"}]
        h = make_handler(body={"model": "m", "prompt": "q"})
        h._handle_generate_rag(self._fake_rag(passages), "Naive RAG")
        _, obj = h._sent[0]
        self.assertEqual(obj["retrieved"][0]["docid"], "123")
        self.assertEqual(obj["retrieved"][0]["text"], "chunk")

    @patch("server.ollama_generate")
    def test_extra_fields_and_label_merged_into_response(self, mock_gen):
        mock_gen.return_value = {"response": "answer"}
        rag = self._fake_rag([], extra={"sub_queries": ["a", "b"]})
        h = make_handler(body={"model": "m", "prompt": "q"})
        h._handle_generate_rag(rag, "Modular RAG")
        status, obj = h._sent[0]
        self.assertEqual(status, 200)
        self.assertEqual(obj["sub_queries"], ["a", "b"])
        self.assertEqual(obj["label"], "Modular RAG")


class FilterParsingTests(unittest.TestCase):
    """parse_filters(): the `filters` object the webui's Filters panel sends."""

    def test_missing_filters_mean_no_filtering(self):
        self.assertEqual(server.parse_filters(None), server.NO_FILTERS)
        self.assertEqual(server.parse_filters({}), server.NO_FILTERS)

    def test_accepts_ints_numeric_strings_and_blanks(self):
        f = server.parse_filters({"top_k": "3", "year_from": 2550, "year_to": ""})
        self.assertEqual(f, {"top_k": 3, "year_from": 2550, "year_to": None})

    def test_open_ended_and_single_year_ranges_are_valid(self):
        self.assertEqual(server.year_range_of(server.parse_filters({"year_to": 2480})), (None, 2480))
        self.assertEqual(server.year_range_of(server.parse_filters({"year_from": 2569, "year_to": 2569})), (2569, 2569))
        self.assertIsNone(server.year_range_of(server.parse_filters({"top_k": 4})))

    def test_rejects_bad_values(self):
        for raw in ({"top_k": 0}, {"top_k": server.MAX_FILTER_TOP_K + 1}, {"top_k": True}, {"top_k": 2.5},
                    {"top_k": "abc"}, {"year_from": 1999}, {"year_to": 3000},
                    {"year_from": 2560, "year_to": 2550}, ["not", "an", "object"]):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    server.parse_filters(raw)


class HandleGenerateFiltersTests(unittest.TestCase):
    """Filters reach the RAG card, are echoed back in the response metadata,
    and invalid ones are a 400 before any retrieval runs."""

    @patch("server.ollama_generate")
    def test_filters_forwarded_and_echoed(self, mock_gen):
        mock_gen.return_value = {"response": "answer"}
        rag = MagicMock()
        rag.retrieve_and_build_prompt.return_value = ("built prompt", [], {})
        h = make_handler(body={"model": "m", "prompt": "q", "filters": {"top_k": 4, "year_from": 2550}})
        h._handle_generate_rag(rag, "Advanced RAG")
        want = {"top_k": 4, "year_from": 2550, "year_to": None}
        rag.retrieve_and_build_prompt.assert_called_once_with("q", "m", want)
        status, obj = h._sent[0]
        self.assertEqual(status, 200)
        self.assertEqual(obj["filters"], want)

    def test_invalid_filters_return_400_without_retrieval(self):
        rag = MagicMock()
        h = make_handler(body={"model": "m", "prompt": "q", "filters": {"year_from": 2560, "year_to": 2550}})
        h._handle_generate_rag(rag, "Naive RAG")
        status, obj = h._sent[0]
        self.assertEqual(status, 400)
        self.assertIn("year_from", obj["error"])
        rag.retrieve_and_build_prompt.assert_not_called()


def _fake_module(**attrs):
    m = MagicMock()
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


class RagFilterPlumbingTests(unittest.TestCase):
    """Each RAG card turns filters into rag_pipeline's k / top_k / year_range.
    rag_pipeline's retrieval modules are replaced in sys.modules, so nothing
    heavy (faiss, sentence-transformers, indexes) is imported or loaded."""

    def setUp(self):
        prompts = _fake_module(GENERATION_SYSTEM_PROMPT="{context_block}|{question}",
                               format_context_block=lambda passages: str(len(passages)))
        self.modules = patch.dict(sys.modules, {"generation.prompts": prompts})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    @staticmethod
    def _passages(n):
        return [{"docid": str(i), "case_number": f"{i}/2560", "year": 2560, "score": 1.0 - i / 100} for i in range(n)]

    @patch("server.retrieval_models")
    def test_naive_uses_top_k_and_year_range(self, models):
        models._load_error = None
        search = MagicMock(return_value=self._passages(2))
        with patch.dict(sys.modules, {"retrieval.chunk_dense": _fake_module(chunk_search_doc_level=search)}):
            server.NaiveRag().retrieve_and_build_prompt("q", "m", {"top_k": 2, "year_from": 2550, "year_to": 2569})
            self.assertEqual(search.call_args.kwargs, {"k": 2, "year_range": (2550, 2569)})
            server.NaiveRag().retrieve_and_build_prompt("q", "m", server.NO_FILTERS)
            self.assertEqual(search.call_args.kwargs, {"k": server.NaiveRag.DEFAULT_TOP_K, "year_range": None})

    def test_advanced_overrides_top_k_without_mutating_preset(self):
        from rag_modules import ModuleConfig
        retrieve = MagicMock(return_value=self._passages(20))
        pipeline = _fake_module(retrieve=retrieve, generate_passages=lambda c, cfg: c[:cfg.top_k])
        rag = server.AdvancedRag()
        rag._cfg = ModuleConfig(name="advanced_rag", chunking=True, hybrid=True, rerank=True, top_k=10)
        rag._format_context_block = lambda passages: str(len(passages))
        rag._prompt_template = "{context_block}|{question}"
        with patch.object(rag, "_ensure_pipeline"), patch.dict(sys.modules, {"pipeline": pipeline}):
            _, passages, _ = rag.retrieve_and_build_prompt("q", "m", {"top_k": 3, "year_from": None, "year_to": 2500})
            self.assertEqual(len(passages), 3)
            self.assertEqual(retrieve.call_args.kwargs, {"year_range": (None, 2500)})
            self.assertEqual(rag._cfg.top_k, 10)  # the shared preset is untouched
            _, passages, _ = rag.retrieve_and_build_prompt("q", "m", server.NO_FILTERS)
            self.assertEqual(len(passages), 10)

    def test_modular_passes_year_range_per_sub_query_and_caps_final_k(self):
        from rag_modules import ModuleConfig
        hybrid = MagicMock(side_effect=lambda *a, **kw: self._passages(8))
        modules = {"retrieval.hybrid_fusion": _fake_module(hybrid_retrieve=hybrid),
                   "retrieval.rerank": _fake_module(rerank_candidates=lambda q, c, r: c)}
        rag = server.ModularRag()
        rag._cfg = ModuleConfig(name="modular_rag", chunking=True, hybrid=True, rerank=True,
                                rerank_pool_size=server.MODULAR_RERANK_POOL, top_k=server.MODULAR_FINAL_K)
        rag._ctx = MagicMock()
        rag._format_context_block = lambda passages: str(len(passages))
        rag._prompt_template = "{context_block}|{question}"
        with patch.object(rag, "_ensure_pipeline"), patch.object(rag, "_decompose", return_value=["a", "b"]), \
                patch.dict(sys.modules, modules):
            _, passages, extra = rag.retrieve_and_build_prompt("q", "m", {"top_k": 6, "year_from": 2560, "year_to": None})
            self.assertEqual(len(passages), 6)
            self.assertEqual(hybrid.call_count, 2)
            self.assertTrue(all(c.kwargs["year_range"] == (2560, None) for c in hybrid.call_args_list))
            _, passages, _ = rag.retrieve_and_build_prompt("q", "m", server.NO_FILTERS)
            self.assertEqual(len(passages), server.MODULAR_FINAL_K)


class DoGetRoutingTests(unittest.TestCase):
    def test_index_serves_index_html(self):
        h = make_handler(path="/")
        h._send_file = MagicMock()
        h.do_GET()
        h._send_file.assert_called_once_with("index.html", "text/html; charset=utf-8")

    def test_unknown_path_returns_404(self):
        h = make_handler(path="/nope")
        h.send_error = MagicMock()
        h.do_GET()
        h.send_error.assert_called_once_with(404, "Not found")

    @patch("server.ollama_request")
    def test_api_models_filters_out_embedding_models(self, mock_req):
        mock_req.return_value = {"models": [
            {"name": "gemma3:4b", "size": 100},
            {"name": "bge-m3-embed", "size": 50},
        ]}
        h = make_handler(path="/api/models")
        h.do_GET()
        status, obj = h._sent[0]
        self.assertEqual(status, 200)
        self.assertEqual([m["name"] for m in obj["models"]], ["gemma3:4b"])

    @patch("server.ollama_request")
    def test_api_models_ollama_down_returns_502(self, mock_req):
        mock_req.side_effect = ConnectionRefusedError("down")
        h = make_handler(path="/api/models")
        h.do_GET()
        status, _ = h._sent[0]
        self.assertEqual(status, 502)


ALL_INDEX_FILES = {"chunks": True, "docid_index": True, "chunk_embeddings": True,
                   "doc_sparse": True, "judgments_index": True}


@patch("server.index_files", return_value=ALL_INDEX_FILES)
class HealthTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(server.retrieval_models, "_load_error", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def get_health(self):
        h = make_handler(path="/api/health", user=None)
        h.do_GET()
        return h._sent[0]

    @patch("server.ollama_request")
    def test_all_ok_returns_200(self, mock_req, _files):
        mock_req.return_value = {"models": [{"name": "typhoon:4b"}, {"name": "bge-m3-embed"}]}
        status, obj = self.get_health()
        self.assertEqual(status, 200)
        self.assertTrue(obj["ok"] and obj["db"]["ok"] and obj["index"]["ok"] and obj["llm"]["ok"])
        self.assertEqual(obj["llm"]["models"], ["typhoon:4b"])
        self.assertEqual(obj["llm"]["num_ctx"], server.NUM_CTX)

    @patch("server.ollama_request", side_effect=ConnectionRefusedError("down"))
    def test_ollama_down_returns_503(self, _req, _files):
        status, obj = self.get_health()
        self.assertEqual(status, 503)
        self.assertFalse(obj["llm"]["ok"])
        self.assertIn("down", obj["llm"]["error"])
        self.assertTrue(obj["db"]["ok"])

    @patch("server.ollama_request", return_value={"models": [{"name": "bge-m3-embed"}]})
    def test_no_chat_model_returns_503(self, _req, _files):
        status, obj = self.get_health()
        self.assertEqual(status, 503)
        self.assertFalse(obj["llm"]["ok"])

    @patch("server.ollama_request", return_value={"models": [{"name": "typhoon:4b"}]})
    def test_missing_index_file_returns_503(self, _req, files):
        files.return_value = {**ALL_INDEX_FILES, "doc_sparse": False}
        status, obj = self.get_health()
        self.assertEqual(status, 503)
        self.assertFalse(obj["index"]["ok"])
        self.assertFalse(obj["index"]["files"]["doc_sparse"])

    @patch("server.ollama_request", return_value={"models": [{"name": "typhoon:4b"}]})
    def test_model_load_error_reported(self, _req, _files):
        server.retrieval_models._load_error = "out of memory"
        status, obj = self.get_health()
        self.assertEqual(status, 503)
        self.assertEqual(obj["index"]["error"], "out of memory")

    @patch("server.ollama_request", return_value={"models": [{"name": "typhoon:4b"}]})
    def test_db_failure_returns_503(self, _req, _files):
        with patch.object(server.get_store(), "ping", side_effect=RuntimeError("disk gone")):
            status, obj = self.get_health()
        self.assertEqual(status, 503)
        self.assertEqual(obj["db"], {"ok": False, "error": "disk gone"})


class WarmupTests(unittest.TestCase):
    """The GPU endpoint is pinged on login/page load so its cold start overlaps
    with the user typing; local models need no ping."""

    def setUp(self):
        self.rm = server.RetrievalModels()

    def test_noop_without_endpoint(self):
        self.assertFalse(self.rm.remote)
        self.rm.warmup_async()  # must not raise or start anything
        self.assertEqual(self.rm._last_warmup, 0.0)

    @patch("server.threading.Thread")
    def test_pings_endpoint_at_most_once_per_interval(self, thread):
        self.rm._remote_client = MagicMock()
        self.rm.warmup_async()
        self.rm.warmup_async()
        thread.assert_called_once()
        thread.call_args.kwargs["target"]()
        self.rm._remote_client.run.assert_called_once_with({"op": "warmup"})

    @patch("server.retrieval_models")
    def test_login_triggers_warmup(self, rm):
        get_store = server.get_store()
        try:
            get_store.create_user("warmup_user", "password123")
        except ValueError:
            pass
        h = make_handler(path="/api/auth/login", body={"username": "warmup_user", "password": "password123"})
        h.do_POST()
        self.assertEqual(h._sent[0][0], 200)
        rm.warmup_async.assert_called_once()


def ollama_ndjson(*objs):
    """Fake Ollama streaming response body (BytesIO iterates line by line)."""
    return io.BytesIO(b"".join(json.dumps(o).encode("utf-8") + b"\n" for o in objs))


def read_events(h):
    return [json.loads(line) for line in h.wfile.getvalue().decode("utf-8").splitlines() if line]


def make_stream_handler(path, body):
    h = make_handler(path=path, body=body)
    h.send_response = MagicMock()
    h.send_header = MagicMock()
    h.end_headers = MagicMock()
    return h


class StreamingTests(unittest.TestCase):
    """stream=True: NDJSON meta -> token... -> done, with pre-stream failures
    still mapped to plain JSON error statuses and mid-stream failures sent
    in-band as an error event."""

    def test_iter_ollama_stream_yields_tokens_then_stats(self):
        resp = ollama_ndjson({"response": "สวัส"}, {"response": "ดี"},
                             {"response": "", "done": True, "eval_count": 4, "eval_duration": 2_000_000_000})
        events = list(server.iter_ollama_stream(resp, "m", 0))
        self.assertEqual(events[:2], [("token", "สวัส"), ("token", "ดี")])
        kind, stats = events[2]
        self.assertEqual(kind, "done")
        self.assertEqual(stats["response"], "สวัสดี")
        self.assertEqual(stats["tokens_per_sec"], 2.0)

    def test_iter_ollama_stream_raises_on_truncated_stream(self):
        with self.assertRaises(RuntimeError):
            list(server.iter_ollama_stream(ollama_ndjson({"response": "a"}), "m", 0))

    @patch("server.ollama_open_stream")
    def test_rag_stream_sends_meta_tokens_done(self, mock_open):
        mock_open.return_value = (ollama_ndjson({"response": "ตอบ"}, {"done": True}), 0)
        rag = MagicMock()
        rag.retrieve_and_build_prompt.return_value = (
            "p", [{"case_number": "1/2500", "year": 2500, "score": 0.9, "docid": "1", "text": "t"}], {})
        h = make_stream_handler("/api/generate_naive", {"model": "m", "prompt": "q", "stream": True})
        h._handle_generate_rag(rag, "Naive RAG")
        h.send_response.assert_called_once_with(200)
        events = read_events(h)
        self.assertEqual([e["type"] for e in events], ["meta", "token", "done"])
        self.assertEqual(events[0]["retrieved"][0]["docid"], "1")
        self.assertEqual(events[2]["response"], "ตอบ")
        self.assertEqual(events[2]["label"], "Naive RAG")

    @patch("server.ollama_open_stream")
    def test_stream_ollama_down_is_plain_502(self, mock_open):
        mock_open.side_effect = urllib.error.URLError("refused")
        h = make_stream_handler("/api/generate", {"model": "m", "prompt": "q", "stream": True})
        h._handle_generate_nonrag()
        status, obj = h._sent[0]
        self.assertEqual(status, 502)
        self.assertIn("ollama serve", obj["error"])
        h.send_response.assert_not_called()

    @patch("server.ollama_open_stream")
    def test_mid_stream_failure_becomes_error_event(self, mock_open):
        mock_open.return_value = (ollama_ndjson({"response": "a"}, {"error": "model crashed"}), 0)
        h = make_stream_handler("/api/generate", {"model": "m", "prompt": "q", "stream": True})
        h._handle_generate_nonrag()
        events = read_events(h)
        self.assertEqual([e["type"] for e in events], ["meta", "token", "error"])
        self.assertIn("model crashed", events[-1]["error"])

    @patch("server.ollama_open_stream")
    def test_client_disconnect_closes_ollama_stream(self, mock_open):
        resp = ollama_ndjson({"response": "a"}, {"response": "b"}, {"done": True})
        mock_open.return_value = (resp, 0)
        h = make_stream_handler("/api/generate", {"model": "m", "prompt": "q", "stream": True})
        h.wfile = MagicMock()
        h.wfile.write.side_effect = ConnectionAbortedError("browser stopped")
        h._handle_generate_nonrag()  # must not raise
        self.assertTrue(resp.closed)


class CaseEndpointTests(unittest.TestCase):
    """GET /api/case/<docid>: the case viewer behind the sources list.
    case_store is mocked, so judgments_json/ is never touched."""

    @patch("server.case_store")
    def test_returns_case(self, mock_store):
        mock_store.get.return_value = {"docid": "123", "case_number": "1/2500", "long_text": "..."}
        h = make_handler(path="/api/case/123")
        h.do_GET()
        status, obj = h._sent[0]
        self.assertEqual(status, 200)
        self.assertEqual(obj["case_number"], "1/2500")
        mock_store.get.assert_called_once_with("123")

    @patch("server.case_store")
    def test_non_numeric_docid_returns_400_without_lookup(self, mock_store):
        h = make_handler(path="/api/case/..%2F..%2Fserver.py")
        h.do_GET()
        status, _ = h._sent[0]
        self.assertEqual(status, 400)
        mock_store.get.assert_not_called()

    @patch("server.case_store")
    def test_unknown_docid_returns_404(self, mock_store):
        mock_store.get.return_value = None
        h = make_handler(path="/api/case/999")
        h.do_GET()
        status, _ = h._sent[0]
        self.assertEqual(status, 404)

    @patch("server.case_store")
    def test_load_failure_returns_500(self, mock_store):
        mock_store.get.side_effect = FileNotFoundError("missing")
        h = make_handler(path="/api/case/123")
        h.do_GET()
        status, obj = h._sent[0]
        self.assertEqual(status, 500)
        self.assertIn("missing", obj["error"])


class DoPostRoutingTests(unittest.TestCase):
    def test_routes_advanced_path_to_advanced_rag(self):
        h = make_handler(path="/api/generate_advanced", body={"model": "m", "prompt": "q"})
        h._handle_generate_rag = MagicMock()
        h.do_POST()
        h._handle_generate_rag.assert_called_once_with(server.advanced_rag, "Advanced RAG")

    def test_routes_modular_path_to_modular_rag(self):
        h = make_handler(path="/api/generate_modular", body={"model": "m", "prompt": "q"})
        h._handle_generate_rag = MagicMock()
        h.do_POST()
        h._handle_generate_rag.assert_called_once_with(server.modular_rag, "Modular RAG")

    def test_unknown_path_returns_404(self):
        h = make_handler(path="/api/nope")
        h.send_error = MagicMock()
        h.do_POST()
        h.send_error.assert_called_once_with(404, "Not found")


if __name__ == "__main__":
    unittest.main()
