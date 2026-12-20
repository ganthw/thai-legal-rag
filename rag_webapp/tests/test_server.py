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
from unittest.mock import ANY, MagicMock, patch

import anyio
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["RAG_ENV_FILE"] = os.devnull  # ignore the developer's .env (RunPod settings)
import db  # noqa: E402
import server  # noqa: E402

TEST_USER = None  # the account api() logs in as by default; created in setUpModule


def setUpModule():
    # Never touch the real data/app.db: every test in this module shares a throwaway one.
    global _tmpdir, TEST_USER
    _tmpdir = tempfile.TemporaryDirectory()
    server._store = db.Store(Path(_tmpdir.name) / "test.db")
    TEST_USER = server._store.create_user("tester", "password1")


def tearDownModule():
    server._store = None
    _tmpdir.cleanup()


def api(user="default"):
    """TestClient for server.app, logged in as `user` through a real session
    cookie (None = anonymous; default = TEST_USER). Requests come from
    127.0.0.1, like the proxy's. Needs a throwaway store in server._store --
    it refuses to open the real data/app.db."""
    if server._store is None:
        raise RuntimeError("tests must set server._store to a throwaway db.Store first")
    client = TestClient(server.app, client=("127.0.0.1", 50000))
    user = TEST_USER if user == "default" else user
    if user is not None:
        client.cookies.set(server.SESSION_COOKIE, server.get_store().create_session(user["id"]))
    return client


def read_events(response):
    """The NDJSON events of a streamed reply."""
    return [json.loads(line) for line in response.text.splitlines() if line]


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

    @patch("server.ollama_generate_json")
    def test_drops_sections_the_question_did_not_name(self, mock_gen):
        mock_gen.return_value = {"sub_queries": ["โพสต์ว่าร้ายผิดตามมาตรา 345 แห่งประมวลกฎหมายอาญาหรือไม่",
                                                 "โพสต์ว่าร้ายผิดตามประมวลกฎหมายอาญาหรือไม่", "มาตรา 345"]}
        self.assertEqual(self.rag._decompose("โพสต์ว่าร้ายผิดหรือไม่", "m"),
                         ["โพสต์ว่าร้ายผิดตามประมวลกฎหมายอาญาหรือไม่"])


class HandleGenerateNonragTests(unittest.TestCase):
    """/api/generate -- the plain Non-RAG passthrough to Ollama."""

    def test_missing_model_returns_400(self):
        r = api().post("/api/generate", json={"prompt": "hi"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.json())

    def test_missing_prompt_returns_400(self):
        r = api().post("/api/generate", json={"model": "some-model"})
        self.assertEqual(r.status_code, 400)

    def test_invalid_json_body_returns_400(self):
        r = api().post("/api/generate", content=b"{not valid json", headers={"Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400)

    def test_non_object_body_returns_400(self):
        r = api().post("/api/generate", json=["model", "prompt"])
        self.assertEqual(r.status_code, 400)

    def test_oversized_body_returns_413(self):
        with patch("server.MAX_BODY_BYTES", 10):
            r = api().post("/api/generate", json={"model": "m", "prompt": "a long enough prompt"})
        self.assertEqual(r.status_code, 413)

    @patch("server.ollama_generate")
    def test_success_forwards_ollama_result(self, mock_gen):
        mock_gen.return_value = {"response": "answer", "model": "m", "elapsed_sec": 1.0,
                                  "tokens_per_sec": 10.0, "eval_count": 5, "prompt_eval_count": 3}
        r = api().post("/api/generate", json={"model": "m", "prompt": "hi"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["response"], "answer")

    @patch("server.ollama_generate")
    def test_ollama_down_returns_502_with_actionable_message(self, mock_gen):
        mock_gen.side_effect = ConnectionRefusedError("no server")
        r = api().post("/api/generate", json={"model": "m", "prompt": "hi"})
        self.assertEqual(r.status_code, 502)
        self.assertIn("ollama serve", r.json()["error"])

    @patch("server.ollama_generate")
    def test_ollama_http_error_returns_502(self, mock_gen):
        mock_gen.side_effect = urllib.error.HTTPError(
            "http://x", 500, "Internal Error", {}, io.BytesIO(b"boom"))
        r = api().post("/api/generate", json={"model": "m", "prompt": "hi"})
        self.assertEqual(r.status_code, 502)
        self.assertIn("500", r.json()["error"])


class HandleGenerateRagTests(unittest.TestCase):
    """Shared handler behind /api/generate_naive|advanced|modular: request
    validation, retrieval-failure and generation-failure error mapping, and
    and the numbered 'retrieved' list shown to the user."""

    @staticmethod
    def _fake_rag(passages, extra=None):
        rag = MagicMock()
        rag.retrieve_and_build_prompt.return_value = ("built prompt", passages, extra or {})
        return rag

    @staticmethod
    def _post(rag, body, path="/api/generate_naive", target="server.naive_rag"):
        with patch(target, rag):
            return api().post(path, json=body)

    def test_missing_fields_returns_400(self):
        r = self._post(self._fake_rag([]), {"model": "m"})
        self.assertEqual(r.status_code, 400)

    def test_retrieval_failure_returns_502(self):
        rag = MagicMock()
        rag.retrieve_and_build_prompt.side_effect = RuntimeError("retriever failed to load")
        r = self._post(rag, {"model": "m", "prompt": "q"})
        self.assertEqual(r.status_code, 502)
        self.assertIn("retriever failed to load", r.json()["error"])

    @patch("server.ollama_generate")
    def test_generation_failure_returns_502(self, mock_gen):
        mock_gen.side_effect = ConnectionRefusedError("down")
        rag = self._fake_rag([{"case_number": "1/2500", "year": 2500, "score": 0.9}])
        r = self._post(rag, {"model": "m", "prompt": "q"})
        self.assertEqual(r.status_code, 502)

    @patch("server.ollama_generate")
    def test_sources_carry_the_prompt_number(self, mock_gen):
        # The page matches an answer's [n] to a source by `n`: every passage in the
        # prompt is listed, also a case number the corpus holds twice.
        mock_gen.return_value = {"response": "answer"}
        passages = [
            {"case_number": "1/2500", "year": 2500, "score": 0.9},
            {"case_number": "1/2500", "year": 2500, "score": 0.7},  # dup docid, same case_number
            {"case_number": "2/2510", "year": 2510, "score": 0.5},
        ]
        r = self._post(self._fake_rag(passages), {"model": "m", "prompt": "q"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual([(x["n"], x["case_number"]) for x in r.json()["retrieved"]],
                         [(1, "1/2500"), (2, "1/2500"), (3, "2/2510")])

    @patch("server.ollama_generate")
    def test_an_answer_at_the_token_cap_is_marked_cut_off(self, mock_gen):
        cap = server.GEN_OPTIONS["num_predict"]
        for tokens, cut in ((cap, True), (cap - 1, False)):
            mock_gen.return_value = {"response": "answer", "eval_count": tokens}
            self.assertIs(self._post(self._fake_rag([]), {"model": "m", "prompt": "q"}).json()["cut_off"], cut)

    @patch("server.ollama_generate")
    def test_retrieved_carries_docid_and_matched_text(self, mock_gen):
        mock_gen.return_value = {"response": "answer"}
        passages = [{"case_number": "1/2500", "year": 2500, "score": 0.9, "docid": "123", "text": "chunk"}]
        obj = self._post(self._fake_rag(passages), {"model": "m", "prompt": "q"}).json()
        self.assertEqual(obj["retrieved"][0]["docid"], "123")
        self.assertEqual(obj["retrieved"][0]["text"], "chunk")

    @patch("server.ollama_generate")
    def test_extra_fields_and_label_merged_into_response(self, mock_gen):
        mock_gen.return_value = {"response": "answer"}
        rag = self._fake_rag([], extra={"sub_queries": ["a", "b"]})
        r = self._post(rag, {"model": "m", "prompt": "q"}, "/api/generate_modular", "server.modular_rag")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["sub_queries"], ["a", "b"])
        self.assertEqual(r.json()["label"], "Advanced RAG + Decomposition")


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
        with patch("server.advanced_rag", rag):
            r = api().post("/api/generate_advanced",
                           json={"model": "m", "prompt": "q", "filters": {"top_k": 4, "year_from": 2550}})
        want = {"top_k": 4, "year_from": 2550, "year_to": None}
        rag.retrieve_and_build_prompt.assert_called_once_with("q", "m", want)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["filters"], want)

    def test_invalid_filters_return_400_without_retrieval(self):
        rag = MagicMock()
        with patch("server.naive_rag", rag):
            r = api().post("/api/generate_naive",
                           json={"model": "m", "prompt": "q", "filters": {"year_from": 2560, "year_to": 2550}})
        self.assertEqual(r.status_code, 400)
        self.assertIn("year_from", r.json()["error"])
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


def _hit(docid, score, number=None):
    return {"docid": docid, "case_number": number or f"{docid}/2560", "year": 2560, "law": "", "text": "t",
            "section": "facts", "score": score}


@patch("chat.named_cases")
@patch("chat.retrieve")
class CardSearchTests(unittest.TestCase):
    """Advanced and Modular search the way the chat does (server.find_cases):
    chat.retrieve with hybrid+rerank, the question's มาตรา and case numbers,
    repeated records dropped, headnotes in the prompt. Retrieval itself and
    the judgment files are mocked."""

    def setUp(self):
        records = {str(i): {"short_text": f"หลักกฎหมายคดี {i}"} for i in range(20)}
        records["2"] = records["1"]  # docid 2 = docid 1 typed twice (same number in test_drops_repeats)
        get = patch.object(server.case_store, "get", side_effect=records.get)
        get.start()
        self.addCleanup(get.stop)

    def test_advanced_top_k_year_range_and_headnotes(self, retrieve, named):
        retrieve.return_value = [_hit(str(i), 1.0 - i / 100) for i in range(15)]
        prompt, passages, extra = server.AdvancedRag().retrieve_and_build_prompt(
            "q", "m", {"top_k": 3, "year_from": None, "year_to": 2500})
        self.assertEqual(len(passages), 3)
        self.assertEqual(retrieve.call_args.args[:4], (["q"], server.HYBRID_RERANK, 3 + server.chat_mod.REPEAT_SLACK,
                                                       (None, 2500)))
        self.assertEqual(retrieve.call_args.kwargs, {"citations": []})
        self.assertIn("บทสรุปย่อของคดี: หลักกฎหมายคดี 0", prompt)
        self.assertIn("ส่วนที่ค้นเจอ (คำฟ้องและคำให้การ): t", prompt)
        self.assertEqual(extra, {})
        named.assert_not_called()
        _, passages, _ = server.AdvancedRag().retrieve_and_build_prompt("q", "m", server.NO_FILTERS)
        self.assertEqual(len(passages), server.AdvancedRag.DEFAULT_TOP_K)

    def test_every_card_defaults_to_the_same_top_k(self, retrieve, named):
        """One default for all three RAG cards, so ratings compare retrieval methods, not context sizes."""
        self.assertEqual({server.NaiveRag.DEFAULT_TOP_K, server.AdvancedRag.DEFAULT_TOP_K, server.MODULAR_FINAL_K},
                         {server.CARD_TOP_K})
        self.assertEqual(server.CARD_TOP_K, 5)

    def test_drops_repeats(self, retrieve, named):
        retrieve.return_value = [_hit("1", 0.9, "5/2560"), _hit("2", 0.8, "5/2560"), _hit("3", 0.7), _hit("4", 0.6)]
        _, passages, _ = server.AdvancedRag().retrieve_and_build_prompt("q", "m", dict(server.NO_FILTERS, top_k=3))
        self.assertEqual([p["docid"] for p in passages], ["1", "3", "4"])

    def test_named_case_first_and_missing_one_told(self, retrieve, named):
        retrieve.return_value = [_hit("3", 0.9), _hit("4", 0.8)]
        named.return_value = ([dict(_hit("7", 1.0, "52/2567"), named=True)], ["1/2500"])
        question = "ฎีกาที่ 52/2567 กับ ฎ.1/2500 ต่างกันอย่างไร"
        prompt, passages, extra = server.AdvancedRag().retrieve_and_build_prompt(question, "m", server.NO_FILTERS)
        self.assertEqual([p["docid"] for p in passages], ["7", "3", "4"])
        self.assertEqual(named.call_args.args[:2], (["52/2567", "1/2500"], question))
        self.assertEqual(extra["missing_cases"], ["1/2500"])
        self.assertIn("ไม่พบ คำพิพากษาศาลฎีกาที่ 1/2500 ในฐานข้อมูล", prompt)

    def test_modular_sub_queries_keep_the_section(self, retrieve, named):
        retrieve.return_value = [_hit(str(i), 1.0 - i / 100) for i in range(8)]
        rag = server.ModularRag()
        with patch.object(rag, "_decompose", return_value=["หลอกขายของ", "ป.อ. มาตรา 341 องค์ประกอบ"]):
            _, passages, extra = rag.retrieve_and_build_prompt("ขายของแล้วไม่ส่ง ผิด ป.อ. มาตรา 341 ไหม", "m",
                                                               {"top_k": None, "year_from": 2560, "year_to": None})
        self.assertEqual(len(passages), server.MODULAR_FINAL_K)
        self.assertEqual(retrieve.call_args.args[0], ["หลอกขายของ ป.อ. มาตรา 341", "ป.อ. มาตรา 341 องค์ประกอบ"])
        self.assertEqual(retrieve.call_args.args[3], (2560, None))
        self.assertEqual(retrieve.call_args.kwargs, {"citations": [("ป.อ.", "341")]})
        self.assertEqual(extra["sub_queries"], ["หลอกขายของ", "ป.อ. มาตรา 341 องค์ประกอบ"])
        self.assertEqual(extra["search_queries"], ["หลอกขายของ ป.อ. มาตรา 341", "ป.อ. มาตรา 341 องค์ประกอบ"])
        self.assertEqual(extra["citations"], [("ป.อ.", "341")])


class DoGetRoutingTests(unittest.TestCase):
    def test_index_serves_index_html(self):
        for path in ("/", "/index.html"):
            with self.subTest(path=path):
                r = api(None).get(path)
                self.assertEqual(r.status_code, 200)
                self.assertTrue(r.headers["content-type"].startswith("text/html"))
                self.assertEqual(r.headers["cache-control"], "no-cache")

    def test_unknown_path_returns_404(self):
        for path in ("/nope", "/.env", "/.git/config", "/server.py", "/data/app.db", "/api/nope"):
            with self.subTest(path=path):
                r = api().get(path)
                self.assertEqual(r.status_code, 404)
                self.assertEqual(r.json(), {"error": "Not found"})

    def test_no_api_docs_exposed(self):
        for path in ("/docs", "/redoc", "/openapi.json"):
            with self.subTest(path=path):
                self.assertEqual(api(None).get(path).status_code, 404)

    @patch("server.ollama_request")
    def test_api_models_filters_out_embedding_models(self, mock_req):
        mock_req.return_value = {"models": [
            {"name": "gemma3:4b", "size": 100},
            {"name": "bge-m3-embed", "size": 50},
        ]}
        r = api(None).get("/api/models")
        self.assertEqual(r.status_code, 200)
        self.assertEqual([m["name"] for m in r.json()["models"]], ["gemma3:4b"])

    @patch("server.ollama_request")
    def test_api_models_ollama_down_returns_502(self, mock_req):
        mock_req.side_effect = ConnectionRefusedError("down")
        self.assertEqual(api(None).get("/api/models").status_code, 502)


ALL_INDEX_FILES = {"chunks": True, "docid_index": True, "chunk_embeddings": True,
                   "doc_sparse": True, "judgments_index": True}


@patch("server.index_files", return_value=ALL_INDEX_FILES)
class HealthTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(server.retrieval_models, "_load_error", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def get_health(self):
        r = api(None).get("/api/health")  # public
        return r.status_code, r.json()

    @patch("server.ollama_request")
    def test_all_ok_returns_200(self, mock_req, _files):
        mock_req.return_value = {"models": [{"name": "typhoon:4b"}, {"name": "bge-m3-embed"}]}
        status, obj = self.get_health()
        self.assertEqual(status, 200)
        self.assertTrue(obj["ok"] and obj["db"]["ok"] and obj["index"]["ok"] and obj["llm"]["ok"])
        self.assertEqual(obj["llm"]["models"], ["typhoon:4b"])
        self.assertEqual(obj["llm"]["num_ctx"], server.NUM_CTX)

    @patch("server.ollama_request", return_value={"models": [{"name": "typhoon:4b"}]})
    def test_reports_release_version(self, _req, _files):
        with patch("server.APP_VERSION", "v9.9.9"):
            status, obj = self.get_health()
        self.assertEqual(status, 200)
        self.assertEqual(obj["version"], "v9.9.9")

    def test_read_version(self, _files):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "VERSION"
            self.assertEqual(server.read_version(path), "dev")  # no file = a git checkout
            path.write_text("v2.0.1 abc1234\n", encoding="utf-8")
            self.assertEqual(server.read_version(path), "v2.0.1")
            path.write_text("", encoding="utf-8")
            self.assertEqual(server.read_version(path), "dev")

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
        r = api(None).post("/api/auth/login", json={"username": "tester", "password": "password1"})
        self.assertEqual(r.status_code, 200)
        rm.warmup_async.assert_called_once()


def ollama_ndjson(*objs):
    """Fake Ollama streaming response body (BytesIO iterates line by line)."""
    return io.BytesIO(b"".join(json.dumps(o).encode("utf-8") + b"\n" for o in objs))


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
        with patch("server.naive_rag", rag):
            r = api().post("/api/generate_naive", json={"model": "m", "prompt": "q", "stream": True})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("application/x-ndjson"))
        events = read_events(r)
        self.assertEqual([e["type"] for e in events], ["meta", "token", "done"])
        self.assertEqual(events[0]["retrieved"][0]["docid"], "1")
        self.assertEqual(events[2]["response"], "ตอบ")
        self.assertEqual(events[2]["label"], "Naive RAG")

    @patch("server.ollama_open_stream")
    def test_stream_ollama_down_is_plain_502(self, mock_open):
        mock_open.side_effect = urllib.error.URLError("refused")
        r = api().post("/api/generate", json={"model": "m", "prompt": "q", "stream": True})
        self.assertEqual(r.status_code, 502)
        self.assertIn("ollama serve", r.json()["error"])

    @patch("server.ollama_open_stream")
    def test_mid_stream_failure_becomes_error_event(self, mock_open):
        mock_open.return_value = (ollama_ndjson({"response": "a"}, {"error": "model crashed"}), 0)
        r = api().post("/api/generate", json={"model": "m", "prompt": "q", "stream": True})
        events = read_events(r)
        self.assertEqual([e["type"] for e in events], ["meta", "token", "error"])
        self.assertIn("model crashed", events[-1]["error"])

    def test_client_disconnect_closes_ollama_stream(self):
        resp = ollama_ndjson({"response": "a"}, {"response": "b"}, {"done": True})
        events = server.generation_events(resp, "m", 0, {}, "compare_nonrag")
        self.assertEqual([next(events)["type"], next(events)["type"]], ["meta", "token"])
        events.close()  # what the response does when the browser goes away
        self.assertTrue(resp.closed)

    def test_response_closes_the_generator_when_it_ends_early(self):
        closed = []

        def events():
            try:
                yield {"type": "token", "text": "a"}
                yield {"type": "token", "text": "b"}
            finally:
                closed.append(True)

        async def read_one_line_then_stop():
            lines = server._ndjson_lines(events(), None)
            first = await lines.__anext__()
            await lines.aclose()
            return first

        self.assertEqual(json.loads(anyio.run(read_one_line_then_stop)), {"type": "token", "text": "a"})
        self.assertEqual(closed, [True])

    def test_every_stream_step_runs_as_the_requesting_user(self):
        seen = []

        def events():
            seen.append(server._current_user_id.get())
            yield {"type": "token", "text": "a"}
            seen.append(server._current_user_id.get())

        async def read_all():
            return [line async for line in server._ndjson_lines(events(), 42)]

        anyio.run(read_all)
        self.assertEqual(seen, [42, 42])
        self.assertIsNone(server._current_user_id.get())


class CaseEndpointTests(unittest.TestCase):
    """GET /api/case/<docid>: the case viewer behind the sources list.
    case_store is mocked, so judgments_json/ is never touched."""

    @patch("server.case_store")
    def test_returns_case(self, mock_store):
        mock_store.get.return_value = {"docid": "123", "case_number": "1/2500", "long_text": "..."}
        r = api().get("/api/case/123")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["case_number"], "1/2500")
        mock_store.get.assert_called_once_with("123")

    @patch("server.case_store")
    def test_non_numeric_docid_returns_400_without_lookup(self, mock_store):
        for path in ("/api/case/..%2F..%2Fserver.py", "/api/case/abc", "/api/case/1/2"):
            with self.subTest(path=path):
                self.assertEqual(api().get(path).status_code, 400)
        mock_store.get.assert_not_called()

    @patch("server.case_store")
    def test_unknown_docid_returns_404(self, mock_store):
        mock_store.get.return_value = None
        self.assertEqual(api().get("/api/case/999").status_code, 404)

    @patch("server.case_store")
    def test_load_failure_returns_500(self, mock_store):
        mock_store.get.side_effect = FileNotFoundError("missing")
        r = api().get("/api/case/123")
        self.assertEqual(r.status_code, 500)
        self.assertIn("missing", r.json()["error"])


class DoPostRoutingTests(unittest.TestCase):
    @patch("server.generate_rag", return_value={"response": "x"})
    def test_routes_each_card_to_its_rag(self, generate_rag):
        # the 4th card was renamed from "Modular RAG"; its llm_usage source stays compare_modular
        for path, rag, label, source in (
                ("/api/generate_naive", "naive_rag", "Naive RAG", "compare_naive"),
                ("/api/generate_advanced", "advanced_rag", "Advanced RAG", "compare_advanced"),
                ("/api/generate_modular", "modular_rag", "Advanced RAG + Decomposition", "compare_modular")):
            with self.subTest(path=path):
                self.assertEqual(api().post(path, json={"model": "m", "prompt": "q"}).status_code, 200)
                generate_rag.assert_called_with(getattr(server, rag), label, source, ANY, ANY)

    def test_unknown_path_returns_404(self):
        self.assertEqual(api().post("/api/nope", json={}).status_code, 404)


if __name__ == "__main__":
    unittest.main()
