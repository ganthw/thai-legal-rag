"""
Unit tests for accounts (db.py + /api/auth/*), per-account comparison
history (/api/history) and the chat page (chat.py + /api/chats/*).

Like test_server.py: no Ollama, no retrieval models, no real data/app.db --
each test class gets a fresh throwaway SQLite file, and the LLM / retrieval
calls are mocked at server.ollama_generate_json, server.ollama_open_stream,
server.modular_rag._decompose and chat.retrieve.

Run from rag_webapp/:
    python -m unittest discover -s tests -v
"""
import json
import io
import os
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["RAG_ENV_FILE"] = os.devnull  # ignore the developer's .env (RunPod settings)
import server  # noqa: E402  (first: puts rag_pipeline/src on sys.path for chat.py)
import chat as chat_mod  # noqa: E402
import db  # noqa: E402
from test_server import make_handler, make_stream_handler, ollama_ndjson, read_events  # noqa: E402


class FreshStoreTestCase(unittest.TestCase):
    """Each test runs against its own empty database."""

    def setUp(self):
        fast_hash = patch("db.PBKDF2_ITERATIONS", 1000)  # real count is deliberately slow; not what's under test
        fast_hash.start()
        self.addCleanup(fast_hash.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.store = db.Store(Path(self._tmp.name) / "app.db")
        self._old_store = server._store
        server._store = self.store
        self.alice = self.store.create_user("alice", "secret1")
        self.bob = self.store.create_user("bob", "secret2")

    def tearDown(self):
        server._store = self._old_store
        self._tmp.cleanup()


def anon_handler(path, body=None, cookie=None):
    """Handler that resolves the session from its Cookie header for real."""
    h = make_handler(path=path, body=body)
    del h._current_user  # back to Handler._current_user -> the session store
    if cookie:
        h.headers["Cookie"] = cookie
    h._sent_headers = []
    h._send_json = MagicMock(side_effect=lambda obj, status=200, headers=None: (
        h._sent.append((status, obj)), h._sent_headers.append(headers or {})))
    h.send_error = MagicMock()
    return h


# ---------------------------------------------------------------- db.py

class StoreTests(FreshStoreTestCase):
    def test_usernames_are_unique_case_insensitively(self):
        with self.assertRaises(ValueError):
            self.store.create_user("ALICE", "another1")

    def test_credentials_are_validated(self):
        for username, password in (("ab", "secret1"), ("has space", "secret1"), ("carol", "123"), (None, "x")):
            with self.subTest(username=username), self.assertRaises(ValueError):
                self.store.create_user(username, password)

    def test_password_is_hashed_and_verified(self):
        self.assertEqual(self.store.verify_user("alice", "secret1"), self.alice)
        self.assertIsNone(self.store.verify_user("alice", "wrong"))
        self.assertIsNone(self.store.verify_user("nobody", "secret1"))
        with self.store._connect() as conn:
            row = conn.execute("SELECT pw_hash FROM users WHERE id = ?", (self.alice["id"],)).fetchone()
        self.assertNotIn("secret1", row["pw_hash"])

    def test_sessions_resolve_expire_and_delete(self):
        token = self.store.create_session(self.alice["id"])
        self.assertEqual(self.store.user_for_session(token), self.alice)
        self.assertIsNone(self.store.user_for_session("not-a-token"))
        with patch("db.time.time", return_value=time.time() + db.SESSION_TTL_SEC + 1):
            self.assertIsNone(self.store.user_for_session(token))
        self.store.delete_session(token)
        self.assertIsNone(self.store.user_for_session(token))

    def test_compare_runs_are_per_user(self):
        run = {"model": "m", "prompt": "q", "results": {"nonrag": {"response": "a"}}, "filters": {"top_k": 3}}
        rid = self.store.add_compare_run(self.alice["id"], run, ts=100.0)
        self.store.add_compare_run(self.alice["id"], dict(run, prompt="newer"), ts=200.0)
        runs = self.store.list_compare_runs(self.alice["id"])
        self.assertEqual([r["prompt"] for r in runs], ["newer", "q"])
        self.assertEqual(runs[1]["results"], run["results"])
        self.assertEqual(self.store.list_compare_runs(self.bob["id"]), [])
        self.assertFalse(self.store.delete_compare_run(self.bob["id"], rid))
        self.assertTrue(self.store.delete_compare_run(self.alice["id"], rid))

    def test_chats_messages_and_cascade(self):
        chat = self.store.create_chat(self.alice["id"], "แชทใหม่", {"modules": {"rerank": False}})
        self.store.add_message(chat["id"], "user", "สวัสดี")
        self.store.add_message(chat["id"], "assistant", "สวัสดีครับ", {"route": {"need_retrieval": False}})
        got = self.store.get_chat(self.alice["id"], chat["id"])
        self.assertEqual([m["role"] for m in got["messages"]], ["user", "assistant"])
        self.assertEqual(got["messages"][1]["meta"]["route"]["need_retrieval"], False)
        self.assertIsNone(self.store.get_chat(self.bob["id"], chat["id"]))
        self.assertFalse(self.store.update_chat(self.bob["id"], chat["id"], title="x"))
        self.assertTrue(self.store.delete_chat(self.alice["id"], chat["id"]))
        with self.store._connect() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0], 0)


# ---------------------------------------------------------------- auth + gate

class AuthTests(FreshStoreTestCase):
    def test_register_logs_in_with_httponly_cookie(self):
        h = anon_handler("/api/auth/register", {"username": "carol", "password": "secret3"})
        h.do_POST()
        status, obj = h._sent[0]
        self.assertEqual(status, 200)
        self.assertEqual(obj["user"]["username"], "carol")
        cookie = h._sent_headers[0]["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        token = cookie.split(";")[0].split("=", 1)[1]
        self.assertEqual(self.store.user_for_session(token)["username"], "carol")

    def test_register_rejects_taken_name(self):
        h = anon_handler("/api/auth/register", {"username": "alice", "password": "whatever1"})
        h.do_POST()
        self.assertEqual(h._sent[0][0], 400)

    def test_login_and_me(self):
        h = anon_handler("/api/auth/login", {"username": "alice", "password": "secret1"})
        h.do_POST()
        self.assertEqual(h._sent[0][0], 200)
        cookie = h._sent_headers[0]["Set-Cookie"].split(";")[0]
        me = anon_handler("/api/auth/me", cookie=cookie)
        me.do_GET()
        self.assertEqual(me._sent[0], (200, {"user": self.alice}))

    def test_wrong_password_is_401(self):
        h = anon_handler("/api/auth/login", {"username": "alice", "password": "nope"})
        h.do_POST()
        self.assertEqual(h._sent[0][0], 401)

    def test_logout_ends_session_and_clears_cookie(self):
        token = self.store.create_session(self.alice["id"])
        h = anon_handler("/api/auth/logout", {}, cookie=f"{server.SESSION_COOKIE}={token}")
        h.do_POST()
        self.assertIn("Max-Age=0", h._sent_headers[0]["Set-Cookie"])
        self.assertIsNone(self.store.user_for_session(token))

    def test_api_needs_login_except_auth_and_models(self):
        for method, path in (("GET", "/api/history"), ("GET", "/api/chats"), ("GET", "/api/case/1"),
                             ("POST", "/api/generate"), ("POST", "/api/chats"), ("DELETE", "/api/history")):
            with self.subTest(path=path):
                h = anon_handler(path, {})
                getattr(h, "do_" + method)()
                self.assertEqual(h._sent[0][0], 401)
        with patch("server.ollama_request", return_value={"models": []}):
            h = anon_handler("/api/models")
            h.do_GET()
            self.assertEqual(h._sent[0][0], 200)

    def test_page_and_chat_script_are_public(self):
        # i18n.js loads before login: the login screen is translated too.
        for path in ("/", "/chat.js", "/i18n.js"):
            h = anon_handler(path)
            h._send_file = MagicMock()
            h.do_GET()
            h._send_file.assert_called_once()


# ---------------------------------------------------------------- comparison history API

class DeploySettingsTests(FreshStoreTestCase):
    """Secure cookie, proxy client IP and rate limits (all off by default)."""

    def test_cookie_secure_only_when_enabled(self):
        for secure in (False, True):
            with self.subTest(secure=secure), patch("server.SECURE_COOKIE", secure):
                h = anon_handler("/api/auth/login", {"username": "alice", "password": "secret1"})
                h.do_POST()
                self.assertEqual("; Secure" in h._sent_headers[0]["Set-Cookie"], secure)

    def test_registration_can_be_closed(self):
        with patch("server.REGISTRATION_CLOSED", True):
            cfg = anon_handler("/api/auth/config")
            cfg.do_GET()
            self.assertEqual(cfg._sent[0], (200, {"registration_open": False}))
            h = anon_handler("/api/auth/register", {"username": "carol", "password": "secret3"})
            h.do_POST()
            self.assertEqual(h._sent[0][0], 403)
            self.assertIsNone(self.store.verify_user("carol", "secret3"))
            login = anon_handler("/api/auth/login", {"username": "alice", "password": "secret1"})
            login.do_POST()  # existing accounts still log in
            self.assertEqual(login._sent[0][0], 200)

    def test_set_password_logs_user_out(self):
        token = self.store.create_session(self.alice["id"])
        self.assertTrue(self.store.set_password("alice", "newsecret"))
        self.assertIsNone(self.store.user_for_session(token))
        self.assertIsNone(self.store.verify_user("alice", "secret1"))
        self.assertEqual(self.store.verify_user("alice", "newsecret"), self.alice)
        self.assertFalse(self.store.set_password("nobody", "whatever1"))

    def test_manage_users_cli(self):
        import manage_users
        with patch("db.Store", return_value=self.store), patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(manage_users.main(["add", "carol"]), 0)
            password = out.getvalue().split("password: ")[1].strip()
            self.assertEqual(len(password), 12)
            self.assertEqual(self.store.verify_user("carol", password)["username"], "carol")
            self.assertEqual(manage_users.main(["list"]), 0)
            self.assertIn("carol", out.getvalue())
        with patch("db.Store", return_value=self.store), patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(manage_users.main(["add", "carol"]), 1)  # taken
            self.assertEqual(manage_users.main(["passwd", "nobody"]), 1)

    def test_client_ip_trusts_forwarded_for_only_behind_proxy(self):
        h = anon_handler("/api/auth/login")
        h.headers["X-Forwarded-For"] = "6.6.6.6, 203.0.113.9"
        with patch("server.TRUST_PROXY", False):
            self.assertEqual(h._client_ip(), "127.0.0.1")
        with patch("server.TRUST_PROXY", True):
            self.assertEqual(h._client_ip(), "203.0.113.9")

    def test_rate_limiter_window(self):
        rl = server.RateLimiter(2, 60)
        self.assertEqual(rl.allow("k", now=0), (True, 0))
        self.assertEqual(rl.allow("k", now=10), (True, 0))
        self.assertEqual(rl.allow("k", now=20), (False, 41))
        self.assertTrue(rl.allow("other", now=20)[0])
        self.assertTrue(rl.allow("k", now=61)[0])  # the first hit has left the window
        self.assertTrue(server.RateLimiter(0, 60).allow("k")[0])  # 0 = off

    def test_login_attempts_limited_per_ip(self):
        with patch("server.auth_limiter", server.RateLimiter(2, 600)):
            statuses = []
            for _ in range(3):
                h = anon_handler("/api/auth/login", {"username": "alice", "password": "nope"})
                h.do_POST()
                statuses.append(h._sent[0][0])
            self.assertEqual(statuses, [401, 401, 429])
            self.assertIn("Retry-After", h._sent_headers[0])

    def test_llm_requests_limited_per_user(self):
        with patch("server.llm_limiter", server.RateLimiter(1, 600)), \
                patch.object(server.Handler, "_handle_generate_nonrag") as gen:
            first = make_handler("/api/generate", {"prompt": "x"}, user=self.alice)
            first.do_POST()
            second = make_handler("/api/generate", {"prompt": "x"}, user=self.alice)
            second.do_POST()
            other = make_handler("/api/generate", {"prompt": "x"}, user=self.bob)
            other.do_POST()
            self.assertEqual(gen.call_count, 2)
            self.assertEqual(second._sent[0][0], 429)
            history = make_handler("/api/history", {"model": "m", "prompt": "p", "results": {}}, user=self.alice)
            history.do_POST()  # non-LLM routes aren't counted
            self.assertEqual(history._sent[0][0], 200)


class HistoryApiTests(FreshStoreTestCase):
    RUN = {"model": "m", "prompt": "q", "filters": {"top_k": 3, "year_from": None, "year_to": None},
           "results": {"nonrag": {"response": "a"}}}

    def test_add_list_delete(self):
        h = make_handler("/api/history", self.RUN, user=self.alice)
        h.do_POST()
        rid = h._sent[0][1]["id"]
        h = make_handler("/api/history", user=self.alice)
        h.do_GET()
        runs = h._sent[0][1]["runs"]
        self.assertEqual([r["id"] for r in runs], [rid])
        self.assertEqual(runs[0]["filters"]["top_k"], 3)
        h = make_handler(f"/api/history/{rid}", user=self.bob)
        h.do_DELETE()
        self.assertEqual(h._sent[0][0], 404)  # not bob's
        h = make_handler(f"/api/history/{rid}", user=self.alice)
        h.do_DELETE()
        self.assertEqual(h._sent[0][0], 200)

    def test_rejects_malformed_run(self):
        for bad in ({"model": "m", "prompt": "", "results": {}}, {"model": "m", "prompt": "q", "results": []},
                    {"model": "m", "prompt": "q", "results": {}, "ts": "yesterday"}):
            with self.subTest(bad=bad):
                h = make_handler("/api/history", bad, user=self.alice)
                h.do_POST()
                self.assertEqual(h._sent[0][0], 400)

    def test_import_keeps_timestamps_and_is_all_or_nothing(self):
        h = make_handler("/api/history/import", {"runs": [dict(self.RUN, ts=10.0), {"model": "m"}]}, user=self.alice)
        h.do_POST()
        self.assertEqual(h._sent[0][0], 400)
        self.assertEqual(self.store.list_compare_runs(self.alice["id"]), [])
        h = make_handler("/api/history/import", {"runs": [dict(self.RUN, ts=10.0), dict(self.RUN, ts=20.0)]},
                         user=self.alice)
        h.do_POST()
        self.assertEqual(h._sent[0][1], {"imported": 2})
        self.assertEqual([r["ts"] for r in self.store.list_compare_runs(self.alice["id"])], [20.0, 10.0])

    def test_clear(self):
        self.store.add_compare_run(self.alice["id"], self.RUN)
        self.store.add_compare_run(self.bob["id"], self.RUN)
        h = make_handler("/api/history", user=self.alice)
        h.do_DELETE()
        self.assertEqual(self.store.list_compare_runs(self.alice["id"]), [])
        self.assertEqual(len(self.store.list_compare_runs(self.bob["id"])), 1)


# ---------------------------------------------------------------- chat.py logic

class ChatLogicTests(unittest.TestCase):
    def test_parse_modules_defaults_and_validation(self):
        self.assertEqual(chat_mod.parse_modules(None), chat_mod.DEFAULT_MODULES)
        self.assertEqual(chat_mod.parse_modules({"rerank": False})["rerank"], False)
        for bad in ({"rerank": "no"}, {"magic": True}, ["router"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                chat_mod.parse_modules(bad)

    def test_route_uses_llm_decision(self):
        gen = MagicMock(return_value={"need_retrieval": True, "query": "ครอบครองปรปักษ์ที่ดินมือเปล่า", "reason": "ถามต่อ"})
        out = chat_mod.route("แล้วที่ดินมือเปล่าล่ะ", [{"role": "user", "content": "ครอบครองปรปักษ์"}], "m", gen)
        self.assertEqual(out, {"need_retrieval": True, "query": "ครอบครองปรปักษ์ที่ดินมือเปล่า", "reason": "ถามต่อ",
                               "by": "llm"})
        self.assertIn("ผู้ใช้: ครอบครองปรปักษ์", gen.call_args.args[1])  # the conversation reaches the router

    def test_route_no_retrieval_has_empty_query(self):
        gen = MagicMock(return_value={"need_retrieval": False, "query": "x", "reason": "ทักทาย"})
        out = chat_mod.route("สวัสดี", [], "m", gen)
        self.assertEqual((out["need_retrieval"], out["query"]), (False, ""))

    def test_route_falls_back_to_searching_on_bad_output(self):
        for gen in (MagicMock(side_effect=RuntimeError("bad json")), MagicMock(return_value={"need_retrieval": "yes"}),
                    MagicMock(return_value=["not", "a", "dict"])):
            with self.subTest(gen=gen):
                out = chat_mod.route("ถามเรื่องค้ำประกัน", [], "m", gen)
                self.assertEqual((out["need_retrieval"], out["query"], out["by"]), (True, "ถามเรื่องค้ำประกัน", "fallback"))

    def test_route_lets_ollama_down_propagate(self):
        with self.assertRaises(urllib.error.URLError):
            chat_mod.route("q", [], "m", MagicMock(side_effect=urllib.error.URLError("refused")))

    def test_route_disabled_always_searches_without_llm(self):
        gen = MagicMock()
        out = chat_mod.route("สวัสดี", [], "m", gen, enabled=False)
        self.assertTrue(out["need_retrieval"])
        gen.assert_not_called()

    def test_history_is_trimmed_and_skips_empty_replies(self):
        msgs = [{"role": "user", "content": "x" * 5000}, {"role": "assistant", "content": "  "}]
        msgs += [{"role": "user", "content": f"m{i}"} for i in range(chat_mod.HISTORY_TURNS)]
        text = chat_mod.format_history(msgs)
        self.assertNotIn("xxxx", text)  # pushed out by the newer turns
        self.assertEqual(text.count("ผู้ใช้:"), chat_mod.HISTORY_TURNS)
        self.assertLess(len(chat_mod.format_history([{"role": "user", "content": "y" * 5000}])), 2000)

    def test_build_prompt_variants(self):
        p = [{"case_number": "1/2560", "year": 2560, "law": "", "text": "ข้อความคดี"}]
        fresh = chat_mod.build_prompt("q", [], p, searched=True)
        reused = chat_mod.build_prompt("q", [], p, searched=False)
        none = chat_mod.build_prompt("q", [], None, searched=False)
        self.assertIn("[1] คำพิพากษาศาลฎีกาที่ 1/2560", fresh)
        self.assertIn("จากการค้นครั้งล่าสุด", reused)
        self.assertNotIn("เอกสารอ้างอิง", none)
        self.assertIn("ไม่ต้องค้นคำพิพากษาเพิ่ม", none)

    def test_latest_passages_finds_most_recent_search(self):
        hist = [{"role": "assistant", "content": "a", "meta": {"passages": [{"docid": "1"}]}},
                {"role": "assistant", "content": "b", "meta": {"route": {}}},
                {"role": "user", "content": "c", "meta": None}]
        self.assertEqual(chat_mod.latest_passages(hist), [{"docid": "1"}])
        self.assertIsNone(chat_mod.latest_passages([]))

    def test_title_from_message(self):
        self.assertEqual(chat_mod.title_from("  สั้น  ๆ \n"), "สั้น ๆ")
        self.assertTrue(chat_mod.title_from("ก" * 100).endswith("…"))
        # the code point right after the cut is a tone mark: drop its consonant too rather than strand it
        title = chat_mod.title_from("ก" * 60 + "่" + "ข" * 20)
        self.assertEqual(title, "ก" * 59 + "…")


def _hit(docid, score):
    return {"docid": docid, "case_number": f"{docid}/2560", "year": 2560, "law": "", "text": "t", "score": score}


class ChatRetrieveTests(unittest.TestCase):
    """chat.retrieve() turns module switches into the right retrieval calls;
    rag_pipeline's modules are faked in sys.modules (nothing heavy loads)."""

    def setUp(self):
        self.dense = MagicMock(side_effect=lambda cd, q, k, year_range: [_hit(f"{q}d", 0.5)])
        self.hybrid = MagicMock(side_effect=lambda q, ctx, pool_size, lexical, year_range: [_hit(f"{q}h", 0.4), _hit("shared", 0.3)])
        self.rerank = MagicMock(side_effect=lambda q, c, r: [dict(x, score=x["score"] + 1) for x in c])
        mods = {"pipeline": MagicMock(RetrievalContext=MagicMock()),
                "retrieval.chunk_dense": MagicMock(chunk_search_doc_level=self.dense),
                "retrieval.hybrid_fusion": MagicMock(hybrid_retrieve=self.hybrid),
                "retrieval.rerank": MagicMock(rerank_candidates=self.rerank)}
        p = patch.dict(sys.modules, mods)
        p.start()
        self.addCleanup(p.stop)
        self.models = MagicMock()

    def test_naive_is_dense_only_with_top_k_pool(self):
        mods = dict(chat_mod.DEFAULT_MODULES, hybrid=False, rerank=False, decompose=False)
        out = chat_mod.retrieve(["q"], mods, 7, (2550, 2569), self.models)
        self.assertEqual(self.dense.call_args.kwargs, {"k": 7, "year_range": (2550, 2569)})
        self.hybrid.assert_not_called()
        self.rerank.assert_not_called()
        self.models.ensure_chunk_dense.assert_called_once()
        self.models.ensure_loaded.assert_not_called()
        self.assertEqual([c["docid"] for c in out], ["qd"])

    def test_advanced_single_query_uses_full_rerank_pool(self):
        chat_mod.retrieve(["q"], dict(chat_mod.DEFAULT_MODULES, decompose=False), 5, None, self.models)
        self.assertEqual(self.hybrid.call_args.kwargs["pool_size"], chat_mod.SINGLE_QUERY_RERANK_POOL)
        self.rerank.assert_called_once()
        self.models.ensure_loaded.assert_called_once()

    def test_multi_query_pools_best_score_and_cuts_to_top_k(self):
        out = chat_mod.retrieve(["a", "b"], chat_mod.DEFAULT_MODULES, 2, None, self.models)
        self.assertEqual(self.hybrid.call_args.kwargs["pool_size"], chat_mod.MULTI_QUERY_RERANK_POOL)
        self.assertEqual(self.hybrid.call_count, 2)
        self.assertEqual(len(out), 2)
        self.assertEqual(len({c["docid"] for c in out}), 2)  # "shared" counted once


# ---------------------------------------------------------------- chat API

class ChatApiTests(FreshStoreTestCase):
    def _chat(self, user=None):
        return self.store.create_chat((user or self.alice)["id"], chat_mod.NEW_CHAT_TITLE)

    def test_create_list_get_rename_delete(self):
        h = make_handler("/api/chats", {"settings": {"modules": {"rerank": False}}}, user=self.alice)
        h.do_POST()
        cid = h._sent[0][1]["chat"]["id"]
        h = make_handler("/api/chats", user=self.alice)
        h.do_GET()
        self.assertEqual([c["id"] for c in h._sent[0][1]["chats"]], [cid])
        h = make_handler(f"/api/chats/{cid}", {"title": "  ชื่อใหม่ "}, user=self.alice)
        h.do_PATCH()
        self.assertEqual(self.store.get_chat(self.alice["id"], cid)["title"], "ชื่อใหม่")
        h = make_handler(f"/api/chats/{cid}", user=self.bob)
        h.do_GET()
        self.assertEqual(h._sent[0][0], 404)
        h = make_handler(f"/api/chats/{cid}", user=self.alice)
        h.do_DELETE()
        self.assertIsNone(self.store.get_chat(self.alice["id"], cid))

    def _send(self, chat_id, content, modules=None, filters=None, user=None):
        h = make_stream_handler(f"/api/chats/{chat_id}/messages",
                                {"content": content, "model": "m", "modules": modules or {}, "filters": filters or {}})
        h._current_user = MagicMock(return_value=user or self.alice)
        h.do_POST()
        return h

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve")
    @patch("server.modular_rag")
    def test_search_turn_streams_and_saves(self, mod_rag, retrieve, gen_json, open_stream):
        gen_json.return_value = {"need_retrieval": True, "query": "ครอบครองปรปักษ์ใช้เวลากี่ปี", "reason": "ถามข้อกฎหมาย"}
        mod_rag._decompose.return_value = ["ระยะเวลาครอบครองปรปักษ์", "เจตนาเป็นเจ้าของ"]
        retrieve.return_value = [_hit("11", 0.9), _hit("12", 0.8)]
        open_stream.return_value = (ollama_ndjson({"response": "สิบ"}, {"response": "ปี [1]"},
                                                  {"done": True, "eval_count": 2, "eval_duration": 1_000_000_000}), 0)
        chat = self._chat()
        h = self._send(chat["id"], "ครอบครองที่ดินคนอื่นกี่ปีถึงได้กรรมสิทธิ์", filters={"top_k": 2, "year_from": 2550})

        events = read_events(h)
        self.assertEqual([e["type"] for e in events], ["user_message", "route", "retrieval", "token", "token", "done"])
        self.assertEqual(events[1]["query"], "ครอบครองปรปักษ์ใช้เวลากี่ปี")
        self.assertEqual(events[2]["sub_queries"], ["ระยะเวลาครอบครองปรปักษ์", "เจตนาเป็นเจ้าของ"])
        queries, modules, top_k, year_range, _models = retrieve.call_args.args
        self.assertEqual((queries, top_k, year_range), (["ระยะเวลาครอบครองปรปักษ์", "เจตนาเป็นเจ้าของ"], 2, (2550, None)))
        self.assertTrue(modules["rerank"])
        self.assertIn("[1] คำพิพากษาศาลฎีกาที่ 11/2560", open_stream.call_args.args[1])

        saved = self.store.get_chat(self.alice["id"], chat["id"])
        self.assertEqual(saved["title"], "ครอบครองที่ดินคนอื่นกี่ปีถึงได้กรรมสิทธิ์")
        user_msg, reply = saved["messages"]
        self.assertEqual((user_msg["role"], reply["role"], reply["content"]), ("user", "assistant", "สิบปี [1]"))
        self.assertEqual([p["docid"] for p in reply["meta"]["passages"]], ["11", "12"])
        self.assertEqual(reply["meta"]["tokens_per_sec"], 2.0)
        self.assertEqual(saved["settings"]["filters"]["top_k"], 2)

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve")
    def test_no_search_turn_reuses_previous_cases(self, retrieve, gen_json, open_stream):
        chat = self._chat()
        self.store.add_message(chat["id"], "user", "ครอบครองปรปักษ์")
        self.store.add_message(chat["id"], "assistant", "ตอบ [1]",
                               {"passages": [chat_mod.passage_record(_hit("11", 0.9))]})
        gen_json.return_value = {"need_retrieval": False, "query": "", "reason": "ขอให้สรุป"}
        open_stream.return_value = (ollama_ndjson({"response": "สรุป"}, {"done": True}), 0)
        h = self._send(chat["id"], "สรุปให้สั้นลง")
        self.assertEqual([e["type"] for e in read_events(h)], ["user_message", "route", "token", "done"])
        retrieve.assert_not_called()
        prompt = open_stream.call_args.args[1]
        self.assertIn("จากการค้นครั้งล่าสุด", prompt)
        self.assertIn("11/2560", prompt)
        reply = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]
        self.assertEqual(reply["meta"]["reused_sources"][0]["docid"], "11")
        self.assertNotIn("passages", reply["meta"])  # not duplicated; the earlier message still holds them

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve", return_value=[])
    def test_router_off_and_decompose_off(self, retrieve, gen_json, open_stream):
        open_stream.return_value = (ollama_ndjson({"done": True}), 0)
        chat = self._chat()
        self._send(chat["id"], "สวัสดี", modules={"router": False, "decompose": False})
        gen_json.assert_not_called()
        self.assertEqual(retrieve.call_args.args[0], ["สวัสดี"])

    @patch("server.ollama_generate_json")
    def test_ollama_down_is_error_event_and_saved(self, gen_json):
        gen_json.side_effect = urllib.error.URLError("refused")
        chat = self._chat()
        h = self._send(chat["id"], "q")
        events = read_events(h)
        self.assertEqual([e["type"] for e in events], ["user_message", "error"])
        self.assertIn("ollama serve", events[-1]["error"])
        reply = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]
        self.assertIn("ollama serve", reply["meta"]["error"])

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json", return_value={"need_retrieval": False, "reason": "ทักทาย"})
    def test_disconnect_saves_partial_reply_as_stopped(self, _gen, open_stream):
        resp = ollama_ndjson({"response": "a"}, {"response": "b"}, {"done": True})
        open_stream.return_value = (resp, 0)
        chat = self._chat()
        h = make_stream_handler(f"/api/chats/{chat['id']}/messages", {"content": "hi", "model": "m"})
        h._current_user = MagicMock(return_value=self.alice)
        writes = []

        def write(data):
            writes.append(data)
            if len(writes) >= 3:  # user_message, route, first token -> then the browser goes away
                raise ConnectionAbortedError("stopped")
        h.wfile = MagicMock()
        h.wfile.write.side_effect = write
        h.do_POST()
        self.assertTrue(resp.closed)
        reply = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]
        self.assertTrue(reply["meta"]["stopped"])

    def test_validation_and_ownership(self):
        chat = self._chat(self.bob)
        h = self._send(chat["id"], "q")  # alice posting into bob's chat
        self.assertEqual(h._sent[0][0], 404)
        mine = self._chat()
        for body in ({"content": "", "model": "m"}, {"content": "q", "model": "m", "modules": {"rerank": 1}},
                     {"content": "q", "model": "m", "filters": {"top_k": 99}}):
            with self.subTest(body=body):
                h = make_stream_handler(f"/api/chats/{mine['id']}/messages", body)
                h._current_user = MagicMock(return_value=self.alice)
                h.do_POST()
                self.assertEqual(h._sent[0][0], 400)
        self.assertEqual(self.store.get_chat(self.alice["id"], mine["id"])["messages"], [])


if __name__ == "__main__":
    unittest.main()
