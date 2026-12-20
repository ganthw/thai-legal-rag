"""
Unit tests for accounts (db.py + /api/auth/*), per-account comparison
history (/api/history) and the chat page (chat.py + /api/chats/*).

Like test_server.py: no Ollama, no retrieval models, no real data/app.db --
each test gets a fresh throwaway SQLite file, requests go through FastAPI's
TestClient with a real session cookie, and the LLM / retrieval calls are
mocked at server.ollama_generate_json, server.ollama_open_stream,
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

from starlette.requests import Request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["RAG_ENV_FILE"] = os.devnull  # ignore the developer's .env (RunPod settings)
import server  # noqa: E402  (first: puts rag_pipeline/src on sys.path for chat.py)
import chat as chat_mod  # noqa: E402
import db  # noqa: E402
from test_server import api, ollama_ndjson, read_events  # noqa: E402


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


def cookie_value(response):
    """name=value of the session cookie a response set."""
    return response.headers["set-cookie"].split(";")[0]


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
        r = api(None).post("/api/auth/register", json={"username": "carol", "password": "secret3"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["user"]["username"], "carol")
        cookie = r.headers["set-cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        token = cookie_value(r).split("=", 1)[1]
        self.assertEqual(self.store.user_for_session(token)["username"], "carol")

    def test_register_rejects_taken_name(self):
        r = api(None).post("/api/auth/register", json={"username": "alice", "password": "whatever1"})
        self.assertEqual(r.status_code, 400)

    def test_login_and_me(self):
        r = api(None).post("/api/auth/login", json={"username": "alice", "password": "secret1"})
        self.assertEqual(r.status_code, 200)
        me = api(None).get("/api/auth/me", headers={"Cookie": cookie_value(r)})
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["user"], dict(self.alice, is_admin=False, research_consent=False,
                                                 research_notice_version=server.RESEARCH_CONSENT_VERSION))

    def test_wrong_password_is_401(self):
        r = api(None).post("/api/auth/login", json={"username": "alice", "password": "nope"})
        self.assertEqual(r.status_code, 401)

    def test_logout_ends_session_and_clears_cookie(self):
        token = self.store.create_session(self.alice["id"])
        r = api(None).post("/api/auth/logout", json={}, headers={"Cookie": f"{server.SESSION_COOKIE}={token}"})
        self.assertIn("Max-Age=0", r.headers["set-cookie"])
        self.assertIsNone(self.store.user_for_session(token))

    def test_api_needs_login_except_auth_and_models(self):
        for method, path in (("GET", "/api/history"), ("GET", "/api/chats"), ("GET", "/api/case/1"),
                             ("POST", "/api/generate"), ("POST", "/api/chats"), ("DELETE", "/api/history"),
                             ("GET", "/api/chats/1"), ("PATCH", "/api/chats/1"), ("POST", "/api/chats/1/messages"),
                             ("POST", "/api/warmup"), ("GET", "/api/ps")):
            with self.subTest(path=path):
                r = api(None).request(method, path, json={})
                self.assertEqual(r.status_code, 401)
                self.assertTrue(r.json()["login_required"])
        with patch("server.ollama_request", return_value={"models": []}):
            self.assertEqual(api(None).get("/api/models").status_code, 200)

    def test_bad_session_cookie_is_just_logged_out(self):
        for cookie in (f"{server.SESSION_COOKIE}=not-a-token", 'garbage=";;', ""):
            with self.subTest(cookie=cookie):
                self.assertEqual(api(None).get("/api/history", headers={"Cookie": cookie}).status_code, 401)

    def test_page_and_static_files_are_public(self):
        # i18n.js loads before login: the login screen is translated too.
        for path in ("/", "/static/js/main.js", "/static/js/chat.js", "/static/js/i18n.js", "/static/app.css",
                     "/static/vendor/marked.min.js", "/static/vendor/purify.min.js"):
            with self.subTest(path=path):
                r = api(None).get(path)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.headers["cache-control"], "no-cache")
        self.assertTrue(api(None).get("/static/js/chat.js").headers["content-type"].startswith("text/javascript"))
        self.assertTrue(api(None).get("/static/app.css").headers["content-type"].startswith("text/css"))

    def test_static_mount_reaches_nothing_else(self):
        for path in ("/static/../server.py", "/static/..%2Fserver.py", "/static/%2e%2e/data/app.db",
                     "/static/nope.js", "/static/", "/chat.js"):
            with self.subTest(path=path):
                self.assertEqual(api(None).get(path).status_code, 404)


# ---------------------------------------------------------------- comparison history API

class DeploySettingsTests(FreshStoreTestCase):
    """Secure cookie, proxy client IP and rate limits (all off by default)."""

    def test_cookie_secure_only_when_enabled(self):
        for secure in (False, True):
            with self.subTest(secure=secure), patch("server.SECURE_COOKIE", secure):
                r = api(None).post("/api/auth/login", json={"username": "alice", "password": "secret1"})
                self.assertEqual("; Secure" in r.headers["set-cookie"], secure)

    def test_registration_can_be_closed(self):
        with patch("server.REGISTRATION_CLOSED", True), patch("server.APP_VERSION", "v9.9.9"):
            cfg = api(None).get("/api/auth/config")
            self.assertEqual((cfg.status_code, cfg.json()), (200, {"registration_open": False, "version": "v9.9.9"}))
            r = api(None).post("/api/auth/register", json={"username": "carol", "password": "secret3"})
            self.assertEqual(r.status_code, 403)
            self.assertIsNone(self.store.verify_user("carol", "secret3"))
            login = api(None).post("/api/auth/login", json={"username": "alice", "password": "secret1"})
            self.assertEqual(login.status_code, 200)  # existing accounts still log in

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
        request = Request({"type": "http", "headers": [(b"x-forwarded-for", b"6.6.6.6, 203.0.113.9")],
                           "client": ("127.0.0.1", 0)})
        with patch("server.TRUST_PROXY", False):
            self.assertEqual(server.client_ip(request), "127.0.0.1")
        with patch("server.TRUST_PROXY", True):
            self.assertEqual(server.client_ip(request), "203.0.113.9")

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
            responses = [api(None).post("/api/auth/login", json={"username": "alice", "password": "nope"})
                         for _ in range(3)]
            self.assertEqual([r.status_code for r in responses], [401, 401, 429])
            self.assertIn("retry-after", responses[-1].headers)

    def test_forwarded_ip_is_what_gets_limited_behind_proxy(self):
        with patch("server.auth_limiter", server.RateLimiter(1, 600)), patch("server.TRUST_PROXY", True):
            def login(ip):
                return api(None).post("/api/auth/login", json={"username": "alice", "password": "nope"},
                                      headers={"X-Forwarded-For": ip}).status_code
            self.assertEqual([login("203.0.113.9"), login("203.0.113.9"), login("198.51.100.7")], [401, 429, 401])

    def test_llm_requests_limited_per_user(self):
        body = {"model": "m", "prompt": "x"}
        with patch("server.llm_limiter", server.RateLimiter(1, 600)), \
                patch("server.generate", return_value={"response": "ok"}) as gen:
            first = api(self.alice).post("/api/generate", json=body)
            second = api(self.alice).post("/api/generate", json=body)
            other = api(self.bob).post("/api/generate", json=body)
            self.assertEqual([first.status_code, second.status_code, other.status_code], [200, 429, 200])
            self.assertEqual(gen.call_count, 2)
            history = api(self.alice).post("/api/history", json={"model": "m", "prompt": "p", "results": {}})
            self.assertEqual(history.status_code, 200)  # non-LLM routes aren't counted


class HistoryApiTests(FreshStoreTestCase):
    RUN = {"model": "m", "prompt": "q", "filters": {"top_k": 3, "year_from": None, "year_to": None},
           "results": {"nonrag": {"response": "a"}}}

    def test_add_list_delete(self):
        rid = api(self.alice).post("/api/history", json=self.RUN).json()["id"]
        runs = api(self.alice).get("/api/history").json()["runs"]
        self.assertEqual([r["id"] for r in runs], [rid])
        self.assertEqual(runs[0]["filters"]["top_k"], 3)
        self.assertEqual(api(self.bob).delete(f"/api/history/{rid}").status_code, 404)  # not bob's
        self.assertEqual(api(self.alice).delete(f"/api/history/{rid}").status_code, 200)

    def test_rejects_malformed_run(self):
        for bad in ({"model": "m", "prompt": "", "results": {}}, {"model": "m", "prompt": "q", "results": []},
                    {"model": "m", "prompt": "q", "results": {}, "ts": "yesterday"}):
            with self.subTest(bad=bad):
                self.assertEqual(api(self.alice).post("/api/history", json=bad).status_code, 400)

    def test_import_keeps_timestamps_and_is_all_or_nothing(self):
        r = api(self.alice).post("/api/history/import", json={"runs": [dict(self.RUN, ts=10.0), {"model": "m"}]})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.store.list_compare_runs(self.alice["id"]), [])
        r = api(self.alice).post("/api/history/import",
                                 json={"runs": [dict(self.RUN, ts=10.0), dict(self.RUN, ts=20.0)]})
        self.assertEqual(r.json(), {"imported": 2})
        self.assertEqual([r["ts"] for r in self.store.list_compare_runs(self.alice["id"])], [20.0, 10.0])

    def test_clear(self):
        self.store.add_compare_run(self.alice["id"], self.RUN)
        self.store.add_compare_run(self.bob["id"], self.RUN)
        api(self.alice).delete("/api/history")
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
        self.assertIn("(ยังไม่ได้ค้น)", gen.call_args.args[1])

    def test_route_sees_the_cases_already_found(self):
        # Without them the router can't tell a follow-up on the same cases from
        # a new issue, and searches again every time.
        hist = [{"role": "user", "content": "ครอบครองปรปักษ์"},
                {"role": "assistant", "content": "ตอบ [1]", "meta": {"passages": [
                    {"docid": "9", "case_number": "123/2560", "law": "ป.พ.พ. มาตรา 1382", "text": "โจทก์ครอบครอง " + "ก" * 500}]}}]
        gen = MagicMock(return_value={"need_retrieval": False, "reason": "ถามต่อในคดีเดิม"})
        out = chat_mod.route("คดีนี้ครอบครองกี่ปี", hist, "m", gen)
        self.assertFalse(out["need_retrieval"])
        prompt = gen.call_args.args[1]
        self.assertIn("[1] ฎีกาที่ 123/2560 (ป.พ.พ. มาตรา 1382): โจทก์ครอบครอง", prompt)
        self.assertNotIn("ก" * (chat_mod.SOURCE_CHARS + 1), prompt)  # each case is cut short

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


class DropRepeatsTests(unittest.TestCase):
    def test_same_number_and_headnote_is_a_repeat(self):
        cands = [dict(_hit(d, s), case_number=n) for d, s, n in
                 (("1", .9, "5/2500"), ("2", .8, "5/2500"), ("3", .7, "5/2500"), ("4", .6, "6/2500"))]
        headnote = "ผู้เสียหายมอบอำนาจให้ฟ้องคดีแทนได้ แม้หนังสือมอบอำนาจจะมิได้ระบุชื่อจำเลยไว้ก็ตาม"
        records = {"1": {"short_text": headnote},
                   "2": {"short_text": headnote.replace(" ", "  ").replace("ระบุ", "ระบุุ")},  # typed twice
                   "3": {"short_text": "ศาลอุทธรณ์พิพากษาเกินคำขอไม่ได้"},  # same judgment, other holding
                   "4": {"short_text": headnote}}                            # other case, same words
        self.assertEqual([c["docid"] for c in chat_mod.drop_repeats(cands, records.get, 5)], ["1", "3", "4"])
        self.assertEqual([c["docid"] for c in chat_mod.drop_repeats(cands, records.get, 2)], ["1", "3"])

    def test_a_law_written_another_way_and_a_joined_number_are_repeats(self):
        cands = [dict(_hit(d, s), case_number=n) for d, s, n in
                 (("1", .9, "คำพิพากษาศาลฎีกาที่ 1293/2498"), ("2", .8, "คำพิพากษาศาลฎีกาที่ 1293/2498"),
                  ("3", .7, "คำพิพากษาศาลฎีกาที่ 1131/2533"), ("4", .6, "คำพิพากษาศาลฎีกาที่ 1131 - 1132/2533"),
                  ("5", .5, "คำพิพากษาศาลฎีกาที่ 1131/2534"))]
        land = "สัญญาซื้อขายที่ดินทำกันเองมิได้จดทะเบียนต่อพนักงานเจ้าหน้าที่เป็นโมฆะ"
        records = {"1": {"short_text": land + "ตามประมวลกฎหมายแพ่งและพาณิชย์ มาตรา115"},
                   "2": {"short_text": land + "ตาม ป.พ.พ. ม. ๑๑๕"}}
        records.update({d: {"short_text": "นำพยานบุคคลมาสืบแทนพยานเอกสารได้"} for d in "345"})
        self.assertEqual([c["docid"] for c in chat_mod.drop_repeats(cands, records.get, 5)], ["1", "3", "5"])

    def test_no_headnote_compares_full_text_and_unreadable_records_stay(self):
        cands = [dict(_hit(d, 1 - int(d) / 10), case_number="5/2500") for d in "1234"]
        records = {"1": {"short_text": "", "long_text": "เต็ม"}, "2": {"long_text": "เต็ม"}}

        def record_of(docid):
            if docid == "4":
                raise OSError("unreadable")
            return records.get(docid)
        self.assertEqual([c["docid"] for c in chat_mod.drop_repeats(cands, record_of, 5)], ["1", "3", "4"])


class ChatRetrieveTests(unittest.TestCase):
    """chat.retrieve() turns module switches into the right retrieval calls;
    rag_pipeline's modules are faked in sys.modules (nothing heavy loads)."""

    def setUp(self):
        self.dense = MagicMock(side_effect=lambda cd, q, k, year_range: [_hit(f"{q}d", 0.5)])
        self.hybrid = MagicMock(side_effect=lambda q, ctx, pool_size, lexical, year_range: [_hit(f"{q}h", 0.4), _hit("shared", 0.3)])
        self.rerank = MagicMock(side_effect=lambda q, c, r: [dict(x, score=x["score"] + 1) for x in c])
        self.cited = MagicMock(side_effect=lambda q, ctx, li, cits, k, exclude, year_range: [dict(_hit("c", 0.0), cited=True)])
        mods = {"pipeline": MagicMock(RetrievalContext=MagicMock()),
                "retrieval.chunk_dense": MagicMock(chunk_search_doc_level=self.dense),
                "retrieval.hybrid_fusion": MagicMock(hybrid_retrieve=self.hybrid),
                "retrieval.rerank": MagicMock(rerank_candidates=self.rerank),
                "retrieval.law_citations": MagicMock(cited_candidates=self.cited)}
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

    def test_sub_queries_take_turns_instead_of_raw_scores(self):
        a = [_hit("a1", 0.99), _hit("a2", 0.98), _hit("a3", 0.97)]
        b = [_hit("b1", 0.40), _hit("a1", 0.30), _hit("b2", 0.20)]
        self.assertEqual([c["docid"] for c in chat_mod.take_turns([a, b], 5)], ["a1", "b1", "a2", "b2", "a3"])
        self.assertEqual([c["docid"] for c in chat_mod.take_turns([a, b], 3)], ["a1", "b1", "a2"])
        self.assertEqual(chat_mod.take_turns([[], []], 5), [])

    def test_multi_query_result_names_its_query(self):
        self.hybrid.side_effect = lambda q, ctx, pool_size, lexical, year_range: (
            [_hit("x1", 0.9), _hit("x2", 0.8), _hit("x3", 0.7)] if q == "a" else [_hit("y1", 0.1)])
        out = chat_mod.retrieve(["a", "b"], chat_mod.DEFAULT_MODULES, 3, None, self.models)
        self.assertEqual([(c["docid"], c["query"]) for c in out], [("x1", "a"), ("y1", "b"), ("x2", "a")])

    def test_citations_add_candidates_before_rerank(self):
        mods = dict(chat_mod.DEFAULT_MODULES, decompose=False)
        out = chat_mod.retrieve(["q"], mods, 5, (2550, None), self.models, citations=[("ป.อ.", "341")])
        q, _ctx, law_index, cits, k = self.cited.call_args.args
        self.assertEqual((q, law_index, cits, k), ("q", self.models.law_index, [("ป.อ.", "341")],
                                                   chat_mod.SINGLE_QUERY_CITED_POOL))
        self.assertEqual(self.cited.call_args.kwargs, {"exclude": {"qh", "shared"}, "year_range": (2550, None)})
        self.assertEqual({c["docid"] for c in self.rerank.call_args.args[1]}, {"qh", "shared", "c"})  # reranked with the rest
        self.assertIn("c", [c["docid"] for c in out])

    def test_citations_need_rerank_and_a_law_index(self):
        chat_mod.retrieve(["q"], dict(chat_mod.DEFAULT_MODULES, rerank=False), 5, None, self.models,
                          citations=[("ป.อ.", "341")])
        self.models.law_index = None
        chat_mod.retrieve(["q"], chat_mod.DEFAULT_MODULES, 5, None, self.models, citations=[("ป.อ.", "341")])
        chat_mod.retrieve(["q"], chat_mod.DEFAULT_MODULES, 5, None, MagicMock())  # no citations
        self.cited.assert_not_called()

    def test_multi_query_uses_the_smaller_cited_pool(self):
        chat_mod.retrieve(["a", "b"], chat_mod.DEFAULT_MODULES, 5, None, self.models, citations=[(None, "420")])
        self.assertEqual(self.cited.call_count, 2)
        self.assertEqual(self.cited.call_args.args[4], chat_mod.MULTI_QUERY_CITED_POOL)


class OldLawRuleTests(unittest.TestCase):
    def test_every_answer_prompt_carries_the_old_law_rule(self):
        from generation import prompts
        for name, text in (("cards", prompts.GENERATION_SYSTEM_PROMPT), ("cards+headnote", prompts.GENERATION_WITH_HEADNOTE_PROMPT),
                           ("chat", chat_mod.WITH_CONTEXT_INSTRUCTIONS)):
            with self.subTest(name):
                self.assertIn(prompts.OLD_LAW_RULE, text)


class NamedCasesTests(unittest.TestCase):
    def models(self):
        from retrieval.case_numbers import CaseNumberIndex
        m = MagicMock()
        m.case_index = CaseNumberIndex([{"case_number": "คำพิพากษาศาลฎีกาที่ 52/2567"},
                                        {"case_number": "คำพิพากษาศาลฎีกาที่ 52/2567"}], {"7": [0], "8": [1]})
        m.chunk_dense.best_chunk_for_doc.side_effect = lambda emb, docid: dict(_hit(docid, 0.2), section="facts")
        return m

    def test_every_record_of_a_named_case_and_the_missing_ones(self):
        hits, missing = chat_mod.named_cases(["52/2567", "1/2500"], "q", self.models())
        self.assertEqual([(h["docid"], h["score"], h["named"]) for h in hits], [("7", 1.0, True), ("8", 1.0, True)])
        self.assertEqual(missing, ["1/2500"])

    def test_router_no_search_is_overridden_for_a_case_not_in_hand(self):
        no = {"need_retrieval": False, "query": "", "reason": "", "by": "llm"}
        history = [{"role": "assistant", "content": "x", "meta": {"passages": [
            {"case_number": "คำพิพากษาศาลฎีกาที่ 52/2567", "text": "t"}]}}]
        self.assertIs(chat_mod.search_named_cases(no, "ฎีกา 52/2567 ว่าไง", ["52/2567"], history), no)
        forced = chat_mod.search_named_cases(no, "แล้วฎีกา 99/2567 ล่ะ", ["99/2567"], history)
        self.assertEqual((forced["need_retrieval"], forced["query"], forced["by"]), (True, "แล้วฎีกา 99/2567 ล่ะ", "case_number"))
        self.assertIs(chat_mod.search_named_cases(no, "ขอบคุณ", [], history), no)

    def test_missing_case_note_in_prompt(self):
        prompt = chat_mod.build_prompt("ฎีกา 1/2500", [], [], searched=True, missing_cases=["1/2500"])
        self.assertIn("ไม่พบ คำพิพากษาศาลฎีกาที่ 1/2500 ในฐานข้อมูล", prompt)


class CitedSectionsTests(unittest.TestCase):
    def test_mention_citations(self):
        self.assertEqual(chat_mod.mention_citations(["a", "b มาตรา 341"], [("ป.อ.", "341"), (None, "83")]),
                         ["a ป.อ. มาตรา 341 มาตรา 83", "b มาตรา 341"])
        self.assertEqual(chat_mod.mention_citations(["a"], []), ["a"])

    def test_latest_message_first_then_earlier_user_messages(self):
        history = [{"role": "user", "content": "ป.อ. มาตรา 341"}, {"role": "assistant", "content": "มาตรา 999 ..."},
                   {"role": "user", "content": "แล้วมาตรา 342 ล่ะ"}]
        self.assertEqual(chat_mod.cited_sections("โกงเงินออนไลน์ ป.อ. 341", history),
                         [("ป.อ.", "341"), (None, "342")])

    def test_only_the_router_window(self):
        history = [{"role": "user", "content": "มาตรา 1"}] + [{"role": "user", "content": "ต่อ"}] * chat_mod.HISTORY_TURNS
        self.assertEqual(chat_mod.cited_sections("ถาม", history), [])


# ---------------------------------------------------------------- chat API

class ChatApiTests(FreshStoreTestCase):
    def _chat(self, user=None):
        return self.store.create_chat((user or self.alice)["id"], chat_mod.NEW_CHAT_TITLE)

    def test_create_list_get_rename_delete(self):
        cid = api(self.alice).post("/api/chats", json={"settings": {"modules": {"rerank": False}}}).json()["chat"]["id"]
        self.assertEqual([c["id"] for c in api(self.alice).get("/api/chats").json()["chats"]], [cid])
        api(self.alice).patch(f"/api/chats/{cid}", json={"title": "  ชื่อใหม่ "})
        self.assertEqual(self.store.get_chat(self.alice["id"], cid)["title"], "ชื่อใหม่")
        self.assertEqual(api(self.bob).get(f"/api/chats/{cid}").status_code, 404)
        self.assertEqual(api(self.bob).patch(f"/api/chats/{cid}", json={"title": "x"}).status_code, 404)
        self.assertEqual(api(self.alice).patch(f"/api/chats/{cid}", json={"title": " "}).status_code, 400)
        self.assertEqual(api(self.alice).get("/api/chats/abc").status_code, 404)
        api(self.alice).delete(f"/api/chats/{cid}")
        self.assertIsNone(self.store.get_chat(self.alice["id"], cid))

    def _send(self, chat_id, content, modules=None, filters=None, user=None):
        return api(user or self.alice).post(
            f"/api/chats/{chat_id}/messages",
            json={"content": content, "model": "m", "modules": modules or {}, "filters": filters or {}})

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve")
    @patch.object(server.case_store, "get")
    def test_search_turn_sends_headnote_with_matched_chunk(self, case_get, retrieve, gen_json, open_stream):
        case_get.side_effect = lambda docid: {"11": {"short_text": "ครอบครองปรปักษ์ต้องครบสิบปี"}}.get(docid)
        gen_json.return_value = {"need_retrieval": True, "query": "q", "reason": ""}
        retrieve.return_value = [dict(_hit("11", 0.9), text="ศาลฎีกาเห็นว่าจำเลยครอบครองโดยสงบ", section="supreme_court"),
                                 _hit("12", 0.8)]
        open_stream.return_value = (ollama_ndjson({"done": True}), 0)
        chat = self._chat()
        self._send(chat["id"], "q", modules={"decompose": False})

        prompt = open_stream.call_args.args[1]
        self.assertIn("บทสรุปย่อของคดี: ครอบครองปรปักษ์ต้องครบสิบปี", prompt)
        self.assertIn("ส่วนที่ค้นเจอ (คำวินิจฉัยของศาลฎีกา): ศาลฎีกาเห็นว่าจำเลยครอบครองโดยสงบ", prompt)
        self.assertEqual(retrieve.call_args.kwargs, {"citations": []})
        passages = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]["meta"]["passages"]
        self.assertEqual([(p["short_text"], p["section"]) for p in passages],
                         [("ครอบครองปรปักษ์ต้องครบสิบปี", "supreme_court"), ("", None)])  # 12: no record -> chunk alone

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve")
    @patch("chat.named_cases")
    @patch.object(server.case_store, "get", return_value=None)
    def test_named_case_comes_first(self, _case_get, named, retrieve, gen_json, open_stream):
        gen_json.return_value = {"need_retrieval": True, "query": "เนื้อความของฎีกา 52/2567", "reason": ""}
        named.return_value = ([dict(_hit("703979", 1.0), case_number="52/2567")], ["1/2500"])
        retrieve.return_value = [_hit("11", 0.9), _hit("703979", 0.5), _hit("12", 0.8)]
        open_stream.return_value = (ollama_ndjson({"done": True}), 0)
        chat = self._chat()
        self._send(chat["id"], "ฎีกาที่ 52/2567 กับ 1/2500 ว่าอย่างไร", modules={"decompose": False},
                   filters={"top_k": 2})
        self.assertEqual(named.call_args.args[:2], (["52/2567", "1/2500"], "เนื้อความของฎีกา 52/2567"))
        reply = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]
        self.assertEqual([p["docid"] for p in reply["meta"]["passages"]], ["703979", "11"])  # pinned, deduped, top_k
        self.assertEqual(reply["meta"]["missing_cases"], ["1/2500"])
        self.assertIn("ไม่พบ คำพิพากษาศาลฎีกาที่ 1/2500", open_stream.call_args.args[1])

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve")
    @patch.object(server.case_store, "get")
    def test_repeated_record_is_dropped_and_replaced(self, case_get, retrieve, gen_json, open_stream):
        # 21 and 22: the same judgment stored twice (same number, same headnote)
        records = {"21": {"short_text": "หลักเดียวกัน"}, "22": {"short_text": " หลักเดียวกัน\n"},
                   "23": {"short_text": "อีกหลัก"}}
        case_get.side_effect = records.get
        gen_json.return_value = {"need_retrieval": True, "query": "q", "reason": ""}
        retrieve.return_value = [dict(_hit(d, s), case_number="780/2502") for d, s in
                                 (("21", 0.9), ("22", 0.85), ("23", 0.8))] + [_hit("24", 0.7)]
        open_stream.return_value = (ollama_ndjson({"done": True}), 0)
        chat = self._chat()
        self._send(chat["id"], "q", modules={"decompose": False}, filters={"top_k": 3})
        self.assertEqual(retrieve.call_args.args[2], 3 + chat_mod.REPEAT_SLACK)
        passages = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]["meta"]["passages"]
        self.assertEqual([p["docid"] for p in passages], ["21", "23", "24"])

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve", return_value=[])
    def test_search_turn_passes_cited_sections(self, retrieve, gen_json, open_stream):
        gen_json.return_value = {"need_retrieval": True, "query": "หลอกขายของออนไลน์", "reason": ""}
        open_stream.return_value = (ollama_ndjson({"done": True}), 0)
        chat = self._chat()
        self.store.add_message(chat["id"], "user", "ขอฎีกา ป.อ. มาตรา 341")
        self.store.add_message(chat["id"], "assistant", "ช่วยเล่ารายละเอียดเพิ่ม")
        self._send(chat["id"], "เขารับเงินแล้วไม่ส่งของ", modules={"decompose": False})
        self.assertEqual(retrieve.call_args.kwargs, {"citations": [("ป.อ.", "341")]})
        self.assertEqual(retrieve.call_args.args[0], ["หลอกขายของออนไลน์"])  # an earlier message's number: router's call
        reply = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]
        self.assertEqual(reply["meta"]["citations"], [["ป.อ.", "341"]])
        self.assertNotIn("search_queries", reply["meta"])

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve", return_value=[])
    @patch("server.modular_rag")
    def test_number_in_latest_message_is_kept_in_every_search(self, mod_rag, retrieve, gen_json, open_stream):
        gen_json.return_value = {"need_retrieval": True, "query": "ฉ้อโกงออนไลน์", "reason": ""}
        mod_rag._decompose.return_value = ["หลอกลวงขายของ", "ป.อ. มาตรา 341 องค์ประกอบ"]
        open_stream.return_value = (ollama_ndjson({"done": True}), 0)
        chat = self._chat()
        self._send(chat["id"], "ขายของออนไลน์แล้วไม่ส่งของ ผิด ป.อ. 341 ไหม")
        self.assertEqual(retrieve.call_args.args[0], ["หลอกลวงขายของ ป.อ. มาตรา 341", "ป.อ. มาตรา 341 องค์ประกอบ"])
        reply = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]
        self.assertEqual(reply["meta"]["sub_queries"], ["หลอกลวงขายของ", "ป.อ. มาตรา 341 องค์ประกอบ"])
        self.assertEqual(reply["meta"]["search_queries"], ["หลอกลวงขายของ ป.อ. มาตรา 341", "ป.อ. มาตรา 341 องค์ประกอบ"])

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve")
    @patch.object(server.case_store, "get", side_effect=OSError("judgments_json missing"))
    def test_search_turn_without_headnotes_still_answers(self, _case_get, retrieve, gen_json, open_stream):
        gen_json.return_value = {"need_retrieval": True, "query": "q", "reason": ""}
        retrieve.return_value = [_hit("11", 0.9)]
        open_stream.return_value = (ollama_ndjson({"response": "ok"}, {"done": True}), 0)
        chat = self._chat()
        events = read_events(self._send(chat["id"], "q", modules={"decompose": False}))
        self.assertEqual(events[-1]["type"], "done")
        self.assertNotIn("บทสรุปย่อของคดี:", open_stream.call_args.args[1])
        self.assertIn("11/2560 (2560)\n    t\n", open_stream.call_args.args[1])  # the chunk alone, as before

    @patch("server.ollama_open_stream")
    @patch("server.ollama_generate_json")
    @patch("chat.retrieve")
    @patch("server.modular_rag")
    @patch.object(server.case_store, "get", return_value=None)
    def test_search_turn_streams_and_saves(self, _case_get, mod_rag, retrieve, gen_json, open_stream):
        gen_json.return_value = {"need_retrieval": True, "query": "ครอบครองปรปักษ์ใช้เวลากี่ปี", "reason": "ถามข้อกฎหมาย"}
        mod_rag._decompose.return_value = ["ระยะเวลาครอบครองปรปักษ์", "เจตนาเป็นเจ้าของ"]
        retrieve.return_value = [_hit("11", 0.9), _hit("12", 0.8)]
        open_stream.return_value = (ollama_ndjson({"response": "สิบ"}, {"response": "ปี [1]"},
                                                  {"done": True, "eval_count": 2, "eval_duration": 1_000_000_000}), 0)
        chat = self._chat()
        r = self._send(chat["id"], "ครอบครองที่ดินคนอื่นกี่ปีถึงได้กรรมสิทธิ์", filters={"top_k": 2, "year_from": 2550})

        events = read_events(r)
        self.assertEqual([e["type"] for e in events], ["user_message", "route", "retrieval", "token", "token", "done"])
        self.assertEqual(events[1]["query"], "ครอบครองปรปักษ์ใช้เวลากี่ปี")
        self.assertEqual(events[2]["sub_queries"], ["ระยะเวลาครอบครองปรปักษ์", "เจตนาเป็นเจ้าของ"])
        queries, modules, top_k, year_range, _models = retrieve.call_args.args
        self.assertEqual((queries, top_k, year_range), (["ระยะเวลาครอบครองปรปักษ์", "เจตนาเป็นเจ้าของ"], 2 + chat_mod.REPEAT_SLACK, (2550, None)))
        self.assertTrue(modules["rerank"])
        self.assertIn("[1] คำพิพากษาศาลฎีกาที่ 11/2560", open_stream.call_args.args[1])

        saved = self.store.get_chat(self.alice["id"], chat["id"])
        self.assertEqual(saved["title"], "ครอบครองที่ดินคนอื่นกี่ปีถึงได้กรรมสิทธิ์")
        user_msg, reply = saved["messages"]
        self.assertEqual((user_msg["role"], reply["role"], reply["content"]), ("user", "assistant", "สิบปี [1]"))
        self.assertEqual([p["docid"] for p in reply["meta"]["passages"]], ["11", "12"])
        self.assertEqual(reply["meta"]["tokens_per_sec"], 2.0)
        self.assertEqual(saved["settings"]["filters"]["top_k"], 2)
        # both LLM calls of the turn are logged under alice
        self.assertEqual(set(self.store.usage_summary()["by_source"]), {"chat_router", "chat"})
        self.assertEqual(self.store.usage_summary()["active_users"], 1)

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
        r = self._send(chat["id"], "สรุปให้สั้นลง")
        self.assertEqual([e["type"] for e in read_events(r)], ["user_message", "route", "token", "done"])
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
        events = read_events(self._send(chat["id"], "q"))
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
        user_msg = self.store.add_message(chat["id"], "user", "hi")
        events = server.chat_reply_events(chat["id"], "hi", "m", chat_mod.parse_modules(None),
                                          server.parse_filters(None), [], user_msg, None)
        # user_message, route, first token -> then the browser goes away
        self.assertEqual([next(events)["type"] for _ in range(3)], ["user_message", "route", "token"])
        events.close()
        self.assertTrue(resp.closed)
        reply = self.store.get_chat(self.alice["id"], chat["id"])["messages"][-1]
        self.assertEqual((reply["role"], reply["content"]), ("assistant", "a"))
        self.assertTrue(reply["meta"]["stopped"])

    def test_validation_and_ownership(self):
        chat = self._chat(self.bob)
        self.assertEqual(self._send(chat["id"], "q").status_code, 404)  # alice posting into bob's chat
        mine = self._chat()
        for body in ({"content": "", "model": "m"}, {"content": "q", "model": "m", "modules": {"rerank": 1}},
                     {"content": "q", "model": "m", "filters": {"top_k": 99}}):
            with self.subTest(body=body):
                r = api(self.alice).post(f"/api/chats/{mine['id']}/messages", json=body)
                self.assertEqual(r.status_code, 400)
        self.assertEqual(self.store.get_chat(self.alice["id"], mine["id"])["messages"], [])


if __name__ == "__main__":
    unittest.main()
