"""
Unit tests for the research ratings: db.py (compare_ratings, account_flags),
the routes (/api/research/consent, /api/history/<id>/rating, /api/admin/*,
/admin), research_stats.py (checked against values from scipy) and
manage_users.py admin.

Like test_accounts_chat.py: a fresh throwaway SQLite file per test, requests
through FastAPI's TestClient with a real session cookie, no LLM.

Run from rag_webapp/:
    python -m unittest discover -s tests -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["RAG_ENV_FILE"] = os.devnull
import server  # noqa: E402
import db  # noqa: E402
import manage_users  # noqa: E402
import research_stats as rs  # noqa: E402
from test_server import api  # noqa: E402

KEYS = db.RATING_KEYS


def answers(**override):
    """A run's results with every card answered; override a card with a dict."""
    results = {k: {"response": f"คำตอบ {k}", "retrieved": [{"docid": "1", "case_number": "1/2560", "year": 2560}]}
               for k in KEYS}
    results.update(override)
    return results


def scores(nonrag=1, naive=2, adv=4, mod=3):
    return {"nonrag": nonrag, "naive": naive, "adv": adv, "mod": mod}


class ResearchTestCase(unittest.TestCase):
    def setUp(self):
        fast_hash = patch("db.PBKDF2_ITERATIONS", 1000)
        fast_hash.start()
        self.addCleanup(fast_hash.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = db.Store(Path(self._tmp.name) / "app.db")
        old, server._store = server._store, self.store
        self.addCleanup(setattr, server, "_store", old)
        self.alice = self.store.create_user("alice", "secret1")
        self.bob = self.store.create_user("bob", "secret2")

    def run_of(self, user, results=None, prompt="ลักทรัพย์ในเวลากลางคืนมีโทษอย่างไร", model="typhoon"):
        return self.store.add_compare_run(user["id"], {"model": model, "prompt": prompt,
                                                       "results": results or answers(), "filters": {"top_k": 5}})

    def consent(self, user):
        self.store.record_research_consent(user["id"], server.RESEARCH_CONSENT_VERSION)


# ---------------------------------------------------------------- db.py
class RatingStoreTests(ResearchTestCase):
    def test_rating_is_saved_once_and_shows_in_the_history(self):
        run_id = self.run_of(self.alice)
        rating = self.store.add_rating(self.alice["id"], run_id, scores(), "1")
        self.assertEqual(rating["scores"], scores())
        listed = self.store.list_compare_runs(self.alice["id"])[0]
        self.assertEqual(listed["rating"]["scores"], scores())
        with self.assertRaises(db.AlreadyRated):
            self.store.add_rating(self.alice["id"], run_id, scores(adv=5), "1")
        self.assertEqual(self.store.list_ratings()[0]["scores"]["adv"], 4)  # unchanged

    def test_unrated_runs_have_no_rating(self):
        self.run_of(self.alice)
        self.assertIsNone(self.store.list_compare_runs(self.alice["id"])[0]["rating"])

    def test_scores_must_cover_every_card_with_integers_0_to_5(self):
        run_id = self.run_of(self.alice)
        bad = [None, {}, {"nonrag": 1, "naive": 2, "adv": 3}, dict(scores(), extra=1), scores(mod=6), scores(mod=-1),
               scores(mod=2.5), scores(mod="3"), scores(mod=True)]
        for value in bad:
            with self.subTest(scores=value), self.assertRaises(ValueError):
                self.store.add_rating(self.alice["id"], run_id, value, "1")
        self.assertEqual(self.store.list_ratings(), [])

    def test_a_run_with_a_failed_or_empty_card_cannot_be_rated(self):
        for card in ({"response": "ครึ่ง", "error": "หยุดแล้ว", "stopped": True}, {"response": "  "}, None):
            run_id = self.run_of(self.alice, answers(mod=card))
            with self.subTest(card=card), self.assertRaises(ValueError):
                self.store.add_rating(self.alice["id"], run_id, scores(), "1")

    def test_only_the_runs_owner_can_rate_it(self):
        run_id = self.run_of(self.alice)
        with self.assertRaises(LookupError):
            self.store.add_rating(self.bob["id"], run_id, scores(), "1")

    def test_rating_outlives_the_history_entry_with_its_own_copy(self):
        run_id = self.run_of(self.alice)
        self.store.add_rating(self.alice["id"], run_id, scores(), "1")
        self.store.clear_compare_runs(self.alice["id"])
        kept = self.store.list_ratings(with_results=True)
        self.assertEqual(len(kept), 1)
        self.assertIsNone(kept[0]["run_id"])
        self.assertEqual(kept[0]["username"], "alice")
        self.assertEqual(kept[0]["results"]["adv"]["response"], "คำตอบ adv")
        self.assertEqual(self.store.get_rating(kept[0]["id"])["prompt"], "ลักทรัพย์ในเวลากลางคืนมีโทษอย่างไร")

    def test_list_ratings_filters_by_time_and_model(self):
        for model in ("a", "b"):
            self.store.add_rating(self.alice["id"], self.run_of(self.alice, model=model), scores(), "1")
        self.assertEqual([r["model"] for r in self.store.list_ratings(model="b")], ["b"])
        self.assertEqual(self.store.list_ratings(until=0), [])
        self.assertEqual(len(self.store.list_ratings(since=0)), 2)

    def test_account_flags_default_off_and_consent_keeps_its_first_time(self):
        self.assertEqual(self.store.account_flags(self.alice["id"]),
                         {"is_admin": False, "research_consent_at": None, "research_consent_version": None})
        first = self.store.record_research_consent(self.alice["id"], "1")["research_consent_at"]
        again = self.store.record_research_consent(self.alice["id"], "2")
        self.assertEqual((again["research_consent_at"], again["research_consent_version"]), (first, "2"))
        self.assertTrue(self.store.set_admin("alice"))
        self.assertTrue(self.store.account_flags(self.alice["id"])["is_admin"])
        self.assertEqual(self.store.account_flags(self.alice["id"])["research_consent_version"], "2")
        self.assertTrue(self.store.set_admin("ALICE", False))
        self.assertFalse(self.store.account_flags(self.alice["id"])["is_admin"])
        self.assertFalse(self.store.set_admin("nobody"))


# ---------------------------------------------------------------- routes
class RatingRouteTests(ResearchTestCase):
    def test_me_reports_admin_and_consent(self):
        user = api(self.alice).get("/api/auth/me").json()["user"]
        self.assertEqual((user["is_admin"], user["research_consent"]), (False, False))
        self.store.set_admin("alice")
        self.consent(self.alice)
        user = api(self.alice).get("/api/auth/me").json()["user"]
        self.assertEqual((user["is_admin"], user["research_consent"]), (True, True))

    def test_rating_needs_consent_first(self):
        run_id = self.run_of(self.alice)
        r = api(self.alice).post(f"/api/history/{run_id}/rating", json={"scores": scores()})
        self.assertEqual(r.status_code, 403)
        self.assertTrue(r.json()["consent_required"])
        self.assertEqual(self.store.list_ratings(), [])

    def test_consent_must_be_for_the_current_notice(self):
        r = api(self.alice).post("/api/research/consent", json={"version": "0"})
        self.assertEqual(r.status_code, 409)
        r = api(self.alice).post("/api/research/consent", json={"version": server.RESEARCH_CONSENT_VERSION})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["user"]["research_consent"])

    def test_consent_to_an_older_notice_asks_again(self):
        self.store.record_research_consent(self.alice["id"], "0")
        run_id = self.run_of(self.alice)
        r = api(self.alice).post(f"/api/history/{run_id}/rating", json={"scores": scores()})
        self.assertEqual(r.status_code, 403)

    def test_rate_then_locked(self):
        self.consent(self.alice)
        run_id = self.run_of(self.alice)
        r = api(self.alice).post(f"/api/history/{run_id}/rating", json={"scores": scores()})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["rating"]["scores"], scores())
        again = api(self.alice).post(f"/api/history/{run_id}/rating", json={"scores": scores(mod=5)})
        self.assertEqual(again.status_code, 409)
        history = api(self.alice).get("/api/history").json()["runs"]
        self.assertEqual(history[0]["rating"]["scores"], scores())
        self.assertEqual(self.store.list_ratings()[0]["rubric_version"], server.RATING_RUBRIC_VERSION)

    def test_bad_ratings_are_rejected(self):
        self.consent(self.alice)
        self.consent(self.bob)
        run_id = self.run_of(self.alice)
        failed = self.run_of(self.alice, answers(adv={"response": "", "error": "boom"}))
        cases = [(self.alice, run_id, {"scores": scores(adv=9)}, 400),
                 (self.alice, run_id, {}, 400),
                 (self.alice, failed, {"scores": scores()}, 400),
                 (self.bob, run_id, {"scores": scores()}, 404),
                 (self.alice, 999, {"scores": scores()}, 404)]
        for user, rid, body, status in cases:
            with self.subTest(body=body, status=status):
                r = api(user).post(f"/api/history/{rid}/rating", json=body)
                self.assertEqual(r.status_code, status)
                self.assertIn("error", r.json())
        self.assertEqual(self.store.list_ratings(), [])

    def test_rating_needs_login(self):
        self.assertEqual(api(None).post("/api/history/1/rating", json={"scores": scores()}).status_code, 401)


class AdminRouteTests(ResearchTestCase):
    def setUp(self):
        super().setUp()
        self.store.set_admin("alice")
        for user, sc in ((self.alice, scores(1, 2, 4, 3)), (self.bob, scores(0, 3, 5, 3)), (self.bob, scores(2, 2, 3, 4))):
            self.store.add_rating(user["id"], self.run_of(user), sc, "1")

    def test_non_admins_get_403_and_anonymous_401(self):
        for path in ("/api/admin/ratings", "/api/admin/ratings/1", "/api/admin/export", "/api/admin/usage"):
            with self.subTest(path=path):
                self.assertEqual(api(self.bob).get(path).status_code, 403)
                self.assertEqual(api(None).get(path).status_code, 401)

    def test_admin_page_is_served(self):
        r = api(None).get("/admin")
        self.assertEqual(r.status_code, 200)
        self.assertIn("/static/js/admin.js", r.text)

    def test_summary(self):
        d = api(self.alice).get("/api/admin/ratings").json()
        self.assertEqual(d["keys"], list(KEYS))
        s = d["summary"]
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["per_card"]["adv"]["mean"], 4.0)
        self.assertEqual(s["per_card"]["nonrag"]["distribution"], {"0": 1, "1": 1, "2": 1, "3": 0, "4": 0, "5": 0})
        self.assertEqual(s["best"]["adv"], {"top": 2, "top_alone": 2})
        self.assertEqual(s["best"]["mod"], {"top": 1, "top_alone": 1})
        self.assertEqual(d["raters"], ["alice", "bob"])
        self.assertEqual(len(d["ratings"]), 3)
        self.assertNotIn("results", d["ratings"][0])  # the list stays light; one rating has its answers
        one = api(self.alice).get(f"/api/admin/ratings/{d['ratings'][0]['id']}").json()["rating"]
        self.assertEqual(one["results"]["nonrag"]["response"], "คำตอบ nonrag")

    def test_filters(self):
        c = api(self.alice)
        self.assertEqual(c.get("/api/admin/ratings?model=nope").json()["summary"]["n"], 0)
        self.assertEqual(c.get("/api/admin/ratings?from=2000-01-01&to=2999-12-31").json()["summary"]["n"], 3)
        self.assertEqual(c.get("/api/admin/ratings?to=2000-01-01").json()["summary"]["n"], 0)
        r = c.get("/api/admin/ratings?from=yesterday")
        self.assertEqual((r.status_code, "error" in r.json()), (400, True))
        self.assertEqual(c.get("/api/admin/ratings/999").status_code, 404)

    def test_csv_export(self):
        r = api(self.alice).get("/api/admin/export?format=csv")
        self.assertEqual(r.status_code, 200)
        self.assertIn("attachment", r.headers["content-disposition"])
        text = r.content.decode("utf-8")
        self.assertTrue(text.startswith("﻿"))  # Excel needs the BOM for Thai
        lines = text.lstrip("﻿").splitlines()
        self.assertEqual(lines[0].split(",")[-4:], [f"score_{k}" for k in KEYS])
        self.assertEqual(len(lines), 4)
        self.assertIn("ลักทรัพย์ในเวลากลางคืนมีโทษอย่างไร", lines[1])
        self.assertTrue(lines[1].endswith("1,2,4,3"))

    def test_json_export_has_the_answers(self):
        d = json.loads(api(self.alice).get("/api/admin/export?format=json").content)
        self.assertEqual(len(d["ratings"]), 3)
        self.assertEqual(d["ratings"][0]["results"]["mod"]["response"], "คำตอบ mod")
        self.assertEqual(api(self.alice).get("/api/admin/export?format=xml").status_code, 400)

    def test_usage(self):
        self.store.record_llm_usage(self.bob["id"], "chat", "m", 10, 5)
        d = api(self.alice).get("/api/admin/usage?days=7").json()
        self.assertEqual((d["days"], d["usage"]["calls"]), (7, 1))
        self.assertEqual(api(self.alice).get("/api/admin/usage?days=0").status_code, 400)
        self.assertEqual(api(self.alice).get("/api/admin/usage?days=abc").status_code, 400)


# ---------------------------------------------------------------- research_stats.py
class StatsTests(unittest.TestCase):
    ROWS = [[1, 2, 4, 3], [0, 3, 5, 3], [2, 2, 3, 4], [1, 4, 4, 2], [0, 1, 3, 3], [2, 3, 5, 4]]

    def test_chi2_sf_matches_scipy(self):
        # scipy.stats.chi2.sf(x, df)
        for x, df, want in ((5.3, 1, 0.021325), (5.3, 2, 0.070651), (5.3, 3, 0.151102), (5.3, 4, 0.257877),
                            (12.0, 3, 0.007383), (0.0, 3, 1.0)):
            with self.subTest(x=x, df=df):
                self.assertAlmostEqual(rs.chi2_sf(x, df), want, places=5)

    def test_friedman_matches_scipy_with_ties(self):
        # scipy.stats.friedmanchisquare(*zip(*ROWS)) -> statistic 14.1964..., p 0.0026496...
        f = rs.friedman(self.ROWS)
        self.assertAlmostEqual(f["statistic"], 14.196428571428571, places=6)
        self.assertAlmostEqual(f["p"], 0.0026496, places=6)
        self.assertEqual(f["df"], 3)

    def test_friedman_needs_variation_and_two_runs(self):
        self.assertIsNone(rs.friedman([[3, 3, 3, 3], [2, 2, 2, 2]]))
        self.assertIsNone(rs.friedman([[1, 2, 3, 4]]))

    def test_card_stats_and_ci_match_scipy(self):
        c = rs._card_stats([1, 0, 2, 1, 0, 2])
        self.assertAlmostEqual(c["mean"], 1.0)
        self.assertAlmostEqual(c["sd"], 0.894427, places=5)
        # scipy.stats.t.interval(0.95, 5, loc=1, scale=sd/sqrt(6))
        self.assertAlmostEqual(c["ci95"][0], 0.061347, places=4)
        self.assertAlmostEqual(c["ci95"][1], 1.938653, places=4)
        self.assertEqual(rs._card_stats([4])["ci95"], None)
        self.assertEqual(rs._card_stats([])["mean"], None)

    def test_summary_counts_ties_and_pairs(self):
        s = rs.summarize([{"scores": dict(zip(KEYS, r))} for r in ([5, 5, 1, 1], [0, 1, 2, 2])], KEYS)
        self.assertEqual(s["best"]["nonrag"], {"top": 1, "top_alone": 0})
        self.assertEqual(s["best"]["adv"], {"top": 1, "top_alone": 0})
        pair = next(p for p in s["pairs"] if (p["a"], p["b"]) == ("nonrag", "naive"))
        self.assertEqual((pair["a_higher"], pair["same"], pair["b_higher"]), (0, 1, 1))
        self.assertAlmostEqual(pair["mean_diff"], -0.5)
        self.assertEqual(rs.summarize([], KEYS)["n"], 0)


# ---------------------------------------------------------------- manage_users.py
class ManageUsersAdminTests(ResearchTestCase):
    def test_admin_on_off_and_list(self):
        with patch("manage_users.db.Store", return_value=self.store), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(manage_users.main(["admin", "alice"]), 0)
            self.assertEqual(manage_users.main(["list"]), 0)
        self.assertIn("alice  (admin)", out.getvalue())
        self.assertTrue(self.store.account_flags(self.alice["id"])["is_admin"])
        with patch("manage_users.db.Store", return_value=self.store), redirect_stdout(io.StringIO()):
            self.assertEqual(manage_users.main(["admin", "alice", "--off"]), 0)
        self.assertFalse(self.store.account_flags(self.alice["id"])["is_admin"])
        with patch("manage_users.db.Store", return_value=self.store), patch("sys.stderr", io.StringIO()):
            self.assertEqual(manage_users.main(["admin", "nobody"]), 1)


if __name__ == "__main__":
    unittest.main()
