"""
Unit tests for runpod_watchdog.py: when it decides an endpoint is stuck, the
max-workers 0 -> N restart (always restored), the per-hour cap, alerts, and
which endpoints it watches. RunPod is a fake object; nothing leaves the machine.

Run from rag_webapp/:
    python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["RAG_ENV_FILE"] = os.devnull
import runpod_watchdog as wd  # noqa: E402

STUCK = {"jobs": {"inQueue": 3}, "workers": {"initializing": 1, "running": 0}}
GONE = {"jobs": {"inQueue": 3}, "workers": {}}
OK = {"jobs": {"inQueue": 0}, "workers": {"idle": 1, "ready": 1}}


class FakeRunPod:
    def __init__(self, healths, workers_max=1, fail_set=()):
        self.healths = list(healths)  # returned in order; the last one repeats
        self.max = workers_max
        self.fail_set = set(fail_set)  # values of n whose PATCH fails
        self.sets = []

    def health(self, eid):
        h = self.healths.pop(0) if len(self.healths) > 1 else self.healths[0]
        if isinstance(h, Exception):
            raise h
        return h

    def workers_max(self, eid):
        return self.max

    def set_workers_max(self, eid, n):
        if n in self.fail_set:
            raise requests.HTTPError("403 Forbidden")
        self.sets.append(n)
        self.max = n


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, sec):
        self.t += sec


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.alerts = []
        self.state = {}
        self.clock = Clock()

    def check(self, api, now, **kw):
        wd.check_endpoint(api, "ep1", self.state, now, self.alerts.append,
                          sleep=self.clock.sleep, clock=self.clock, **kw)

    def test_healthy_endpoint_does_nothing(self):
        api = FakeRunPod([OK])
        self.check(api, 0)
        self.assertEqual((api.sets, self.alerts, self.state), ([], [], {}))

    def test_waits_before_restarting(self):
        api = FakeRunPod([STUCK])
        self.check(api, 0)
        self.check(api, wd.STUCK_AFTER - 1)  # a normal cold start is shorter than this
        self.assertEqual((api.sets, self.alerts), ([], []))

    def test_restarts_after_stuck_long_enough(self):
        api = FakeRunPod([STUCK])
        self.check(api, 0)
        api.healths = [STUCK, STUCK, GONE]  # the check, then two polls while draining
        self.check(api, wd.STUCK_AFTER)
        self.assertEqual(api.sets, [0, 1])
        self.assertEqual(api.max, 1)
        self.assertIn("รีสตาร์ต worker แล้ว", self.alerts[-1])
        self.assertTrue(self.state["restarted"])
        self.assertEqual(self.state["stuck_since"], wd.STUCK_AFTER)  # new worker gets a full window

    def test_restores_previous_max_even_if_old_workers_never_go(self):
        api = FakeRunPod([STUCK], workers_max=3)
        self.check(api, 0)
        self.check(api, wd.STUCK_AFTER)
        self.assertEqual(api.sets, [0, 3])
        self.assertGreaterEqual(self.clock.t, wd.DRAIN_WAIT)

    def test_recovery_alert_then_state_cleared(self):
        api = FakeRunPod([STUCK])
        self.check(api, 0)
        self.check(api, wd.STUCK_AFTER)
        api.healths = [OK]
        self.check(api, wd.STUCK_AFTER + 300)
        self.assertIn("กลับมาทำงานแล้ว", self.alerts[-1])
        self.assertNotIn("stuck_since", self.state)
        self.assertNotIn("restarted", self.state)

    def test_caps_restarts_per_hour_then_alerts_once(self):
        api = FakeRunPod([STUCK])
        t = 0
        self.check(api, t)
        for _ in range(wd.MAX_RESTARTS_PER_HOUR):
            t += wd.STUCK_AFTER
            self.check(api, t)
        self.assertEqual(len(api.sets), 2 * wd.MAX_RESTARTS_PER_HOUR)
        t += wd.STUCK_AFTER
        self.check(api, t)
        self.check(api, t + 300)
        self.assertEqual(len(api.sets), 2 * wd.MAX_RESTARTS_PER_HOUR)  # no more restarts
        self.assertEqual(sum("ต้องตรวจเอง" in a for a in self.alerts), 1)
        self.check(api, t + 3600)  # an hour later the cap has rolled over
        self.assertEqual(len(api.sets), 2 * wd.MAX_RESTARTS_PER_HOUR + 2)

    def test_dry_run_changes_nothing(self):
        api = FakeRunPod([STUCK])
        self.check(api, 0)
        self.check(api, wd.STUCK_AFTER, dry_run=True)
        self.assertEqual((api.sets, self.alerts), ([], []))

    def test_endpoint_switched_off_alerts_once_and_is_left_alone(self):
        api = FakeRunPod([STUCK], workers_max=0)
        self.check(api, 0)
        self.check(api, wd.STUCK_AFTER)
        self.assertEqual(api.sets, [])
        self.assertEqual(len(self.alerts), 1)
        self.assertIn("max workers เป็น 0", self.alerts[0])
        api.max, api.healths = 1, [OK]
        self.check(api, wd.STUCK_AFTER + 300)
        self.assertIn("มากกว่า 0 แล้ว", self.alerts[-1])
        self.assertEqual(self.state, {})

    def test_no_permission_alerts_and_counts_the_attempt(self):
        api = FakeRunPod([STUCK], fail_set={0})
        self.check(api, 0)
        self.check(api, wd.STUCK_AFTER)
        self.assertIn("403", self.alerts[-1])
        self.assertEqual(len(self.state["restarts"]), 1)  # failed tries still count toward the cap

    def test_failed_restore_says_to_fix_by_hand(self):
        api = FakeRunPod([STUCK, STUCK, GONE], fail_set={1})
        self.check(api, 0)
        self.check(api, wd.STUCK_AFTER)
        self.assertEqual(api.sets, [0])
        self.assertIn("RunPod console", self.alerts[-1])

    def test_unreachable_alerts_once_then_recovers(self):
        api = FakeRunPod([requests.ConnectionError("down")])
        self.check(api, 0)
        self.check(api, wd.STUCK_AFTER)
        self.check(api, wd.STUCK_AFTER + 300)
        self.assertEqual(len(self.alerts), 1)
        api.healths = [OK]
        self.check(api, wd.STUCK_AFTER + 600)
        self.assertIn("ได้แล้ว", self.alerts[-1])
        self.assertEqual(self.state, {})


class ConfigTest(unittest.TestCase):
    def test_endpoints_from_webapp_settings(self):
        env = {"RAG_MODEL_ENDPOINT": "https://api.runpod.ai/v2/abc/", "RAG_OCR_ENDPOINT": "https://api.runpod.ai/v2/ocr1"}
        self.assertEqual(wd.configured_endpoints(env), ["abc", "ocr1"])

    def test_explicit_list_wins_and_dedups(self):
        env = {"RAG_WATCHDOG_ENDPOINTS": "abc, https://api.runpod.ai/v2/abc,xyz", "RAG_MODEL_ENDPOINT": "other"}
        self.assertEqual(wd.configured_endpoints(env), ["abc", "xyz"])

    def test_nothing_configured(self):
        self.assertEqual(wd.configured_endpoints({}), [])

    def test_state_round_trip_and_bad_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "state.json"
            self.assertEqual(wd.load_state(path), {})
            wd.save_state(path, {"ep1": {"restarts": [1.0]}})
            self.assertEqual(wd.load_state(path), {"ep1": {"restarts": [1.0]}})
            path.write_text("{broken", encoding="utf-8")
            self.assertEqual(wd.load_state(path), {})


if __name__ == "__main__":
    unittest.main()
