"""
Watchdog for the RunPod Serverless endpoints the webapp depends on. A worker
can hang in INITIALIZING for days (2026-10-26: "image ready, model pending
download"); RunPod never marks it unhealthy, and with max workers = 1 it never
starts a replacement, so every request queues until it times out.

One run = one check of each endpoint (a systemd timer runs it every 5 min):
jobs waiting but no worker running for STUCK_AFTER -> set max workers to 0
(RunPod drops the stuck worker), then back to what it was, and send an alert.
At most MAX_RESTARTS_PER_HOUR per endpoint; past that it only alerts, since a
restart won't fix a GPU shortage, a RunPod outage or a broken image.

    python runpod_watchdog.py            # check once
    python runpod_watchdog.py --dry-run  # report what it would do, change nothing

Env: RUNPOD_API_KEY (must be allowed to edit the endpoints),
RAG_WATCHDOG_ENDPOINTS (comma-separated ids or URLs; default RAG_MODEL_ENDPOINT
and RAG_OCR_ENDPOINT), RAG_WATCHDOG_NTFY (an https://ntfy.sh/<topic> URL;
unset = log only), RAG_WATCHDOG_STATE (default data/watchdog_state.json).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

STUCK_AFTER = 15 * 60  # a cold start (image pull + LLM load) takes ~7 min
MAX_RESTARTS_PER_HOUR = 2
DRAIN_WAIT = 120  # how long to wait for the old workers to go before restoring max workers
POLL = 5
TIMEOUT = 20
BUSY = ("idle", "initializing", "ready", "running", "throttled", "unhealthy")


class RunPod:
    def __init__(self, api_key, session=None):
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"

    def _call(self, method, url, **kw):
        r = self.session.request(method, url, timeout=TIMEOUT, **kw)
        r.raise_for_status()
        return r.json()

    def health(self, eid):
        return self._call("GET", f"https://api.runpod.ai/v2/{eid}/health")

    def workers_max(self, eid):
        return int(self._call("GET", f"https://rest.runpod.io/v1/endpoints/{eid}")["workersMax"])

    def set_workers_max(self, eid, n):
        self._call("PATCH", f"https://rest.runpod.io/v1/endpoints/{eid}", json={"workersMax": n})


def endpoint_id(value):
    """'https://api.runpod.ai/v2/abc' or 'abc' -> 'abc'."""
    return value.strip().rstrip("/").rsplit("/", 1)[-1]


def configured_endpoints(environ=os.environ):
    raw = environ.get("RAG_WATCHDOG_ENDPOINTS")
    values = raw.split(",") if raw else [environ.get("RAG_MODEL_ENDPOINT", ""), environ.get("RAG_OCR_ENDPOINT", "")]
    ids = [endpoint_id(v) for v in values if v.strip()]
    return list(dict.fromkeys(ids))


def is_stuck(health):
    """Jobs are waiting and nothing is working on them."""
    return health.get("jobs", {}).get("inQueue", 0) > 0 and health.get("workers", {}).get("running", 0) == 0


def restart_workers(api, eid, sleep=time.sleep, clock=time.time):
    """Max workers -> 0 until the old workers are gone (or DRAIN_WAIT), then back."""
    n = api.workers_max(eid)
    if n < 1:
        raise RuntimeError("max workers is already 0 (switched off on purpose?), not touching it")
    api.set_workers_max(eid, 0)
    try:
        deadline = clock() + DRAIN_WAIT
        while clock() < deadline:
            workers = api.health(eid).get("workers", {})
            if not any(workers.get(k, 0) for k in BUSY):
                break
            sleep(POLL)
    finally:
        try:
            api.set_workers_max(eid, n)
        except Exception as e:
            raise RuntimeError(f"could not set max workers back to {n} -- do it in the RunPod console now: {e}") from e
    return n


def check_endpoint(api, eid, s, now, notify, dry_run=False, sleep=time.sleep, clock=time.time):
    """One check of one endpoint; `s` is its saved state (a dict, updated in place)."""
    try:
        health = api.health(eid)
    except (requests.RequestException, ValueError) as e:
        since = s.setdefault("unreachable_since", now)
        if now - since >= STUCK_AFTER and not s.get("unreachable_alerted"):
            notify(f"[{eid}] เรียก RunPod health ไม่ได้มา {(now - since) // 60:.0f} นาที: {e}")
            s["unreachable_alerted"] = True
        return
    s.pop("unreachable_since", None)
    if s.pop("unreachable_alerted", False):
        notify(f"[{eid}] เรียก RunPod health ได้แล้ว")

    # RunPod sets max workers to 0 by itself after 7 days without requests; the
    # site then can't reach the model at all, and a restart would not help.
    try:
        switched_off = api.workers_max(eid) == 0
    except (requests.RequestException, ValueError, KeyError):
        switched_off = False
    if switched_off:
        if not s.get("off_alerted"):
            notify(f"[{eid}] max workers เป็น 0 — endpoint ปิดอยู่ (RunPod ปิดเองเมื่อไม่มีงาน 7 วัน) ตั้งกลับใน console")
            s["off_alerted"] = True
        return
    if s.pop("off_alerted", False):
        notify(f"[{eid}] max workers กลับมามากกว่า 0 แล้ว")

    if not is_stuck(health):
        if s.get("restarted"):
            notify(f"[{eid}] กลับมาทำงานแล้ว หลังรีสตาร์ต worker (คิวว่าง/มี worker รันอยู่)")
        for key in ("stuck_since", "restarted", "gave_up"):
            s.pop(key, None)
        return

    since = s.setdefault("stuck_since", now)
    if now - since < STUCK_AFTER:
        return
    restarts = [t for t in s.get("restarts", []) if now - t < 3600]
    s["restarts"] = restarts
    jobs, workers = health.get("jobs", {}), health.get("workers", {})
    detail = f"คิว {jobs.get('inQueue', 0)} งาน, workers {json.dumps(workers)}"
    if len(restarts) >= MAX_RESTARTS_PER_HOUR:
        if not s.get("gave_up"):
            notify(f"[{eid}] ยังค้างหลังรีสตาร์ต {len(restarts)} ครั้งในชั่วโมงนี้ — ต้องตรวจเอง ({detail})")
            s["gave_up"] = True
        return
    if dry_run:
        print(f"[watchdog] {eid}: stuck {(now - since) // 60:.0f} min ({detail}) -- would restart (dry run)")
        return
    s["restarts"] = restarts + [now]
    s["stuck_since"] = now  # give the new worker a full STUCK_AFTER before judging it
    try:
        n = restart_workers(api, eid, sleep=sleep, clock=clock)
    except Exception as e:
        notify(f"[{eid}] ค้าง ({detail}) แต่รีสตาร์ต worker ไม่สำเร็จ: {e}")
        return
    s["restarted"] = True
    notify(f"[{eid}] ค้างมา {(now - since) // 60:.0f} นาที ({detail}) — รีสตาร์ต worker แล้ว (max workers 0 → {n})")


def load_state(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    tmp.replace(path)


def make_notifier(url, session=None):
    def notify(msg):
        print(f"[watchdog] {msg}", flush=True)
        if not url:
            return
        try:
            (session or requests).post(url, data=msg.encode("utf-8"), timeout=TIMEOUT,
                                       headers={"Title": "thai-legal-rag watchdog", "Tags": "warning"})
        except requests.RequestException as e:
            print(f"[watchdog] ntfy failed: {e}", file=sys.stderr, flush=True)
    return notify


def main(argv=None):
    parser = argparse.ArgumentParser(description="Restart stuck RunPod workers")
    parser.add_argument("--dry-run", action="store_true", help="report only, change nothing")
    args = parser.parse_args(argv)
    key = os.environ.get("RUNPOD_API_KEY")
    endpoints = configured_endpoints()
    if not key or not endpoints:
        print("watchdog: RUNPOD_API_KEY and at least one endpoint are required", file=sys.stderr)
        return 1
    state_path = os.environ.get("RAG_WATCHDOG_STATE") or Path(__file__).resolve().parent / "data" / "watchdog_state.json"
    state = load_state(state_path)
    api = RunPod(key)
    notify = make_notifier(os.environ.get("RAG_WATCHDOG_NTFY"))
    for eid in endpoints:
        check_endpoint(api, eid, state.setdefault(eid, {}), time.time(), notify, dry_run=args.dry_run)
    save_state(state_path, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
