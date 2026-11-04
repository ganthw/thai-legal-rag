#!/usr/bin/env bash
# Put a tagged release on the production server, or go back to the one before.
# Runs on the developer machine (Git Bash on Windows is fine); talks to the
# server over ssh.
#
#   deploy/deploy.sh v2.0.1                  test the tag, upload it, switch to it
#   deploy/deploy.sh rollback                switch back to the previous release
#   deploy/deploy.sh status                  what runs now, what is kept, health
#   deploy/deploy.sh config-diff             deploy/systemd/* + deploy/Caddyfile vs the server's
#   options for a deploy:
#     --requirements FILE   pins to install when the tag has no rag_webapp/requirements-server.txt
#     --no-switch           only build ~/releases/<tag> (used for the one-time migration)
#     --skip-tests          don't run the tag's unit tests first
#
# Server layout (user rag):
#   ~/releases/vX.Y.Z/             one tag's code (git archive) + its own .venv + VERSION
#   ~/shared/                      what every release uses, symlinked into each one:
#                                  judgments_json, embedding_index/data, rag_pipeline/data,
#                                  rag_pipeline/embeddings, rag_webapp/data (app.db, backups), .env
#   ~/app -> ~/releases/<current>  systemd, Caddy and the timers only know ~/app
#   ~/releases/.previous -> <the release before>    what `rollback` goes back to
# Only current + previous stay on the server; any older tag comes back from git
# with `deploy.sh <tag>`.
#
# A deploy: run the tag's tests in a clean checkout -> upload `git archive <tag>`
# into ~/releases/<tag> (never over a finished one) -> link ~/shared -> build
# .venv from the pinned list -> back up app.db -> point ~/app at it -> restart ->
# wait for /api/health (db + index ok, version = tag); if it doesn't come up,
# point ~/app back and restart the old one. On success: drop releases other than
# current/previous, and move the local `live` branch to the tag.
set -euo pipefail

HOST=${RAG_DEPLOY_HOST:-rag@<server-ip>}
KEY=${RAG_DEPLOY_KEY:-$HOME/.ssh/id_ed25519_hetzner}
cd "$(dirname "$0")/.."

die() { echo "deploy: $*" >&2; exit 1; }
ssh_() { ssh -i "$KEY" -o BatchMode=yes "$HOST" "$@"; }
remote() { ssh_ bash .rag-deploy.sh "$@"; }

usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

# ---------------------------------------------------------------- server half
# Copied to ~/.rag-deploy.sh on every run, so the server always has the
# version that matches this script (and stdin stays free for the tar upload).
remote_script() { cat <<'REMOTE'
set -euo pipefail
RELEASES=$HOME/releases SHARED=$HOME/shared APP=$HOME/app
SHARED_PATHS="judgments_json embedding_index/data rag_pipeline/data rag_pipeline/embeddings rag_webapp/data .env"
HEALTH=http://127.0.0.1:8000/api/health

say() { echo "[server] $*"; }
fail() { echo "[server] ERROR: $*" >&2; exit 1; }
current() { if [ -L "$APP" ]; then basename "$(readlink "$APP")"; fi; }
previous() { if [ -L "$RELEASES/.previous" ]; then basename "$(readlink "$RELEASES/.previous")"; fi; }
finished() { [ -d "$RELEASES/$1" ] && [ ! -e "$RELEASES/$1/.incomplete" ]; }

cmd_current() { current; }

cmd_unpack() {  # stdin = git archive of the tag
  local tag=$1 dir=$RELEASES/$1
  [ "$tag" != "$(current)" ] || fail "$tag is the release running now"
  if finished "$tag"; then
    fail "$dir already exists and releases are never overwritten (to go back to it: deploy.sh rollback; otherwise tag a new version)"
  fi
  rm -rf "$dir"; mkdir -p "$dir"; touch "$dir/.incomplete"
  tar -xf - -C "$dir"
}

cmd_requirements() { cat > "$RELEASES/$1/.venv-requirements.txt"; }

cmd_build() {
  local tag=$1 sha=$2 dir=$RELEASES/$1 p
  [ -e "$dir/.incomplete" ] || fail "$dir was not unpacked by this run"
  for p in $SHARED_PATHS; do
    if [ -e "$dir/$p" ] && [ ! -L "$dir/$p" ]; then fail "$p is inside the tag; it must come from $SHARED"; fi
    ln -sfn "$SHARED/$p" "$dir/$p"
  done
  say "building $tag/.venv (pip, ~1-3 min)"
  python3 -m venv "$dir/.venv"
  "$dir/.venv/bin/pip" install --quiet --disable-pip-version-check --no-input -r "$dir/.venv-requirements.txt"
  "$dir/.venv/bin/pip" check
  printf '%s %s %s\n' "$tag" "$sha" "$(date -Iseconds)" > "$dir/VERSION"
  rm "$dir/.incomplete"
  say "built $dir ($(du -sh "$dir" | cut -f1))"
}

point_app() { ln -sfn "$RELEASES/$1" "$APP.new" && mv -T "$APP.new" "$APP"; }
restart() { sudo -n systemctl restart rag-webapp; }

backup_db() {
  say "backing up app.db -> shared/rag_webapp/data/backups/pre-deploy/"
  (cd "$APP/rag_webapp" && "$APP/.venv/bin/python" backup_db.py --dir data/backups/pre-deploy --keep 10)
}

wait_healthy() {  # $1 = the release that should answer; up to ~2 min (index load ~10 s)
  local i code
  for i in $(seq 1 60); do
    code=$(curl -s -m 5 -o /tmp/rag-health.json -w '%{http_code}' "$HEALTH" || true)
    if [ "$code" = 200 ] || [ "$code" = 503 ]; then
      if python3 - "$1" /tmp/rag-health.json <<'PY'
import json, sys
want, path = sys.argv[1], sys.argv[2]
h = json.load(open(path, encoding="utf-8"))
# db + index are this server's job; the LLM is RunPod's, so it only warns.
# Releases before VERSION existed don't report one -- take them as `want`.
ok = h.get("db", {}).get("ok") and h.get("index", {}).get("ok") and h.get("version", want) == want
if ok and not h.get("llm", {}).get("ok"):
    print("[server] warning: the LLM check failed (RunPod side), not a reason to roll back:", h.get("llm"))
sys.exit(0 if ok else 1)
PY
      then return 0; fi
    fi
    sleep 2
  done
  return 1
}

prune() {  # keep current + previous only
  local keep1 keep2 d n
  keep1=$(current); keep2=$(previous)
  for d in "$RELEASES"/v*; do
    [ -d "$d" ] || continue
    n=$(basename "$d")
    if [ "$n" = "$keep1" ] || [ "$n" = "$keep2" ]; then continue; fi
    say "removing release $n"; rm -rf "$d"
  done
}

cmd_activate() {
  local tag=$1 old
  finished "$tag" || fail "$RELEASES/$tag is not a finished release"
  [ -L "$APP" ] || fail "$APP is still a plain folder -- move to the releases layout first"
  old=$(current)
  [ "$old" != "$tag" ] || fail "$tag already runs"
  backup_db
  say "switching $old -> $tag"
  point_app "$tag"; restart
  if wait_healthy "$tag"; then
    ln -sfn "$RELEASES/$old" "$RELEASES/.previous"
    prune
    say "running $tag (previous: $old)"
  else
    say "$tag did not come up healthy -- last log lines:"
    sudo -n journalctl -u rag-webapp -n 30 --no-pager || true
    say "going back to $old"
    point_app "$old"; restart
    wait_healthy "$old" || say "WARNING: $old is not healthy either -- see journalctl -u rag-webapp"
    fail "deploy of $tag failed; it stays in $RELEASES/$tag to look at and is removed by the next deploy"
  fi
}

cmd_rollback() {
  local cur prev
  cur=$(current); prev=$(previous)
  [ -n "$prev" ] && finished "$prev" || fail "there is no previous release to go back to"
  backup_db
  say "rolling back $cur -> $prev"
  point_app "$prev"; restart
  wait_healthy "$prev" || fail "$prev is not healthy after the rollback -- see journalctl -u rag-webapp"
  ln -sfn "$RELEASES/$cur" "$RELEASES/.previous"
  say "running $prev (previous: $cur)"
}

cmd_status() {
  echo "current:  $(current)"
  echo "previous: $(previous)"
  du -sh "$RELEASES"/v* 2>/dev/null || true
  curl -s -m 5 "$HEALTH" | python3 -c '
import json, sys
h = json.load(sys.stdin)
parts = {k: (v.get("ok") if isinstance(v, dict) else v) for k, v in h.items() if k != "ok"}
print("health:", "ok" if h.get("ok") else "NOT ok", parts)' || echo "health: no answer"
}

cmd=$1; shift
case $cmd in
  current|unpack|requirements|build|activate|rollback|status) "cmd_$cmd" "$@" ;;
  *) fail "unknown command $cmd" ;;
esac
REMOTE
}

# ----------------------------------------------------------------- local half
upload_remote_script() { remote_script | tr -d '\r' | ssh_ "cat > .rag-deploy.sh"; }

set_live() {  # the local `live` branch = what the server runs
  local tag=$1
  if [ "$(git symbolic-ref -q --short HEAD || true)" = live ]; then
    echo "deploy: live is checked out here; move it to $tag yourself" >&2
  else
    git update-ref refs/heads/live "$(git rev-parse "refs/tags/$tag^{commit}")"
    echo "local branch live -> $tag"
  fi
}

run_tests() {  # the tag's own tests, in a clean checkout of it
  local tag=$1 wt=$2 dir out
  git worktree add --quiet --detach "$wt" "$tag"
  for dir in rag_webapp rag_pipeline; do
    echo "tests: $dir @ $tag"
    if ! out=$(cd "$wt/$dir" && PYTHONIOENCODING=utf-8 python -m unittest discover -s tests 2>&1); then
      echo "$out"; die "tests failed in $dir @ $tag"
    fi
    echo "$out" | grep -E '^(Ran|OK)' || true
  done
}

deploy() {
  local tag=$1 no_switch="" skip_tests="" req="" sha tmp
  shift
  while [ $# -gt 0 ]; do
    case $1 in
      --no-switch) no_switch=1 ;;
      --skip-tests) skip_tests=1 ;;
      --requirements) [ $# -ge 2 ] || usage; req=$2; shift ;;
      *) usage ;;
    esac
    shift
  done
  [[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "a release is a tag like v2.0.1, not '$tag'"
  [ "$(git cat-file -t "refs/tags/$tag" 2>/dev/null)" = tag ] || die "no annotated tag $tag"
  sha=$(git rev-parse --short "refs/tags/$tag^{commit}")

  tmp=$(mktemp -d)
  trap 'git worktree remove --force "'"$tmp"'/wt" 2>/dev/null || true; rm -rf "'"$tmp"'"' EXIT
  if [ -n "$req" ]; then
    cp "$req" "$tmp/req.txt"
  elif ! git show "refs/tags/$tag:rag_webapp/requirements-server.txt" > "$tmp/req.txt" 2>/dev/null; then
    die "$tag has no rag_webapp/requirements-server.txt -- pass --requirements FILE"
  fi

  [ -n "$skip_tests" ] || run_tests "$tag" "$tmp/wt"

  upload_remote_script
  echo "uploading $tag ($sha)"
  git archive --format=tar "refs/tags/$tag" | remote unpack "$tag"
  remote requirements "$tag" < "$tmp/req.txt"
  remote build "$tag" "$sha"
  if [ -n "$no_switch" ]; then
    echo "built ~/releases/$tag; nothing switched (--no-switch)"
    return
  fi
  remote activate "$tag"
  set_live "$tag"
}

config_diff() {  # read-only: the repo copies of the server config vs what is installed
  local f rc=0
  for f in deploy/systemd/* deploy/Caddyfile; do
    local there=/etc/systemd/system/$(basename "$f")
    [ "$f" != deploy/Caddyfile ] || there=/etc/caddy/Caddyfile
    if ! diff -u --label "repo $f" --label "server $there" \
        <(tr -d '\r' < "$f") <(ssh_ sudo -n cat "$there" 2>&1); then rc=1; fi
  done
  [ $rc = 0 ] && echo "server config = deploy/ (systemd units + Caddyfile)"
  return $rc
}

case ${1:-} in
  config-diff) config_diff ;;
  rollback) upload_remote_script; remote rollback; set_live "$(remote current)" ;;
  status) upload_remote_script; remote status ;;
  v*) deploy "$@" ;;
  *) usage ;;
esac
