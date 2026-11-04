# Setting up the production server from scratch

How the live server (`thai-legal-rag`, https://<server-ip-dashed>.sslip.io) is built,
so it can be rebuilt on a new machine. Day-to-day deploys don't need any of
this: `deploy/deploy.sh vX.Y.Z` (see the header of deploy.sh).

The config files in this folder are copies of what runs on the server:
`systemd/*` → `/etc/systemd/system/`, `Caddyfile` → `/etc/caddy/Caddyfile`,
`env.production.example` → `~/shared/.env` (with the secrets filled in).
`deploy/deploy.sh config-diff` shows any difference between them and the server.
When you change one on the server, copy it back here (and the other way round).

## 1. The machine (Hetzner Cloud console)

- Type **CAX31** (Arm64, 8 vCPU, 16 GB RAM, 160 GB disk), Ubuntu 24.04, location
  Nuremberg, public IPv4, **Backups** on. RAM is the constraint: the web app
  takes ~6.5 GB (index + embeddings), plus Caddy and the OS.
- Firewall `rag-fw`: inbound only TCP 22, 80, 443.
- SSH key: `~/.ssh/id_ed25519_hetzner` on the laptop (it exists already; don't make a new one).

## 2. Base system (as root, once)

```
timedatectl set-timezone Asia/Bangkok            # the db backup timer runs at 03:30 Thai time
adduser rag && usermod -aG sudo rag
echo 'rag ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/90-rag && chmod 440 /etc/sudoers.d/90-rag   # deploy.sh uses sudo -n
mkdir -p /home/rag/.ssh && cp ~/.ssh/authorized_keys /home/rag/.ssh/ && chown -R rag:rag /home/rag/.ssh

apt update && apt install -y python3-venv caddy fail2ban unattended-upgrades
dpkg-reconfigure -plow unattended-upgrades       # security updates every day

fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab
```

SSH: keys only — `/etc/ssh/sshd_config.d/*.conf` has `PasswordAuthentication no`.
fail2ban: `/etc/fail2ban/jail.d/defaults-debian.conf` with `backend = systemd`,
`banaction = nftables` and `[sshd] enabled = true`.
(As of 2026-11-04 root can still log in with the key Hetzner put in
`/root/.ssh/authorized_keys` — `PermitRootLogin without-password`. Everything
is done as `rag`, so `PermitRootLogin no` would be stricter.)

## 3. Folder layout (as rag)

```
~/releases/vX.Y.Z/     one tag's code + .venv + VERSION (made by deploy.sh)
~/shared/              data every release links to
    judgments_json/                  (1.5 GB, without judgments.jsonl)
    embedding_index/data/            corpus.jsonl
    rag_pipeline/data/               judgment_chunks.jsonl, docid_index.json
    rag_pipeline/embeddings/         chunk embeddings (~5.4 GB) + doc_sparse
    rag_webapp/data/                 app.db, backups/, uploads/, watchdog_state.json
    .env                             chmod 600, from env.production.example
~/app -> ~/releases/<current>        the only path systemd/Caddy/timers know
```

Upload the data from the laptop's repo root (Git Bash; ~9 GB, takes a while):

```
mkdir_remote='mkdir -p ~/shared/embedding_index ~/shared/rag_pipeline ~/shared/rag_webapp/data ~/releases'
ssh -i ~/.ssh/id_ed25519_hetzner rag@<IP> "$mkdir_remote"
tar -cf - --exclude=judgments_json/judgments.jsonl judgments_json embedding_index/data rag_pipeline/data rag_pipeline/embeddings \
  | ssh -i ~/.ssh/id_ed25519_hetzner rag@<IP> 'tar -xf - -C ~/shared'
```

`.env`: copy `env.production.example` to `~/shared/.env`, fill in `RUNPOD_API_KEY`
and `RAG_WATCHDOG_NTFY`, `chmod 600`.

`app.db`: a new server starts with an empty one (made on first start). To move
the real one, restore a backup instead (step 6). **Never upload the laptop's
`rag_webapp/data/app.db`** — it is a different, test database.

## 4. First release

`deploy.sh` switches between releases, so the very first one is linked by hand:

```
deploy/deploy.sh v2.0.1 --no-switch          # on the laptop: tests, upload, .venv
ssh ... 'ln -s releases/v2.0.1 ~/app'
```

Then install the services (step 5). From then on every deploy is
`deploy/deploy.sh vX.Y.Z`; set RAG_DEPLOY_HOST=rag@<IP> if the IP changed.

## 5. Services

```
scp -i ~/.ssh/id_ed25519_hetzner deploy/systemd/* deploy/Caddyfile rag@<IP>:/tmp/
ssh ... 'sudo mv /tmp/rag-* /etc/systemd/system/ && sudo mv /tmp/Caddyfile /etc/caddy/Caddyfile \
  && sudo systemctl daemon-reload \
  && sudo systemctl enable --now rag-webapp rag-db-backup.timer rag-runpod-watchdog.timer \
  && sudo systemctl reload caddy'
```

- `rag-webapp`: `python server.py` (uvicorn) on 127.0.0.1:8000, `MemoryMax=13G`.
- `rag-db-backup.timer`: 03:30 daily, `backup_db.py --keep 14` →
  `~/shared/rag_webapp/data/backups/`.
- `rag-runpod-watchdog.timer`: every 5 min, restarts a stuck RunPod worker and
  alerts via ntfy (deploy/runpod.md).
- Caddy gets the HTTPS certificate for the sslip.io name by itself. On a new
  IP, change both names in the Caddyfile (`<a-b-c-d>.sslip.io` and
  `http://<IP>`), and `flush_interval -1` must stay (token streaming).

Accounts: `cd ~/app/rag_webapp && ~/app/.venv/bin/python manage_users.py add <user>`
(also `passwd`, `list`). Sign-up on the web is closed (`RAG_REGISTRATION_CLOSED=1`).

Check: `curl -s localhost:8000/api/health`, then from the laptop
`python deploy/smoke.py --cases --ocr`.

## 6. Backups and restore

- Daily `app.db` backups on the server, plus Hetzner Backups (whole-machine
  snapshots). **Deleting the server deletes Hetzner's backups too**, so copy the
  db backups to the laptop first:
  `scp -i ~/.ssh/id_ed25519_hetzner "rag@<IP>:shared/rag_webapp/data/backups/app-*.db.gz" ~/Desktop/thai-legal-rag-db-backups/`
- Each deploy/rollback also writes one to `backups/pre-deploy/` (keeps 10).
- Restore: `sudo systemctl stop rag-webapp` →
  `gunzip -c <file> > ~/shared/rag_webapp/data/app.db` → `sudo systemctl start rag-webapp`.
