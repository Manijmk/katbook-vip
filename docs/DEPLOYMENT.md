# Deploying KAVES to the 5090 GPU server

## 1. What to put in the zip

Zip the project root **excluding**:
- `venv/`, `.venv/` — huge, platform-specific, never portable across machines. Recreate on the server instead.
- `.env`, `.env.dev`, `.env.prod` — contain secrets (HF token, DB passwords). Ship `.env.example` only; create the real `.env.prod` directly on the server.
- `__pycache__/`, `*.pyc`
- `logs/`, `data/`, `models/` — runtime output/caches, regenerated on first run
- `archive/` — dead Gen-1/Gen-2 code kept for reference, not needed to run
- `.git/` — not needed to run the app; ship it only if you want history too

Everything else (`api/`, `orchestrator/`, `pipeline/`, `domain/`, `frontend/`, `config.py`,
`gpu_profile.py`, `ops/`, `requirements/`, `scripts/`) ships as-is — same codebase as
dev/Kaggle, env-switched via `KATBOOK_ENV`.

## 2. One-time setup on the server (before the first `start_prod.sh`)

```bash
unzip katbook-vip.zip -d /opt/katbook-vip && cd /opt/katbook-vip

python3 -m venv .venv && source .venv/bin/activate

# CUDA build FIRST (RTX 5090 / Blackwell needs cu128) — see requirements/production.txt
# for the paddlepaddle-gpu and vllm caveats, confirm exact versions at install time.
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/production.txt

python -m spacy download en_core_web_trf
```

- **HF gated models**: accept terms for `pyannote/speaker-diarization-3.1` and
  `pyannote/segmentation-3.0` on huggingface.co (same account as your token), then
  set `HF_TOKEN` in `.env.prod`.
- **YOLOv10/ultralytics is AGPL-3.0** — confirm this is acceptable for your use before
  running stage2b in production; swap to a permissively-licensed detector if not
  (flagged in the gap analysis, still an open decision, not something this script
  can resolve for you).
- Docker + Docker Compose must be installed for `ops/docker-compose.yml`
  (Postgres, RabbitMQ, Qdrant, Elasticsearch, Redis).
- `cp .env.example .env.prod` and fill in real passwords/tokens.

## 3. Start everything

```bash
./scripts/start_prod.sh
```

Brings up infra containers → vLLM (`Qwen/Qwen3-32B-AWQ` by default, port 8001) →
`orchestrator/worker.py` (RabbitMQ consumer) → `api/main.py` (uvicorn, port 8000),
in that order, waiting for each health check before starting the next. Logs go to
`logs/{vllm,worker,api}.log`; PIDs to `logs/*.pid` for `stop_prod.sh`.

Verify: `curl http://localhost:8000/ready` — should report all of Postgres/Qdrant/
Redis/RabbitMQ as healthy. UI at `http://<server-ip>:8000/ui/`.

## 4. GPU tiering — nothing to configure

`gpu_profile.py` detects the GPU and free VRAM at runtime and picks the largest
model tier that fits (Whisper, diarizer, YOLO, SigLIP, etc.) — see
`gpu_profile.log_summary()` output in `logs/worker.log` at startup for what it
actually resolved. No env vars needed for this on a single-GPU box; `GPU_INDEX`
only matters if the server has more than one GPU.

## 5. Ongoing ops (already built, not started automatically)

- `scripts/dlq_consumer.py` — drain the dead-letter queue, alert via
  `ALERT_WEBHOOK_URL`, log to Postgres `failed_jobs`. Run under cron or a
  long-lived process alongside the worker.
- `scripts/reconcile.py` — periodic drift check between Postgres/Qdrant/
  Elasticsearch segment counts. Run under cron.

## Known open gaps (not blockers, not silently fixed — see gap-analysis memory)

- Unused Postgres `embedding FLOAT[]` column: keep or migrate to pgvector — undecided.
- No audio-fingerprint dedup stage yet.
- Tamil/Telugu NER: no model wired in yet (`ner.py` explicitly skips unsupported
  languages rather than mistagging — safe, just incomplete coverage).
