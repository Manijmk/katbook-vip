# KAVES — Local (CPU-only) Setup Guide

Complete walkthrough for running the full KAVES pipeline on a local machine
with no GPU, via WSL2/Ubuntu. Written from an actual first-time setup session
— every fix below was hit for real, not theoretical.

**Already set up before and just rebooted?** Skip straight to
[Restarting after a shutdown/reboot](#restarting-after-a-shutdownreboot) —
everything from "0. Prerequisites" through "3. Install Python dependencies"
is one-time only.

---

## 0. Prerequisites

Install these before touching the project:

- **Docker Desktop** with WSL2 integration enabled (Settings → Resources →
  WSL Integration → toggle your Ubuntu distro on).
- **zstd** (needed by the Ollama installer): `sudo apt install -y zstd`
- **Ollama**: `curl -fsSL https://ollama.com/install.sh | sh`
- **pyenv** (this project pins Python 3.11.13 — modern Ubuntu releases often
  ship 3.14+ by default, which most of the pinned ML packages have no wheels
  for yet):
  ```bash
  sudo apt update
  sudo apt install -y build-essential libssl-dev zlib1g-dev libbz2-dev \
    libreadline-dev libsqlite3-dev libffi-dev liblzma-dev
  curl https://pyenv.run | bash
  echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
  echo 'export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
  echo 'eval "$(pyenv init -)"' >> ~/.bashrc
  exec $SHELL
  pyenv install 3.11.13
  ```

### If you're memory-constrained (16GB host RAM or less)

Running Postgres + RabbitMQ + Qdrant + Elasticsearch + Redis + a local LLM +
the full CPU ML pipeline (Whisper, SigLIP, YOLO, PaddleOCR, spaCy, a
multilingual embedder) all at once needs real headroom. WSL2 defaults to
~50% of host RAM, which is too tight. Raise it via `C:\Users\<you>\.wslconfig`
on the **Windows** side (not inside WSL):

```ini
[wsl2]
memory=12GB
swap=4GB
```

Apply it from a **Windows PowerShell window**: `wsl --shutdown`, then reopen
your Ubuntu terminal. Verify with `free -h` inside WSL.

---

## 1. Get the code and enter the project

```bash
cd /home/<you>/katbook-vip     # wherever you cloned/unzipped it
python --version                # pyenv should auto-report 3.11.13 here (.python-version)
```

## 2. Create the virtualenv

```bash
python -m venv .venv
source .venv/bin/activate
which python                    # must be .../katbook-vip/.venv/bin/python
python --version                # must be 3.11.13
```

If either check is wrong, `rm -rf .venv` and redo this step — do not proceed
until both are correct, or every install after this point silently targets
the wrong Python.

## 3. Install Python dependencies

Install **one requirements file at a time** (bundling them together can mask
a mid-install failure and leave later packages silently missing):

```bash
pip install --upgrade pip
pip install torch torchvision
pip install -r requirements/dev-base.txt
pip install -r requirements/dev-audio.txt
pip install -r requirements/dev-visual.txt
pip install -r requirements/dev-storage.txt
pip install -r requirements/dev-nlp.txt
```

Then two packages that need a version newer than what's pinned (both fixed
by pulling latest rather than the stale pin — see Troubleshooting for why):

```bash
pip install -U ultralytics
pip install -U openai
```

spaCy's own downloader can fail to resolve a URL on this stack — install the
model directly instead:

```bash
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl
python -c "import spacy; spacy.load('en_core_web_sm'); print('ok')"
```

System-level binary the pipeline shells out to:

```bash
sudo apt install -y ffmpeg
ffmpeg -version
```

YOLOv10 weights aren't hosted on Ultralytics' own auto-download list, so
fetch the checkpoint manually into the project root (same directory you run
the worker from):

```bash
curl -L -o yolov10n.pt https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.pt
```

## 4. Start infra containers

```bash
docker compose -f ops/docker-compose.yml up -d
docker ps       # expect 5 containers Up: kaves-pg, kaves-rmq, kaves-qdrant, kaves-es, kaves-redis
```

## 5. Start the local LLM

```bash
ollama pull qwen2.5:7b
curl http://localhost:11434/api/tags     # confirm it's listed
```
(`ollama serve` usually isn't needed manually — the installer sets it up as
a background service.)

## 6. Environment file

```bash
cp .env.dev .env
```

## 7. Start the worker (own terminal)

```bash
source .venv/bin/activate
python -m orchestrator.worker
```

Expect, in order: model-loading lines for each stage, then
`[gpu_profile] no GPU detected — CPU mode` followed by one line per stage
showing which (smallest) tier it picked, then
`[Worker] waiting for jobs on katbook.vip.ingest ...`. Leave this running.

## 8. Start the API (another terminal)

```bash
source .venv/bin/activate
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

## 9. Verify and use

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

Open **http://localhost:8000/ui/** — hard-refresh (Ctrl+Shift+R) the first
time to make sure you're not looking at a cached copy of an older frontend.

---

## Restarting after a shutdown/reboot

Everything below assumes the one-time setup (sections 0–3) is already done —
venv exists, packages installed, `yolov10n.pt` already downloaded, `.env`
already created.

### Fast path: one command

```bash
cd /home/<you>/katbook-vip
./scripts/start_dev.sh
```

Brings up infra containers → Ollama → worker → API, each gated on the
previous one's health check, all backgrounded with logs in `logs/{worker,api,ollama}.log`.
Make sure Docker Desktop is already running first (see step 1 below — it
doesn't always auto-start after a Windows reboot). Stop everything with
`./scripts/stop_dev.sh` (add `--all` to also stop the infra containers).

This is the same pattern `scripts/start_prod.sh` uses for the GPU/cloud
server — one command, nothing to babysit across multiple terminals.

### Manual path (if you want to watch each piece separately)

**1. Docker Desktop** — make sure it's actually running on Windows first
(it doesn't always auto-start after a reboot). Give it a few seconds to
finish starting its own WSL integration before the next step.

**2. Infra containers:**
```bash
cd /home/<you>/katbook-vip
docker compose -f ops/docker-compose.yml up -d
docker ps        # expect 5 containers Up: kaves-pg, kaves-rmq, kaves-qdrant, kaves-es, kaves-redis
```
These were created before, so this just restarts the existing containers —
much faster than the first time (no image pulls).

**3. Ollama** — usually already running as a background service after a
reboot; confirm rather than assume:
```bash
curl http://localhost:11434/api/tags   # should list qwen2.5:7b
```
If that fails, `ollama serve &` to start it manually.

**4. Worker** (own terminal):
```bash
cd /home/<you>/katbook-vip
source .venv/bin/activate
python -m orchestrator.worker
```
Wait for `[Worker] waiting for jobs on katbook.vip.ingest ...` before moving on.

**5. API** (another terminal):
```bash
cd /home/<you>/katbook-vip
source .venv/bin/activate
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

**6. Verify, then use:**
```bash
curl http://localhost:8000/ready   # every check should be true — if any is
                                    # false, see the Troubleshooting table
                                    # below before opening the UI
```
Open **http://localhost:8000/ui/**.

To stop everything later: `Ctrl+C` in the worker and API terminals, then
`docker compose -f ops/docker-compose.yml down` (leave off `-v` unless you
want to wipe the Postgres/Qdrant/RabbitMQ data volumes too).

---

## Troubleshooting log (real issues hit, and why)

| Symptom | Cause | Fix |
|---|---|---|
| `pip install`: "Could not open requirements file" | Wrong working directory (e.g. running as a different OS user whose `~` resolves elsewhere) | `cd` to the actual project path, verify with `pwd` |
| `externally-managed-environment` / PEP 668 error | venv wasn't actually active — pip fell through to system Python | `which python` must point inside `.venv` before installing anything |
| `psycopg2-binary` fails to build, wants `pg_config` | Running on Python 3.14 (no prebuilt wheel yet) instead of the pinned 3.11 | Use pyenv to install/activate 3.11.13, recreate the venv |
| `pyenv: version X is not installed` after `pyenv install` | The install step itself was skipped/not actually run | Run `pyenv install 3.11.13` explicitly, watch it compile |
| `.venv/bin/python: No such file or directory` despite `(.venv)` prompt | Stale shell prompt from before a `rm -rf .venv` | `deactivate`, recreate the venv fresh in that terminal |
| `paddlepaddle==2.6.1` — no matching distribution | Version was pulled from PyPI | Repo now pins `2.6.2` |
| `opencv-python` dependency conflict (ultralytics vs. paddleocr) | Two packages want different version ranges | Repo now pins the one version satisfying both: `4.6.0.66` |
| `AttributeError: Can't get attribute 'YOLOv10DetectionModel'` | Pinned `ultralytics==8.2.0` predates native YOLOv10 checkpoint support | `pip install -U ultralytics` |
| `openai` client: `TypeError: ... unexpected keyword argument 'proxies'` | Old `openai` pin calls an `httpx` API that newer `httpx` removed | `pip install -U openai` |
| spaCy model download 404s on a malformed URL | Known quirk in this spaCy version's downloader | Install the model wheel directly (see step 3) |
| `FileNotFoundError: yolov10n.pt` | Ultralytics doesn't know how to auto-fetch YOLOv10 weights | Download the `.pt` file manually into the project root |
| Frontend: "Upload failed: Maximum call stack size exceeded" | A `fetch()` shadow (added for ngrok compatibility) was declared as a `function` instead of a `const ... = function`, so hoisting made it capture itself | Already fixed in `frontend/index.html` — hard-refresh to get the fix |
| Terminals/processes disappearing after a while | WSL2 VM OOM-killing processes under memory pressure (check via `dmesg \| grep -i "killed process"`) | Raise `.wslconfig` memory/swap (step 0), and/or run fewer things at once |
| RabbitMQ: `IncompatibleProtocolError` / connection reset, but broker itself looks idle and healthy | RabbitMQ's `system_memory_high_watermark` alarm (tied to *total system* free RAM, not its own usage) blocks new connections while tripped | `ops/rabbitmq/rabbitmq.conf` now raises the threshold from 40% to 60% — recreate the container after this change: `docker compose -f ops/docker-compose.yml up -d --force-recreate rabbitmq` |
| Docker: "container name already in use" | A container from an unrelated old project happened to reuse the same name | `ops/docker-compose.yml` containers are now named `kaves-*` specifically to avoid this |
| `/ready` shows `"redis": false` and uploads 500 | `JobState` writes to Redis on every new job — if Redis is down/unreachable the upload endpoint errors | Check `docker ps \| grep redis` and `docker logs kaves-redis`; likely the same memory-pressure pattern as RabbitMQ — **this one was still being diagnosed as of last session, verify it's resolved before relying on uploads working** |

## Known still-open item

The Redis-down-causing-500-on-upload issue above was mid-diagnosis when this
doc was written — confirm `docker ps | grep redis` shows it healthy and
`/ready` reports `"redis": true` before trusting uploads to work end-to-end.
