#!/usr/bin/env bash
# One-shot local/CPU startup: infra containers -> Ollama -> orchestrator
# worker -> API, all backgrounded and health-gated. Run from the project
# root: ./scripts/start_dev.sh
#
# One-time setup (not done by this script — see docs/LOCAL_SETUP.md):
#   - pyenv + venv + `pip install -r requirements/dev-*.txt` (per file)
#   - yolov10n.pt downloaded into the project root
#   - ollama installed
#   - cp .env.dev .env
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Python fully buffers stdout when it isn't a terminal (i.e. once redirected
# to a log file below) — without this, log lines sit in an in-memory buffer
# and don't actually reach the .log files until it fills or the process
# exits, making "is it actually doing anything?" impossible to tell live.
export PYTHONUNBUFFERED=1

ENV_FILE="${ENV_FILE:-.env}"
if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE — cp .env.dev .env first (see docs/LOCAL_SETUP.md)." >&2
  exit 1
fi
set -a; source "$ENV_FILE"; set +a
LLM_MODEL="${LLM_MODEL:-qwen2.5:3b}"

# Auto-activate the venv if this shell isn't already in one — keeps this a
# true one-shot command rather than requiring `source .venv/bin/activate`
# as a separate manual step every time.
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi

mkdir -p logs

echo "== 1/4 infra containers (postgres, rabbitmq, qdrant, elasticsearch, redis) =="
docker compose -f ops/docker-compose.yml up -d
for i in $(seq 1 30); do
  docker exec kaves-pg pg_isready -U katbook >/dev/null 2>&1 && break
  sleep 2
done

echo "== 2/4 Ollama (${LLM_MODEL}) =="
if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  nohup ollama serve > logs/ollama.log 2>&1 &
  echo $! > logs/ollama.pid
  for i in $(seq 1 30); do
    curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
    sleep 2
  done
fi
if ! curl -sf http://localhost:11434/api/tags 2>/dev/null | grep -q "\"${LLM_MODEL}\""; then
  echo "   model ${LLM_MODEL} not found locally — pulling (one-time, several GB)..."
  ollama pull "${LLM_MODEL}"
fi

echo "== 3/4 orchestrator worker =="
nohup python -m orchestrator.worker > logs/worker.log 2>&1 &
echo $! > logs/worker.pid

echo "== 4/4 API (uvicorn, :8000) =="
nohup python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload \
  > logs/api.log 2>&1 &
echo $! > logs/api.pid

echo -n "Waiting for /ready"
for i in $(seq 1 60); do
  if curl -sf http://localhost:8000/ready >/dev/null 2>&1; then
    echo " — up."
    break
  fi
  echo -n "."
  sleep 2
done

echo
echo "Started. PIDs: worker=$(cat logs/worker.pid) api=$(cat logs/api.pid)"
echo "Check:  curl http://localhost:8000/ready"
echo "UI:     http://localhost:8000/ui/"
echo "Logs:   logs/{worker,api,ollama}.log"
echo "Stop:   ./scripts/stop_dev.sh"
