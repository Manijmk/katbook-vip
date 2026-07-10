#!/usr/bin/env bash
# Brings up the full KAVES production stack on the GPU server, in order:
# infra containers -> vLLM -> orchestrator worker -> API. Run from the
# project root: ./scripts/start_prod.sh
#
# One-time setup (not done by this script — see docs/DEPLOYMENT.md):
#   - pip install -r requirements/production.txt (torch cu128 index FIRST)
#   - python -m spacy download en_core_web_trf
#   - accept pyannote gated model terms on huggingface.co, set HF_TOKEN
#   - cp .env.example .env.prod and fill in real values
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# See start_dev.sh for why this matters — without it, log lines sit in an
# in-memory buffer instead of reaching the .log files in real time.
export PYTHONUNBUFFERED=1

ENV_FILE="${ENV_FILE:-.env.prod}"
if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE — copy .env.example to $ENV_FILE and fill in real values first." >&2
  exit 1
fi
set -a; source "$ENV_FILE"; set +a

mkdir -p logs

echo "== 1/4 infra containers (postgres, rabbitmq, qdrant, elasticsearch, redis) =="
docker compose -f ops/docker-compose.yml up -d
for i in $(seq 1 30); do
  docker exec kaves-pg pg_isready -U katbook >/dev/null 2>&1 && break
  sleep 2
done

echo "== 2/4 vLLM (${LLM_MODEL:-Qwen/Qwen3-32B-AWQ}) on :8001 =="
nohup python -m vllm.entrypoints.openai.api_server \
  --model "${LLM_MODEL:-Qwen/Qwen3-32B-AWQ}" \
  --quantization awq \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --port 8001 \
  --disable-log-requests \
  > logs/vllm.log 2>&1 &
echo $! > logs/vllm.pid
for i in $(seq 1 60); do
  curl -sf http://localhost:8001/health >/dev/null 2>&1 && break
  sleep 5
done
curl -sf http://localhost:8001/health >/dev/null 2>&1 || { echo "vLLM did not become healthy — see logs/vllm.log" >&2; exit 1; }

echo "== 3/4 orchestrator worker =="
nohup python -m orchestrator.worker > logs/worker.log 2>&1 &
echo $! > logs/worker.pid

echo "== 4/4 API (uvicorn, :8000) =="
nohup python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1 \
  > logs/api.log 2>&1 &
echo $! > logs/api.pid

sleep 2
echo
echo "Started. PIDs: vllm=$(cat logs/vllm.pid) worker=$(cat logs/worker.pid) api=$(cat logs/api.pid)"
echo "Check:  curl http://localhost:8000/ready"
echo "Logs:   logs/{vllm,worker,api}.log"
echo "Stop:   ./scripts/stop_prod.sh"
