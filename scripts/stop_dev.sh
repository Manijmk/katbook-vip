#!/usr/bin/env bash
# Stops the processes started by start_dev.sh (leaves infra containers and
# Ollama running — pass --all to also stop the infra containers).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for name in api worker ollama; do
  pidfile="logs/${name}.pid"
  if [ -f "$pidfile" ]; then
    pid=$(cat "$pidfile")
    kill "$pid" 2>/dev/null && echo "stopped $name (pid $pid)"
    rm -f "$pidfile"
  fi
done

if [ "${1:-}" = "--all" ]; then
  echo "stopping infra containers..."
  docker compose -f ops/docker-compose.yml down
fi
