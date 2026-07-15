#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
PYTHON_BIN="$REPO_DIR/venv/bin/python"
PORT="${1:-8766}"
HOST="${HOST:-127.0.0.1}"
LOG_DIR="$ROOT_DIR/reports/dashboard_runs"
LOG_FILE="$LOG_DIR/dashboard-server-${PORT}.log"

mkdir -p "$LOG_DIR"
: > "$LOG_FILE"

log() {
  printf '%s\n' "$*" | tee -a "$LOG_FILE"
}

if [[ ! "$PORT" =~ ^[0-9]+$ ]]; then
  log "Port must be a number, got: $PORT"
  exit 2
fi

if (( PORT < 1024 )); then
  log "Port $PORT is privileged on macOS/Linux and usually requires root."
  log "Use an unprivileged dashboard port such as 8766."
  exit 2
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  log "Python venv not found: $PYTHON_BIN"
  log "Expected to run from LexiLingo/ai-service/venv."
  exit 2
fi

if command -v lsof >/dev/null 2>&1; then
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    log "Port $PORT is already in use. Existing listener:"
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>&1 | tee -a "$LOG_FILE"
    log "Kill that PID or run this script with another port, e.g.:"
    log "  $0 8767"
    exit 1
  fi
fi

log "TRACE-CAG benchmark dashboard"
log "URL: http://$HOST:$PORT/"
log "Root: $ROOT_DIR"
log "Log: $LOG_FILE"
log ""
log "Keep this terminal open. Press Ctrl+C to stop."
log ""

exec "$PYTHON_BIN" "$ROOT_DIR/scripts/benchmark_dashboard.py" \
  --host "$HOST" \
  --port "$PORT" \
  2>&1 | tee -a "$LOG_FILE"
