#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-status}"
BASE_PORT="${2:-36001}"
NUM_SERVERS="${3:-8}"
LOG_DIR="/data/AC2/AgentGym/runs/webshop_servers"
PID_FILE="$LOG_DIR/pids.txt"
WEBSHOP_BIN="/data/AC2/miniconda3/envs/agentenv-webshop/bin/webshop"
WEBSHOP_ENV_BIN="/data/AC2/miniconda3/envs/agentenv-webshop/bin"

mkdir -p "$LOG_DIR"

start_servers() {
  stop_servers >/dev/null 2>&1 || true
  : > "$PID_FILE"
  export PATH="$WEBSHOP_ENV_BIN:$PATH"
  export JAVA_HOME=$(dirname $(dirname $(readlink -f "$WEBSHOP_ENV_BIN/java")))
  export LD_LIBRARY_PATH="$JAVA_HOME/lib/server:${LD_LIBRARY_PATH:-}"
  for ((i=0; i<NUM_SERVERS; i++)); do
    port=$((BASE_PORT + i))
    nohup "$WEBSHOP_BIN" --host 127.0.0.1 --port "$port" > "$LOG_DIR/port_${port}.log" 2>&1 < /dev/null &
    echo "$! $port" >> "$PID_FILE"
  done
  echo "Launched $NUM_SERVERS WebShop servers ($BASE_PORT..$((BASE_PORT+NUM_SERVERS-1))), waiting for health..."
  for ((i=0; i<NUM_SERVERS; i++)); do
    port=$((BASE_PORT + i))
    ok=0
    for attempt in $(seq 1 90); do
      if curl -sf --max-time 2 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
        ok=1
        break
      fi
      sleep 1
    done
    if [ "$ok" -ne 1 ]; then
      echo "ERROR: WebShop port $port failed to start! Tail log:"
      tail -n 30 "$LOG_DIR/port_${port}.log" || true
      exit 1
    fi
    echo "  port $port: READY"
  done
  echo "All $NUM_SERVERS WebShop servers READY."
}

stop_servers() {
  if [ -f "$PID_FILE" ]; then
    while read -r pid port; do
      [ -n "${pid:-}" ] && kill "$pid" 2>/dev/null || true
    done < "$PID_FILE"
    sleep 1
    while read -r pid port; do
      [ -n "${pid:-}" ] && kill -9 "$pid" 2>/dev/null || true
    done < "$PID_FILE"
    rm -f "$PID_FILE"
  fi
  echo "Stopped WebShop servers."
}

status_servers() {
  for ((i=0; i<NUM_SERVERS; i++)); do
    port=$((BASE_PORT + i))
    if curl -sf --max-time 2 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
      echo "  port $port: UP"
    else
      echo "  port $port: DOWN"
    fi
  done
}

case "$ACTION" in
  start) start_servers ;;
  stop) stop_servers ;;
  status) status_servers ;;
  *) echo "Usage: $0 {start|stop|status} [base_port=36001] [num=8]"; exit 1 ;;
esac
