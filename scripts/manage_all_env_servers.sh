#!/usr/bin/env bash
# Unified Environment Server Manager for WebShop (36001..), BabyAI (36101..), TextCraft (36201..)
# Usage: manage_all_env_servers.sh {start|stop|status|heal_port} {webshop|babyai|textcraft} [base_port] [num_servers]
set -euo pipefail

ACTION="${1:-status}"
ENV_TYPE="${2:-babyai}"
BASE_PORT="${3:-}"
NUM_SERVERS="${4:-16}"

ROOT="/data/AC2/AgentGym"
case "$ENV_TYPE" in
  webshop)
    BASE_PORT="${BASE_PORT:-36001}"
    LOG_DIR="$ROOT/runs/webshop_servers"
    ENV_BIN="/data/AC2/miniconda3/envs/agentenv-webshop/bin"
    SRV_BIN="$ENV_BIN/webshop"
    SRV_CWD="$ROOT"
    PROC_TAG="webshop --host 127\.0\.0\.1 --port"
    ;;
  babyai)
    BASE_PORT="${BASE_PORT:-36101}"
    LOG_DIR="$ROOT/runs/babyai_servers"
    ENV_BIN="/data/AC2/miniconda3/envs/agentenv-babyai/bin"
    SRV_BIN="$ENV_BIN/babyai"
    SRV_CWD="$ROOT/AgentGym/agentenv-babyai"
    PROC_TAG="babyai --host 127\.0\.0\.1 --port"
    ;;
  textcraft)
    BASE_PORT="${BASE_PORT:-36201}"
    LOG_DIR="$ROOT/runs/textcraft_servers"
    ENV_BIN="/data/AC2/miniconda3/envs/agentenv-textcraft/bin"
    SRV_BIN="$ENV_BIN/textcraft"
    SRV_CWD="$ROOT/AgentGym/agentenv-textcraft"
    PROC_TAG="textcraft --host 127\.0\.0\.1 --port"
    ;;
  *)
    echo "Unknown env_type: $ENV_TYPE (expected webshop|babyai|textcraft)"
    exit 1
    ;;
esac

PID_FILE="$LOG_DIR/pids.txt"
mkdir -p "$LOG_DIR"

launch_one_port() {
  local port="$1"
  (
    cd "$SRV_CWD"
    export PATH="$ENV_BIN:$PATH"
    if [[ "$ENV_TYPE" == "webshop" ]]; then
      export JAVA_HOME=$(dirname $(dirname $(readlink -f "$ENV_BIN/java")))
      export LD_LIBRARY_PATH="$JAVA_HOME/lib/server:${LD_LIBRARY_PATH:-}"
    fi
    nohup "$SRV_BIN" --host 127.0.0.1 --port "$port" >> "$LOG_DIR/port_${port}.log" 2>&1 </dev/null &
    echo "$! $port" >> "$PID_FILE"
  )
}

wait_port_ready() {
  local port="$1"
  local max_sec="${2:-45}"
  for _attempt in $(seq 1 "$max_sec"); do
    if curl -sf --max-time 2 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start_servers() {
  stop_servers >/dev/null 2>&1 || true
  : > "$PID_FILE"
  for ((i=0; i<NUM_SERVERS; i++)); do
    port=$((BASE_PORT + i))
    : > "$LOG_DIR/port_${port}.log"
    launch_one_port "$port"
  done
  echo "Launched $NUM_SERVERS $ENV_TYPE servers ($BASE_PORT..$((BASE_PORT+NUM_SERVERS-1))), waiting for health..."
  for ((i=0; i<NUM_SERVERS; i++)); do
    port=$((BASE_PORT + i))
    if ! wait_port_ready "$port" 90; then
      echo "ERROR: $ENV_TYPE port $port failed to start! Tail log:"
      tail -n 30 "$LOG_DIR/port_${port}.log" || true
      exit 1
    fi
  done
  echo "All $NUM_SERVERS $ENV_TYPE servers READY ($BASE_PORT..$((BASE_PORT+NUM_SERVERS-1)))."
}

stop_servers() {
  if [[ -f "$PID_FILE" ]]; then
    while read -r pid port; do
      [[ -n "${pid:-}" ]] && kill "$pid" 2>/dev/null || true
    done < "$PID_FILE"
    sleep 1
    while read -r pid port; do
      [[ -n "${pid:-}" ]] && kill -9 "$pid" 2>/dev/null || true
    done < "$PID_FILE"
    rm -f "$PID_FILE"
  fi
  pkill -f "[${ENV_TYPE:0:1}]${ENV_TYPE:1} --host 127\.0\.0\.1 --port" 2>/dev/null || true
  echo "Stopped $ENV_TYPE servers."
}

status_servers() {
  local up=0
  local down=0
  for ((i=0; i<NUM_SERVERS; i++)); do
    port=$((BASE_PORT + i))
    if curl -sf --max-time 2 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
      up=$((up + 1))
    else
      down=$((down + 1))
      echo "  $ENV_TYPE port $port: DOWN"
    fi
  done
  echo "$ENV_TYPE servers: ${up}/${NUM_SERVERS} UP (down=${down})"
}

heal_port() {
  local port="$BASE_PORT"
  pkill -f "[${ENV_TYPE:0:1}]${ENV_TYPE:1} --host 127\.0\.0\.1 --port ${port}($| )" 2>/dev/null || true
  sleep 1
  launch_one_port "$port"
  if wait_port_ready "$port" 45; then
    echo "OK: $ENV_TYPE port $port recovered."
    return 0
  else
    echo "ERROR: $ENV_TYPE port $port failed to recover."
    return 1
  fi
}

case "$ACTION" in
  start) start_servers ;;
  stop) stop_servers ;;
  status) status_servers ;;
  heal_port) heal_port ;;
  *) echo "Usage: $0 {start|stop|status|heal_port} {webshop|babyai|textcraft} [base_port] [num_servers]"; exit 1 ;;
esac
