#!/usr/bin/env bash
# Dedicated Watchdog / Supervisor for AgentGym WebShop B-Tier Pipeline on Kunlun P800-8
# - Monitors pipeline process, 16 WebShop HTTP servers, rollout/train heartbeat, and XPU health
# - Auto-recovers from crashes, hangs (>15m no progress), or dead WebShop servers
# - Gracefully degrades rollout concurrency (4 -> 3 -> 2 -> 1 procs/XPU) on rollout XPU/OOM/hang failures
#   with zero lost trajectories (via cross-shard resume in rollout_worker.py & rollout_8xpu.py)
set -u

BASE_DIR="/data/AC2/AgentGym"
SCRIPTS_DIR="$BASE_DIR/scripts"
RUN_DIR="$BASE_DIR/runs/webshop_b"
EVAL_DIR="$BASE_DIR/eval/webshop_b"
ROLLOUT_DIR="$BASE_DIR/rollouts/webshop_b"
SRV_DIR="$BASE_DIR/runs/webshop_servers"
LOG_FILE="$RUN_DIR/watchdog.log"
PID_FILE="$RUN_DIR/pipeline.pid"
WD_PID_FILE="$RUN_DIR/watchdog.pid"
PROCS_FILE="$RUN_DIR/current_procs_per_gpu"

WEBSHOP_BIN="/data/AC2/miniconda3/envs/agentenv-webshop/bin/webshop"
WEBSHOP_ENV_BIN="/data/AC2/miniconda3/envs/agentenv-webshop/bin"

CHECK_INTERVAL=60        # Check every 60s
STALL_THRESHOLD=900      # 15 min without any log/shard/checkpoint progress => hang
HEARTBEAT_EVERY=5        # Log concise heartbeat every 5 cycles (~5 min)
MAX_RESTARTS=12          # Safety cap on automatic recoveries
NUM_GPUS=8
NUM_SERVERS=16
BASE_PORT=36001
NUM_ITERS=4

mkdir -p "$RUN_DIR" "$SRV_DIR" "$EVAL_DIR" "$ROLLOUT_DIR"

# Prevent duplicate watchdogs
if [[ -f "$WD_PID_FILE" ]]; then
    old_wd=$(cat "$WD_PID_FILE" 2>/dev/null || echo "")
    if [[ -n "$old_wd" && "$old_wd" != "$$" ]] && kill -0 "$old_wd" 2>/dev/null; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [WATCHDOG] Already running with PID ${old_wd}; exiting." >> "$LOG_FILE"
        exit 0
    fi
fi
echo "$$" > "$WD_PID_FILE"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [WATCHDOG] $*" >> "$LOG_FILE"
}

is_pipeline_complete() {
    [[ -f "$EVAL_DIR/iter_${NUM_ITERS}/summary.json" ]] || grep -q "=== ALL B-TIER STAGES COMPLETE" "$RUN_DIR/pipeline.log" 2>/dev/null
}

check_and_heal_servers() {
    for ((i=0; i<NUM_SERVERS; i++)); do
        local port=$((BASE_PORT + i))
        if ! curl -sf --max-time 4 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
            sleep 2
            if ! curl -sf --max-time 4 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
                log "WARN: WebShop server port ${port} unresponsive; restarting single port..."
                pkill -f "[w]ebshop --host 127\.0\.0\.1 --port ${port}($| )" 2>/dev/null || true
                sleep 1
                (
                    export PATH="$WEBSHOP_ENV_BIN:$PATH"
                    export JAVA_HOME=$(dirname $(dirname $(readlink -f "$WEBSHOP_ENV_BIN/java")))
                    export LD_LIBRARY_PATH="$JAVA_HOME/lib/server:${LD_LIBRARY_PATH:-}"
                    nohup "$WEBSHOP_BIN" --host 127.0.0.1 --port "${port}" \
                        >> "$SRV_DIR/port_${port}.log" 2>&1 </dev/null &
                    echo "$! ${port}" >> "$SRV_DIR/pids.txt"
                )
                local ok=0
                for _attempt in $(seq 1 45); do
                    if curl -sf --max-time 3 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
                        ok=1
                        break
                    fi
                    sleep 1
                done
                if [[ "$ok" -eq 1 ]]; then
                    log "OK: WebShop server port ${port} recovered and READY."
                else
                    log "ERROR: WebShop server port ${port} did not answer within 45s; will recheck next cycle."
                fi
            fi
        fi
    done
}

get_latest_activity_epoch() {
    python3 - <<'PYEOF'
import glob, os
paths = [
    "/data/AC2/AgentGym/runs/webshop_b/pipeline.log",
    "/data/AC2/AgentGym/eval/webshop_b/*/shards/shard_*.jsonl",
    "/data/AC2/AgentGym/eval/webshop_b/*/shards/worker_*.log",
    "/data/AC2/AgentGym/eval/webshop_b/*/summary.json",
    "/data/AC2/AgentGym/rollouts/webshop_b/*/shards/shard_*.jsonl",
    "/data/AC2/AgentGym/rollouts/webshop_b/*/shards/worker_*.log",
    "/data/AC2/AgentGym/rollouts/webshop_b/*/summary.json",
    "/data/AC2/AgentGym/runs/webshop_b/*/train_summary.json",
    "/data/AC2/AgentGym/runs/webshop_b/*/train_metrics.jsonl",
    "/data/AC2/AgentGym/runs/webshop_b/*/adapter/adapter_model.safetensors",
]
latest = 0.0
for pat in paths:
    for p in glob.glob(pat):
        try:
            mt = os.path.getmtime(p)
            if mt > latest:
                latest = mt
        except OSError:
            pass
print(int(latest))
PYEOF
}

count_completed_stages() {
    python3 - <<'PYEOF'
import glob
c = len(glob.glob("/data/AC2/AgentGym/eval/webshop_b/*/summary.json"))
c += len(glob.glob("/data/AC2/AgentGym/rollouts/webshop_b/*/summary.json"))
c += len(glob.glob("/data/AC2/AgentGym/runs/webshop_b/*/train_summary.json"))
print(c)
PYEOF
}

get_heartbeat_line() {
    python3 - <<'PYEOF'
import glob, json, os

def count_unique_shards(d):
    ids = set()
    for p in glob.glob(os.path.join(d, "shards", "shard_*.jsonl")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ids.add(json.loads(line)["item_id"])
                    except Exception:
                        pass
        except OSError:
            pass
    return len(ids)

stages = []
for name in ["e0", "bc", "iter_1", "iter_2", "iter_3", "iter_4"]:
    sfile = f"/data/AC2/AgentGym/eval/webshop_b/{name}/summary.json"
    if os.path.exists(sfile):
        d = json.load(open(sfile))
        stages.append(f"eval_{name}=DONE({d.get('success_rate_pct')}%/{d.get('avg_reward_pct')}%)")
    elif os.path.isdir(f"/data/AC2/AgentGym/eval/webshop_b/{name}/shards"):
        n = count_unique_shards(f"/data/AC2/AgentGym/eval/webshop_b/{name}")
        stages.append(f"eval_{name}={n}/200")
for it in [1, 2, 3, 4]:
    rdir = f"/data/AC2/AgentGym/rollouts/webshop_b/iter_{it}"
    sfile = f"{rdir}/summary.json"
    if os.path.exists(sfile):
        d = json.load(open(sfile))
        stages.append(f"exp_{it}=DONE({d.get('success_count')}/1000)")
    elif os.path.isdir(f"{rdir}/shards"):
        n = count_unique_shards(rdir)
        stages.append(f"exp_{it}={n}/1000")
print(" | ".join(stages) if stages else "initializing")
PYEOF
}

cleanup_stray_workers() {
    log "Cleaning up stray pipeline/rollout/train processes..."
    pkill -TERM -f "/data/AC2/AgentGym/scripts/run_webshop_b_pipeline\.py" 2>/dev/null || true
    pkill -TERM -f "/data/AC2/AgentGym/scripts/rollout_8xpu\.py" 2>/dev/null || true
    pkill -TERM -f "/data/AC2/AgentGym/scripts/rollout_worker\.py" 2>/dev/null || true
    pkill -TERM -f "/data/AC2/AgentGym/scripts/train_lora_ddp\.py" 2>/dev/null || true
    sleep 5
    pkill -KILL -f "/data/AC2/AgentGym/scripts/rollout_worker\.py" 2>/dev/null || true
    pkill -KILL -f "/data/AC2/AgentGym/scripts/train_lora_ddp\.py" 2>/dev/null || true
    pkill -KILL -f "/data/AC2/AgentGym/scripts/rollout_8xpu\.py" 2>/dev/null || true
    pkill -KILL -f "/data/AC2/AgentGym/scripts/run_webshop_b_pipeline\.py" 2>/dev/null || true
    sleep 5
}

launch_pipeline() {
    local procs="$1"
    echo "$procs" > "$PROCS_FILE"
    log "Launching run_webshop_b_pipeline.py with procs_per_gpu=${procs} (${NUM_GPUS} XPUs x ${procs} = $((NUM_GPUS * procs)) workers)..."
    (
        source "$BASE_DIR/env_xpu.sh"
        nohup python -u "$SCRIPTS_DIR/run_webshop_b_pipeline.py" \
            --num_iters "$NUM_ITERS" \
            --num_gpus "$NUM_GPUS" \
            --procs_per_gpu "$procs" \
            --num_servers "$NUM_SERVERS" \
            --base_port "$BASE_PORT" \
            >> "$RUN_DIR/pipeline.log" 2>&1 </dev/null &
        echo $! > "$PID_FILE"
    )
    sleep 3
    local new_pid
    new_pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
    log "Pipeline launched with PID=${new_pid}, procs_per_gpu=${procs}."
}

classify_failure() {
    python3 - <<'PYEOF'
import glob, os, re, time
now = time.time()

# Determine whether last active stage in pipeline.log was rollout or train
last_stage = "rollout"
plog = "/data/AC2/AgentGym/runs/webshop_b/pipeline.log"
try:
    with open(plog, "rb") as f:
        f.seek(0, os.SEEK_END)
        sz = f.tell()
        f.seek(max(0, sz - 32768))
        ptail = f.read().decode("utf-8", errors="ignore")
    last_rollout = max(ptail.rfind("rollout_8xpu.py"), ptail.rfind("Official 200-task Eval"), ptail.rfind("Exploration"))
    last_train = max(ptail.rfind("train_lora_ddp.py"), ptail.rfind("8-Card DDP LoRA SFT"))
    if last_train > last_rollout:
        last_stage = "train"
except OSError:
    ptail = ""

patterns = re.compile(
    r"(out of memory|oom|kl3|xpu.*error|cuda.*error|status\s*=\s*7\d\d|sigkill|killed|returncode=-9|exit code 137|core dumped|bus error|segmentation fault)",
    re.IGNORECASE,
)

candidates = [plog]
for pat in [
    "/data/AC2/AgentGym/eval/webshop_b/*/shards/worker_*.log",
    "/data/AC2/AgentGym/rollouts/webshop_b/*/shards/worker_*.log",
]:
    for p in glob.glob(pat):
        try:
            if now - os.path.getmtime(p) < 1200:
                candidates.append(p)
        except OSError:
            pass

sig = "NONE"
for path in candidates:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - 16384))
            tail = f.read().decode("utf-8", errors="ignore")
        m = patterns.search(tail)
        if m:
            sig = f"{os.path.basename(path)}:{m.group(0)}"
            break
    except OSError:
        pass

print(f"{last_stage}|{sig}")
PYEOF
}

if [[ ! -f "$PROCS_FILE" ]]; then
    echo "4" > "$PROCS_FILE"
fi

RESTARTS=0
CONSECUTIVE_FAILS=0
CYCLE=0
LAST_STAGE_COUNT=$(count_completed_stages)

log "Watchdog started (PID=$$, check=${CHECK_INTERVAL}s, stall=${STALL_THRESHOLD}s, max_restarts=${MAX_RESTARTS}, initial_procs=$(cat "$PROCS_FILE"), completed_stages=${LAST_STAGE_COUNT})."

while true; do
    CYCLE=$((CYCLE + 1))

    # 1. Check full completion first
    if is_pipeline_complete; then
        cur_pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
        if [[ -n "$cur_pid" ]] && kill -0 "$cur_pid" 2>/dev/null; then
            log "iter_${NUM_ITERS}/summary.json present; waiting for pipeline PID ${cur_pid} to wrap up final artifacts..."
            sleep 15
            continue
        fi
        log "Ensuring final Poster artifacts are up to date..."
        (source "$BASE_DIR/env_xpu.sh" && python -u "$SCRIPTS_DIR/make_poster_artifacts.py" >> "$LOG_FILE" 2>&1) || true
        log "SUCCESS: All ${NUM_ITERS} iterations complete (iter_${NUM_ITERS}/summary.json present). Watchdog exiting cleanly."
        rm -f "$WD_PID_FILE"
        exit 0
    fi

    # 2. Check WebShop servers health (all 16 ports)
    check_and_heal_servers

    # 3. Reset consecutive failure counter whenever a new stage completes
    cur_stage_count=$(count_completed_stages)
    if [[ "$cur_stage_count" -gt "$LAST_STAGE_COUNT" ]]; then
        log "MILESTONE: completed stages ${LAST_STAGE_COUNT} -> ${cur_stage_count} | $(get_heartbeat_line)"
        LAST_STAGE_COUNT="$cur_stage_count"
        CONSECUTIVE_FAILS=0
    fi

    # 4. Check pipeline PID liveness & progress heartbeat
    cur_pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
    need_restart=0
    reason=""
    idle_sec=0

    if [[ -z "$cur_pid" ]] || ! kill -0 "$cur_pid" 2>/dev/null; then
        need_restart=1
        reason="pipeline process exited prematurely (PID=${cur_pid:-none})"
    else
        latest_epoch=$(get_latest_activity_epoch)
        now_epoch=$(date +%s)
        idle_sec=$((now_epoch - latest_epoch))
        if [[ "$latest_epoch" -gt 0 && "$idle_sec" -gt "$STALL_THRESHOLD" ]]; then
            need_restart=1
            reason="pipeline hung (${idle_sec}s > ${STALL_THRESHOLD}s with no log/shard activity)"
        fi
    fi

    # Periodic heartbeat log
    if [[ "$need_restart" -eq 0 && $((CYCLE % HEARTBEAT_EVERY)) -eq 0 ]]; then
        w_cnt=$(pgrep -fc "/data/AC2/AgentGym/scripts/rollout_worker\.py" 2>/dev/null || echo 0)
        t_cnt=$(pgrep -fc "/data/AC2/AgentGym/scripts/train_lora_ddp\.py" 2>/dev/null || echo 0)
        log "HEARTBEAT: pid=${cur_pid} procs_per_gpu=$(cat "$PROCS_FILE") rollout_workers=${w_cnt} train_procs=${t_cnt} idle=${idle_sec}s | $(get_heartbeat_line)"
    fi

    # 5. Automatic crash/hang recovery
    if [[ "$need_restart" -eq 1 ]]; then
        if is_pipeline_complete; then
            continue
        fi
        RESTARTS=$((RESTARTS + 1))
        CONSECUTIVE_FAILS=$((CONSECUTIVE_FAILS + 1))
        cur_procs=$(cat "$PROCS_FILE" 2>/dev/null || echo "4")
        finfo=$(classify_failure)
        fstage="${finfo%%|*}"
        fsig="${finfo#*|}"
        log "ALERT: ${reason} | stage=${fstage} | sig=${fsig} | restarts=${RESTARTS}/${MAX_RESTARTS} | consecutive_fails=${CONSECUTIVE_FAILS} | cur_procs=${cur_procs}"

        if [[ "$RESTARTS" -gt "$MAX_RESTARTS" ]]; then
            log "FATAL: Exceeded MAX_RESTARTS=${MAX_RESTARTS}. Stopping watchdog to prevent infinite loop."
            rm -f "$WD_PID_FILE"
            exit 1
        fi

        cleanup_stray_workers
        check_and_heal_servers

        next_procs="$cur_procs"
        if [[ "$fstage" == "rollout" && "$cur_procs" -gt 1 ]]; then
            if [[ "$fsig" != "NONE" ]] || [[ "$reason" == *"hung"* ]] || [[ "$CONSECUTIVE_FAILS" -ge 2 ]]; then
                next_procs=$((cur_procs - 1))
                log "DEGRADE: Stepping down rollout concurrency ${cur_procs} -> ${next_procs} procs/XPU (cross-shard resume preserves 100% finished tasks)."
            fi
        fi

        launch_pipeline "$next_procs"
    fi

    sleep "$CHECK_INTERVAL"
done
