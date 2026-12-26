#!/usr/bin/env bash
# Dedicated 24/7 Watchdog / Supervisor for Plan B Overnight Multi-Task Queue
# (BabyAI + TextCraft + 3-Env Unified Multi-Task AgentSTaR on 8x Kunlunxin P800)
# - Waits cleanly until WebShop B-Tier finishes before launching Plan B
# - Monitors ALL 48 env server ports (WebShop 36001..36016, BabyAI 36101..36116, TextCraft 36201..36216)
# - Monitors pipeline PID + 15-minute progress heartbeat across all shard/log/checkpoint dirs
# - Auto-recovers from crashes, OOMs, or hangs with cross-shard zero-loss resume and step-down (3 -> 2 -> 1 procs/XPU)
set -u

BASE_DIR="/data/AC2/AgentGym"
SCRIPTS_DIR="$BASE_DIR/scripts"
RUN_DIR="$BASE_DIR/runs/plan_b"
EVAL_DIR="$BASE_DIR/eval/plan_b"
ROLL_DIR="$BASE_DIR/rollouts/plan_b"
LOG_FILE="$RUN_DIR/watchdog.log"
PID_FILE="$RUN_DIR/pipeline.pid"
WD_PID_FILE="$RUN_DIR/watchdog.pid"
PROCS_FILE="$RUN_DIR/current_procs_per_gpu"

CHECK_INTERVAL=60
STALL_THRESHOLD=900      # 15 min without any file/shard/log update => hang
HEARTBEAT_EVERY=5
MAX_RESTARTS=20
NUM_GPUS=8
NUM_SERVERS=16
SINGLE_ITERS=4
MT_ITERS=4

mkdir -p "$RUN_DIR" "$EVAL_DIR" "$ROLL_DIR"

# Prevent duplicate watchdogs
if [[ -f "$WD_PID_FILE" ]]; then
    old_wd=$(cat "$WD_PID_FILE" 2>/dev/null || echo "")
    if [[ -n "$old_wd" && "$old_wd" != "$$" ]] && kill -0 "$old_wd" 2>/dev/null; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] [PLANB-WD] Already running (PID ${old_wd}); exiting." >> "$LOG_FILE"
        exit 0
    fi
fi
echo "$$" > "$WD_PID_FILE"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [PLANB-WD] $*" >> "$LOG_FILE"
}

is_webshop_b_done() {
    [[ -f "$BASE_DIR/eval/webshop_b/iter_4/summary.json" ]] || grep -q "=== ALL B-TIER STAGES COMPLETE" "$BASE_DIR/runs/webshop_b/pipeline.log" 2>/dev/null
}

is_plan_b_complete() {
    [[ -f "$EVAL_DIR/multitask/iter_${MT_ITERS}/textcraft/summary.json" ]] || grep -q "=== ALL PLAN B MULTI-TASK STAGES COMPLETE" "$RUN_DIR/pipeline.log" 2>/dev/null
}

check_and_heal_all_servers() {
    local specs=("webshop:36001" "babyai:36101" "textcraft:36201")
    for spec in "${specs[@]}"; do
        local env_t="${spec%%:*}"
        local base_p="${spec#*:}"
        for ((i=0; i<NUM_SERVERS; i++)); do
            local port=$((base_p + i))
            if ! curl -sf --max-time 3 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
                sleep 2
                if ! curl -sf --max-time 3 "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
                    log "WARN: ${env_t} server port ${port} unresponsive; healing single port..."
                    "$SCRIPTS_DIR/manage_all_env_servers.sh" heal_port "$env_t" "$port" 1 >> "$LOG_FILE" 2>&1 || true
                fi
            fi
        done
    done
}

get_latest_activity_epoch() {
    python3 - <<'PYEOF'
import glob, os
pats = [
    "/data/AC2/AgentGym/runs/plan_b/pipeline.log",
    "/data/AC2/AgentGym/eval/plan_b/*/*/shards/shard_*.jsonl",
    "/data/AC2/AgentGym/eval/plan_b/*/*/shards/worker_*.log",
    "/data/AC2/AgentGym/eval/plan_b/*/*/summary.json",
    "/data/AC2/AgentGym/eval/plan_b/*/*/*/shards/shard_*.jsonl",
    "/data/AC2/AgentGym/eval/plan_b/*/*/*/shards/worker_*.log",
    "/data/AC2/AgentGym/eval/plan_b/*/*/*/summary.json",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/shards/shard_*.jsonl",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/shards/worker_*.log",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/summary.json",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/*/shards/shard_*.jsonl",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/*/shards/worker_*.log",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/*/summary.json",
    "/data/AC2/AgentGym/runs/plan_b/*/*/train_summary.json",
    "/data/AC2/AgentGym/runs/plan_b/*/*/train_metrics.jsonl",
]
latest = 0.0
for pat in pats:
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
pats = [
    "/data/AC2/AgentGym/eval/plan_b/*/*/summary.json",
    "/data/AC2/AgentGym/eval/plan_b/*/*/*/summary.json",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/summary.json",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/*/summary.json",
    "/data/AC2/AgentGym/runs/plan_b/*/*/train_summary.json",
]
print(sum(len(glob.glob(p)) for p in pats))
PYEOF
}

get_progress_brief() {
    python3 - <<'PYEOF'
import glob, json, os
def fmt_track(name, base_d):
    done = []
    for st in ["e0", "bc", "iter_1", "iter_2", "iter_3", "iter_4"]:
        p = os.path.join(base_d, st, "summary.json")
        if os.path.exists(p):
            d = json.load(open(p))
            done.append(f"{st}:{d['success_rate_pct']:.0f}%")
    return f"{name}[{','.join(done)}]" if done else ""

parts = [
    fmt_track("BA", "/data/AC2/AgentGym/eval/plan_b/babyai"),
    fmt_track("TC", "/data/AC2/AgentGym/eval/plan_b/textcraft"),
]
mt_done = []
for st in ["bc", "iter_1", "iter_2", "iter_3", "iter_4"]:
    vals = []
    for e, k in [("webshop","W"),("babyai","B"),("textcraft","T")]:
        p = f"/data/AC2/AgentGym/eval/plan_b/multitask/{st}/{e}/summary.json"
        if os.path.exists(p):
            vals.append(f"{k}{json.load(open(p))['success_rate_pct']:.0f}")
    if vals:
        mt_done.append(f"{st}({'/'.join(vals)})")
if mt_done:
    parts.append("MT[" + ",".join(mt_done) + "]")
parts = [p for p in parts if p]
print(" | ".join(parts) if parts else "starting")
PYEOF
}

cleanup_stray_plan_b_workers() {
    log "Cleaning up stray Plan B pipeline/rollout/train processes..."
    pkill -TERM -f "/data/AC2/AgentGym/scripts/run_plan_b_multitask\.py" 2>/dev/null || true
    pkill -TERM -f "/data/AC2/AgentGym/scripts/rollout_env_8xpu\.py" 2>/dev/null || true
    pkill -TERM -f "/data/AC2/AgentGym/scripts/rollout_env_worker\.py" 2>/dev/null || true
    pkill -TERM -f "/data/AC2/AgentGym/scripts/train_lora_ddp\.py" 2>/dev/null || true
    sleep 5
    pkill -KILL -f "/data/AC2/AgentGym/scripts/rollout_env_worker\.py" 2>/dev/null || true
    pkill -KILL -f "/data/AC2/AgentGym/scripts/train_lora_ddp\.py" 2>/dev/null || true
    pkill -KILL -f "/data/AC2/AgentGym/scripts/rollout_env_8xpu\.py" 2>/dev/null || true
    pkill -KILL -f "/data/AC2/AgentGym/scripts/run_plan_b_multitask\.py" 2>/dev/null || true
    sleep 5
}

launch_plan_b() {
    local procs="$1"
    echo "$procs" > "$PROCS_FILE"
    log "Launching run_plan_b_multitask.py with procs_per_gpu=${procs} (8 XPUs x ${procs} = $((NUM_GPUS * procs)) workers)..."
    (
        source "$BASE_DIR/env_xpu.sh"
        nohup python -u "$SCRIPTS_DIR/run_plan_b_multitask.py" \
            --num_iters "$SINGLE_ITERS" \
            --mt_iters "$MT_ITERS" \
            --num_gpus "$NUM_GPUS" \
            --procs_per_gpu "$procs" \
            --num_servers "$NUM_SERVERS" \
            --no_wait_webshop \
            >> "$RUN_DIR/pipeline.log" 2>&1 </dev/null &
        echo $! > "$PID_FILE"
    )
    sleep 3
    log "Plan B pipeline launched with PID=$(cat "$PID_FILE" 2>/dev/null || echo none), procs_per_gpu=${procs}."
}

classify_failure() {
    python3 - <<'PYEOF'
import glob, os, re, time
now = time.time()
last_stage = "rollout"
plog = "/data/AC2/AgentGym/runs/plan_b/pipeline.log"
try:
    with open(plog, "rb") as f:
        f.seek(0, os.SEEK_END)
        sz = f.tell()
        f.seek(max(0, sz - 32768))
        ptail = f.read().decode("utf-8", errors="ignore")
    last_r = max(ptail.rfind("rollout_env_8xpu.py"), ptail.rfind("Rollout "))
    last_t = max(ptail.rfind("train_lora_ddp.py"), ptail.rfind("8-Card DDP LoRA SFT"))
    if last_t > last_r:
        last_stage = "train"
except OSError:
    pass

pat = re.compile(
    r"(out of memory|oom|kl3|xpu.*error|cuda.*error|status\s*=\s*7\d\d|sigkill|killed|returncode=-9|exit code 137|core dumped|bus error|segmentation fault)",
    re.IGNORECASE,
)
cands = [plog]
for gp in [
    "/data/AC2/AgentGym/eval/plan_b/*/*/shards/worker_*.log",
    "/data/AC2/AgentGym/eval/plan_b/*/*/*/shards/worker_*.log",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/shards/worker_*.log",
    "/data/AC2/AgentGym/rollouts/plan_b/*/*/*/shards/worker_*.log",
]:
    for p in glob.glob(gp):
        try:
            if now - os.path.getmtime(p) < 1200:
                cands.append(p)
        except OSError:
            pass

sig = "NONE"
for path in cands:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - 16384))
            tail = f.read().decode("utf-8", errors="ignore")
        m = pat.search(tail)
        if m:
            sig = f"{os.path.basename(path)}:{m.group(0)}"
            break
    except OSError:
        pass
print(f"{last_stage}|{sig}")
PYEOF
}

if [[ ! -f "$PROCS_FILE" ]]; then
    echo "3" > "$PROCS_FILE"
fi

log "Plan B Watchdog started (PID=$$, initial_procs=$(cat "$PROCS_FILE"), waiting for WebShop B-tier completion...)."

# Phase 0: Wait cleanly for WebShop B-tier to finish before touching XPUs
while ! is_webshop_b_done; do
    ws_pid=$(cat "$BASE_DIR/runs/webshop_b/pipeline.pid" 2>/dev/null || echo "")
    ws_wd=$(cat "$BASE_DIR/runs/webshop_b/watchdog.pid" 2>/dev/null || echo "")
    if [[ -z "$ws_pid" || ! $(kill -0 "$ws_pid" 2>/dev/null && echo 1) ]] && [[ -z "$ws_wd" || ! $(kill -0 "$ws_wd" 2>/dev/null && echo 1) ]]; then
        log "WebShop B-tier pipeline and watchdog both inactive; proceeding to Plan B."
        break
    fi
    sleep 30
done

# Give WebShop B-tier 10s to finish final artifact writes & release XPU memory cleanly
sleep 10
log "WebShop B-tier finished! Activating Plan B Multi-Task supervision."
check_and_heal_all_servers

# Launch Plan B initially if not already running
cur_pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
if [[ -z "$cur_pid" ]] || ! kill -0 "$cur_pid" 2>/dev/null; then
    launch_plan_b "$(cat "$PROCS_FILE")"
fi

RESTARTS=0
CONSECUTIVE_FAILS=0
CYCLE=0
LAST_STAGE_COUNT=$(count_completed_stages)

while true; do
    CYCLE=$((CYCLE + 1))

    if is_plan_b_complete; then
        cur_pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
        if [[ -n "$cur_pid" ]] && kill -0 "$cur_pid" 2>/dev/null; then
            log "Final stage summary present; waiting for PID ${cur_pid} to finish writing final report..."
            sleep 15
            continue
        fi
        log "SUCCESS: ALL PLAN B MULTI-TASK STAGES COMPLETE! | $(get_progress_brief)"
        rm -f "$WD_PID_FILE"
        exit 0
    fi

    check_and_heal_all_servers

    cur_stage_count=$(count_completed_stages)
    if [[ "$cur_stage_count" -gt "$LAST_STAGE_COUNT" ]]; then
        log "MILESTONE: completed Plan B stages ${LAST_STAGE_COUNT} -> ${cur_stage_count} | $(get_progress_brief)"
        LAST_STAGE_COUNT="$cur_stage_count"
        CONSECUTIVE_FAILS=0
    fi

    cur_pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
    need_restart=0
    reason=""
    idle_sec=0

    if [[ -z "$cur_pid" ]] || ! kill -0 "$cur_pid" 2>/dev/null; then
        need_restart=1
        reason="Plan B pipeline exited prematurely (PID=${cur_pid:-none})"
    else
        latest_epoch=$(get_latest_activity_epoch)
        now_epoch=$(date +%s)
        idle_sec=$((now_epoch - latest_epoch))
        if [[ "$latest_epoch" -gt 0 && "$idle_sec" -gt "$STALL_THRESHOLD" ]]; then
            need_restart=1
            reason="Plan B pipeline hung (${idle_sec}s > ${STALL_THRESHOLD}s idle)"
        fi
    fi

    if [[ "$need_restart" -eq 0 && $((CYCLE % HEARTBEAT_EVERY)) -eq 0 ]]; then
        w_cnt=$(pgrep -fc "/data/AC2/AgentGym/scripts/rollout_env_worker\.py" 2>/dev/null || true)
        t_cnt=$(pgrep -fc "/data/AC2/AgentGym/scripts/train_lora_ddp\.py" 2>/dev/null || true)
        log "HEARTBEAT: pid=${cur_pid} procs=$(cat "$PROCS_FILE") workers=${w_cnt} train=${t_cnt} idle=${idle_sec}s | $(get_progress_brief)"
    fi

    if [[ "$need_restart" -eq 1 ]]; then
        if is_plan_b_complete; then
            continue
        fi
        RESTARTS=$((RESTARTS + 1))
        CONSECUTIVE_FAILS=$((CONSECUTIVE_FAILS + 1))
        cur_procs=$(cat "$PROCS_FILE" 2>/dev/null || echo "3")
        finfo=$(classify_failure)
        fstage="${finfo%%|*}"
        fsig="${finfo#*|}"
        log "ALERT: ${reason} | stage=${fstage} | sig=${fsig} | restarts=${RESTARTS}/${MAX_RESTARTS} | consecutive=${CONSECUTIVE_FAILS} | procs=${cur_procs}"

        if [[ "$RESTARTS" -gt "$MAX_RESTARTS" ]]; then
            log "FATAL: Exceeded MAX_RESTARTS=${MAX_RESTARTS}. Stopping Plan B watchdog."
            rm -f "$WD_PID_FILE"
            exit 1
        fi

        cleanup_stray_plan_b_workers
        check_and_heal_all_servers

        next_procs="$cur_procs"
        if [[ "$fstage" == "rollout" && "$cur_procs" -gt 1 ]]; then
            if [[ "$fsig" != "NONE" ]] || [[ "$reason" == *"hung"* ]] || [[ "$CONSECUTIVE_FAILS" -ge 2 ]]; then
                next_procs=$((cur_procs - 1))
                log "DEGRADE: Stepping down rollout concurrency ${cur_procs} -> ${next_procs} procs/XPU (0 lost tasks)."
            fi
        fi

        launch_plan_b "$next_procs"
    fi

    sleep "$CHECK_INTERVAL"
done
