#!/usr/bin/env bash
set -u

BASE_DIR="/data/AC2/AgentGym"
RUN_DIR="${BASE_DIR}/runs/phase0"
mkdir -p "${RUN_DIR}"
WD_LOG="${RUN_DIR}/watchdog.log"
PIPE_LOG="${RUN_DIR}/pipeline.log"
DONE_FILE="${BASE_DIR}/eval/phase0/ours_iter1/summary.json"
PROCS_PER_GPU=3
MAX_RESTARTS=6
RESTARTS=0

log() {
  echo "[$(date "+%Y-%m-%d %H:%M:%S")] [P0-WD] $*" | tee -a "${WD_LOG}"
}

check_webshop_servers() {
  local down=0
  for p in $(seq 36001 36016); do
    if ! curl -sf --max-time 2 "http://127.0.0.1:${p}/" >/dev/null 2>&1; then
      down=$((down+1))
      log "WebShop port ${p} down; healing..."
      bash "${BASE_DIR}/scripts/manage_all_env_servers.sh" heal_port webshop "${p}" >>"${WD_LOG}" 2>&1 || true
    fi
  done
  return 0
}

launch_pipeline() {
  source "${BASE_DIR}/env_xpu.sh"
  log "Launching Phase 0 Fast Validation (procs_per_gpu=${PROCS_PER_GPU}, restart=${RESTARTS})..."
  nohup /data/AC2/miniconda3/envs/agentgym-xpu/bin/python -u "${BASE_DIR}/scripts/run_phase0_fast_val.py" \
    --num_gpus 8 --procs_per_gpu "${PROCS_PER_GPU}" \
    --dpo_beta 2.0 --dpo_lambda 0.5 --easy_cap 300 \
    >> "${PIPE_LOG}" 2>&1 &
  PIPE_PID=$!
  log "Pipeline started: PID=${PIPE_PID}"
}

cleanup_stray() {
  pkill -f "run_phase0_fast_val.py" 2>/dev/null || true
  pkill -f "rollout_env_8xpu.py.*phase0" 2>/dev/null || true
  pkill -f "rollout_env_worker.py.*phase0" 2>/dev/null || true
  pkill -f "train_lora_sft_dpo_ddp.py" 2>/dev/null || true
  pkill -f "train_lora_ddp.py.*phase0" 2>/dev/null || true
  sleep 3
}

check_webshop_servers
launch_pipeline

BEAT=0
while true; do
  sleep 20
  BEAT=$((BEAT+1))

  if [ -f "${DONE_FILE}" ]; then
    log "SUCCESS: PHASE 0 FAST VALIDATION COMPLETE! (${DONE_FILE})"
    exit 0
  fi

  check_webshop_servers

  if ! kill -0 "${PIPE_PID}" 2>/dev/null; then
    if [ -f "${DONE_FILE}" ]; then
      log "SUCCESS: PHASE 0 FAST VALIDATION COMPLETE!"
      exit 0
    fi
    RESTARTS=$((RESTARTS+1))
    log "WARNING: Pipeline PID ${PIPE_PID} exited before completion (restart ${RESTARTS}/${MAX_RESTARTS})"
    if grep -qiE "OutOfMemoryError|out of memory|CUDNN_STATUS_ALLOC_FAILED|XPU.*OOM" "${PIPE_LOG}" "${BASE_DIR}/eval/phase0/"*/shards/*.log "${BASE_DIR}/rollouts/phase0/"*/shards/*.log 2>/dev/null; then
      if [ "${PROCS_PER_GPU}" -gt 1 ]; then
        PROCS_PER_GPU=$((PROCS_PER_GPU-1))
        log "Detected OOM -> degrading procs_per_gpu to ${PROCS_PER_GPU}"
      fi
    fi
    if [ "${RESTARTS}" -gt "${MAX_RESTARTS}" ]; then
      log "FATAL: Max restarts reached; exiting."
      exit 1
    fi
    cleanup_stray
    launch_pipeline
    continue
  fi

  if [ $((BEAT % 9)) -eq 0 ]; then
    WCNT=$(pgrep -fc "rollout_env_worker.py" 2>/dev/null || echo 0)
    TCNT=$(pgrep -fc "train_lora" 2>/dev/null || echo 0)
    A1=$( [ -f "${BASE_DIR}/eval/phase0/a1_bc/summary.json" ] && echo "done" || echo "run" )
    P4=$( [ -f "${BASE_DIR}/rollouts/phase0/pass4_iter1/summary.json" ] && echo "done" || echo "wait" )
    A2=$( [ -f "${BASE_DIR}/eval/phase0/a2_iter1/summary.json" ] && echo "done" || echo "wait" )
    log "HEARTBEAT: pid=${PIPE_PID} procs=${PROCS_PER_GPU} workers=${WCNT} train=${TCNT} | A1=${A1} Pass4=${P4} A2=${A2}"
  fi
done
