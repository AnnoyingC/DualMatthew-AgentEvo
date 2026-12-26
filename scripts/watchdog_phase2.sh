#!/usr/bin/env bash
set -u

BASE_DIR="/data/AC2/AgentGym"
RUN_DIR="${BASE_DIR}/runs/phase2"
mkdir -p "${RUN_DIR}"
WD_LOG="${RUN_DIR}/watchdog.log"
PIPE_LOG="${RUN_DIR}/pipeline.log"
DONE_FILE="${BASE_DIR}/eval/phase2/textcraft_adaptive/iter_4/summary.json"
PROCS_PER_GPU=1
MAX_RESTARTS=12
RESTARTS=0

log() {
  echo "[$(date "+%Y-%m-%d %H:%M:%S")] [P2-WD] $*" | tee -a "${WD_LOG}"
}

heal_servers() {
  for env_port in "babyai:36101:36116" "textcraft:36201:36216"; do
    IFS=":" read -r env p1 p2 <<< "${env_port}"
    for p in $(seq "${p1}" "${p2}"); do
      if ! curl -sf --max-time 2 "http://127.0.0.1:${p}/" >/dev/null 2>&1; then
        log "${env} port ${p} down; healing..."
        bash "${BASE_DIR}/scripts/manage_all_env_servers.sh" heal_port "${env}" "${p}" >>"${WD_LOG}" 2>&1 || true
      fi
    done
  done
}

launch_pipeline() {
  source "${BASE_DIR}/env_xpu.sh"
  log "Launching Phase 2 Adaptive Grand Slam (procs_per_gpu=${PROCS_PER_GPU}, restart=${RESTARTS})..."
  nohup /data/AC2/miniconda3/envs/agentgym-xpu/bin/python -u "${BASE_DIR}/scripts/run_phase2_adaptive_grandslam.py" \
    --num_gpus 8 --procs_per_gpu "${PROCS_PER_GPU}" --only_textcraft \
    >> "${PIPE_LOG}" 2>&1 &
  PIPE_PID=$!
  log "Pipeline started: PID=${PIPE_PID}"
}

cleanup_stray() {
  pkill -f "[r]un_phase2_adaptive_grandslam.py" 2>/dev/null || true
  pkill -f "[r]ollout_env_8xpu.py.*phase2" 2>/dev/null || true
  pkill -f "[r]ollout_env_worker.py.*phase2" 2>/dev/null || true
  pkill -f "[t]rain_lora_sft_dpo_ddp.py.*phase2" 2>/dev/null || true
  pkill -f "[t]rain_lora_ddp.py.*phase2" 2>/dev/null || true
  sleep 3
}

heal_servers
launch_pipeline

BEAT=0
while true; do
  sleep 25
  BEAT=$((BEAT+1))

  if [ -f "${DONE_FILE}" ]; then
    log "SUCCESS: PHASE 2 GRAND SLAM (BabyAI Adaptive + TextCraft Adaptive) COMPLETE!"
    exit 0
  fi

  heal_servers

  if ! kill -0 "${PIPE_PID}" 2>/dev/null; then
    if [ -f "${DONE_FILE}" ]; then
      log "SUCCESS: PHASE 2 GRAND SLAM COMPLETE!"
      exit 0
    fi
    RESTARTS=$((RESTARTS+1))
    log "WARNING: Pipeline PID ${PIPE_PID} exited before completion (restart ${RESTARTS}/${MAX_RESTARTS})"
    if grep -qiE "OutOfMemoryError|out of memory|CUDNN_STATUS_ALLOC_FAILED|XPU.*OOM" "${PIPE_LOG}" "${BASE_DIR}/eval/phase2/"*/*/shards/*.log "${BASE_DIR}/eval/phase2/"*/shards/*.log "${BASE_DIR}/rollouts/phase2/"*/*/shards/*.log 2>/dev/null; then
      if [ "${PROCS_PER_GPU}" -gt 1 ]; then
        PROCS_PER_GPU=$((PROCS_PER_GPU-1))
        log "Detected OOM -> safely degrading procs_per_gpu to ${PROCS_PER_GPU} (8x1)"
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

  if [ $((BEAT % 12)) -eq 0 ]; then
    WCNT=$(pgrep -fc "rollout_env_worker.py" 2>/dev/null || true)
    TCNT=$(pgrep -fc "train_lora" 2>/dev/null || true)
    log "HEARTBEAT: pid=${PIPE_PID} procs=${PROCS_PER_GPU} workers=${WCNT:-0} train=${TCNT:-0}"
  fi
done
