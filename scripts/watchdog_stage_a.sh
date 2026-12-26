#!/usr/bin/env bash
set -u

BASE_DIR="/data/AC2/AgentGym"
RUN_DIR="${BASE_DIR}/runs/stage_a"
mkdir -p "${RUN_DIR}"
WD_LOG="${RUN_DIR}/watchdog.log"
PIPE_LOG="${RUN_DIR}/pipeline.log"
A1_DONE="${BASE_DIR}/eval/phase2/textcraft_adaptive/iter_4/summary.json"
DONE_FILE="${BASE_DIR}/eval/stage_a/mt_ours/iter_4/textcraft/summary.json"
PROCS_PER_GPU=1
MAX_RESTARTS=16
RESTARTS=0

log() {
  echo "[$(date "+%Y-%m-%d %H:%M:%S")] [STAGEA-WD] $*" | tee -a "${WD_LOG}"
}

# Wait cleanly for A-1 (watchdog_phase2.sh / TextCraft Iter 4) to finish so zero GPU collision!
log "Armed and waiting for A-1 (TextCraft Adaptive Iter 4) to finish..."
while [ ! -f "${A1_DONE}" ] || pgrep -f "[w]atchdog_phase2.sh" >/dev/null 2>&1; do
  sleep 30
done
log "A-1 COMPLETE! Taking over 8x P800 seamlessly for A-2 (Online BabyAI) -> A-3 (3-Env MT-Ours)..."
sleep 5

heal_servers() {
  for env_port in "webshop:36001:36016" "babyai:36101:36116" "textcraft:36201:36216"; do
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
  log "Launching Stage A Continuation (A-2 Online BabyAI -> A-3 3-Env MT-Ours, procs=${PROCS_PER_GPU}, restart=${RESTARTS})..."
  nohup /data/AC2/miniconda3/envs/agentgym-xpu/bin/python -u "${BASE_DIR}/scripts/run_stage_a_continuation.py" \
    --num_gpus 8 --procs_per_gpu "${PROCS_PER_GPU}" \
    >> "${PIPE_LOG}" 2>&1 &
  PIPE_PID=$!
  log "Pipeline started: PID=${PIPE_PID}"
}

cleanup_stray() {
  pkill -f "[r]un_stage_a_continuation.py" 2>/dev/null || true
  pkill -f "[r]ollout_env_8xpu.py.*stage_a" 2>/dev/null || true
  pkill -f "[r]ollout_env_worker.py.*stage_a" 2>/dev/null || true
  pkill -f "[t]rain_lora_sft_dpo_ddp.py.*stage_a" 2>/dev/null || true
  sleep 3
}

heal_servers
launch_pipeline

BEAT=0
while true; do
  sleep 25
  BEAT=$((BEAT+1))

  if [ -f "${DONE_FILE}" ]; then
    log "SUCCESS: ALL STAGE A TRACKS (A-1 TextCraft + A-2 Online BabyAI + A-3 3-Env MT-Ours) COMPLETE!"
    exit 0
  fi

  heal_servers

  if ! kill -0 "${PIPE_PID}" 2>/dev/null; then
    if [ -f "${DONE_FILE}" ]; then
      log "SUCCESS: ALL STAGE A TRACKS COMPLETE!"
      exit 0
    fi
    RESTARTS=$((RESTARTS+1))
    log "WARNING: Pipeline PID ${PIPE_PID} exited before completion (restart ${RESTARTS}/${MAX_RESTARTS})"
    if grep -qiE "OutOfMemoryError|out of memory|CUDNN_STATUS_ALLOC_FAILED|XPU.*OOM" "${PIPE_LOG}" "${BASE_DIR}/eval/stage_a/"*/*/shards/*.log "${BASE_DIR}/eval/stage_a/"*/*/*/shards/*.log "${BASE_DIR}/rollouts/stage_a/"*/*/shards/*.log "${BASE_DIR}/rollouts/stage_a/"*/*/*/shards/*.log 2>/dev/null; then
      if [ "${PROCS_PER_GPU}" -gt 1 ]; then
        PROCS_PER_GPU=$((PROCS_PER_GPU-1))
        log "Detected OOM -> safely degrading procs_per_gpu to ${PROCS_PER_GPU}"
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
