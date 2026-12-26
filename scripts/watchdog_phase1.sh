#!/usr/bin/env bash
set -u

BASE_DIR="/data/AC2/AgentGym"
RUN_DIR="${BASE_DIR}/runs/phase1"
mkdir -p "${RUN_DIR}"
WD_LOG="${RUN_DIR}/watchdog.log"
PIPE_LOG="${RUN_DIR}/pipeline.log"
TRACKS="${1:-webshop_a2,webshop_ours,babyai_ours}"
DPO_BETA="${2:-1.0}"
DPO_LAMBDA="${3:-0.25}"
PROCS_PER_GPU=3
MAX_RESTARTS=12
RESTARTS=0

log() {
  echo "[$(date "+%Y-%m-%d %H:%M:%S")] [P1-WD] $*" | tee -a "${WD_LOG}"
}

all_done() {
  for tr in $(echo "${TRACKS}" | tr "," " "); do
    if [ ! -f "${BASE_DIR}/eval/phase1/${tr}/iter_4/summary.json" ]; then
      return 1
    fi
  done
  return 0
}

heal_servers() {
  for env_port in "webshop:36001:36016" "babyai:36101:36116"; do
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
  log "Launching Phase 1 Iso-Budget Pipeline (tracks=${TRACKS}, beta=${DPO_BETA}, lam=${DPO_LAMBDA}, procs=${PROCS_PER_GPU}, restart=${RESTARTS})..."
  nohup /data/AC2/miniconda3/envs/agentgym-xpu/bin/python -u "${BASE_DIR}/scripts/run_phase1_iso_ablation.py" \
    --tracks "${TRACKS}" --num_gpus 8 --procs_per_gpu "${PROCS_PER_GPU}" \
    --dpo_beta "${DPO_BETA}" --dpo_lambda "${DPO_LAMBDA}" \
    >> "${PIPE_LOG}" 2>&1 &
  PIPE_PID=$!
  log "Pipeline started: PID=${PIPE_PID}"
}

cleanup_stray() {
  pkill -f "[r]un_phase1_iso_ablation.py" 2>/dev/null || true
  pkill -f "[r]ollout_env_8xpu.py.*phase1" 2>/dev/null || true
  pkill -f "[r]ollout_env_worker.py.*phase1" 2>/dev/null || true
  pkill -f "[t]rain_lora_sft_dpo_ddp.py.*phase1" 2>/dev/null || true
  pkill -f "[t]rain_lora_ddp.py.*phase1" 2>/dev/null || true
  sleep 3
}

heal_servers
launch_pipeline

BEAT=0
while true; do
  sleep 25
  BEAT=$((BEAT+1))

  if all_done; then
    log "SUCCESS: ALL PHASE 1 TRACKS (${TRACKS}) COMPLETE!"
    exit 0
  fi

  heal_servers

  if ! kill -0 "${PIPE_PID}" 2>/dev/null; then
    if all_done; then
      log "SUCCESS: ALL PHASE 1 TRACKS (${TRACKS}) COMPLETE!"
      exit 0
    fi
    RESTARTS=$((RESTARTS+1))
    log "WARNING: Pipeline PID ${PIPE_PID} exited before completion (restart ${RESTARTS}/${MAX_RESTARTS})"
    if grep -qiE "OutOfMemoryError|out of memory|CUDNN_STATUS_ALLOC_FAILED|XPU.*OOM" "${PIPE_LOG}" "${BASE_DIR}/eval/phase1/"*/*/shards/*.log "${BASE_DIR}/rollouts/phase1/"*/*/shards/*.log 2>/dev/null; then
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

  if [ $((BEAT % 12)) -eq 0 ]; then
    WCNT=$(pgrep -fc "rollout_env_worker.py" 2>/dev/null || true)
    TCNT=$(pgrep -fc "train_lora" 2>/dev/null || true)
    log "HEARTBEAT: pid=${PIPE_PID} procs=${PROCS_PER_GPU} workers=${WCNT:-0} train=${TCNT:-0}"
  fi
done
