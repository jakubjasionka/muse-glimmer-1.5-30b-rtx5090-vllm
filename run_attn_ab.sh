#!/usr/bin/env bash
# End-to-end A/B benchmark of SM120 Attention modes (fp16 vs fp8) on live Muse-Glimmer-1.5-30B-NVFP4
set -euo pipefail

PY="/home/jakub/muse_glimmer_studio/.venv/bin/python"
BENCH="/home/jakub/muse_glimmer_studio/bench_suite_muse.py"
RES="/home/jakub/muse_glimmer_studio/results"
mkdir -p "$RES"

run_one_attn_mode() {
  local ATTN_MODE="$1"
  local LABEL="attn_${ATTN_MODE}"
  local LOG="${RES}/${LABEL}_server.log"

  pkill -f "vllm.entrypoints.openai.api_server.*8005" 2>/dev/null || true
  sleep 3

  echo "================================================================"
  echo "  LIVE A/B RUN: ${LABEL} (MUSE_NVFP4_MODE=hybrid, MUSE_SM120_ATTN_MODE=${ATTN_MODE})"
  echo "================================================================"

  MUSE_NVFP4_MODE=hybrid MUSE_SM120_ATTN_MODE="$ATTN_MODE" LONG_PREFILL_THRESHOLD=256 \
    LOG_FILE="$LOG" FOREGROUND=1 \
    bash /home/jakub/muse_glimmer_studio/start_muse_glimmer.sh > "$LOG" 2>&1 &
  local SRV_PID=$!

  local ok=0
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8005/health >/dev/null 2>&1; then
      echo "Server healthy after $((i*2))s"
      ok=1
      break
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "ERROR: Server died early!"
      tail -n 60 "$LOG"
      exit 1
    fi
    sleep 2
  done
  if [ "$ok" -ne 1 ]; then
    echo "ERROR: Server timed out!"
    tail -n 60 "$LOG"
    kill -TERM "$SRV_PID" 2>/dev/null || true
    exit 1
  fi

  nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,power.draw --format=csv

  echo "--- VERIFY (${LABEL}: Text + Vision + Abliteration + DFlash-2) ---"
  "$PY" "$BENCH" --mode verify

  echo "--- PPL (${LABEL}, 8,188 tokens) ---"
  "$PY" "$BENCH" --mode ppl --out "${RES}/${LABEL}_ppl.json"
  echo "--- COMPARE PPL vs W4A16 ---"
  "$PY" "$BENCH" --mode compare_ppl --ref "${RES}/w4a16_ppl.json" --cand "${RES}/${LABEL}_ppl.json"
  echo "--- COMPARE PPL vs HYBRID-FI ---"
  "$PY" "$BENCH" --mode compare_ppl --ref "${RES}/hybrid_cal_ppl.json" --cand "${RES}/${LABEL}_ppl.json"

  echo "--- SPEED + LONG CONTEXT 10K..512K (${LABEL}) ---"
  "$PY" "$BENCH" --mode speed --prefill-lens 8192,32768,131072,262144,410000 --out "${RES}/${LABEL}_speed.json"

  echo "--- CONCURRENCY (${LABEL}) ---"
  "$PY" "$BENCH" --mode concurrency --out "${RES}/${LABEL}_conc.json"

  echo "--- VERIFY KERNEL ACTIVATION IN LOG ---"
  grep -E "Muse SM120 Paged Prefill Attention|Available KV|GPU KV cache" "$LOG" | tail -n 10 || true

  kill -TERM "$SRV_PID" 2>/dev/null || true
  sleep 3
  pkill -f "vllm.entrypoints.openai.api_server.*8005" 2>/dev/null || true
  sleep 2
  echo "=== FINISHED ${LABEL} ==="
}

for m in "$@"; do
  run_one_attn_mode "$m"
done
