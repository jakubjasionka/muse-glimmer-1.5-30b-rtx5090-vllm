#!/usr/bin/env bash
# SeedInfer-style Latency / TTFT P50 & P99 / Continuous Streaming scheduler sweep
# on Muse-Glimmer 1.5 30B NVFP4 Hybrid (Zero-Repack W4A16 decode + Static-Calibrated SM120 Cutlass W4A4 prefill).
set -euo pipefail

PY="/home/jakub/muse_glimmer_studio/.venv/bin/python"
BENCH="/home/jakub/muse_glimmer_studio/bench_suite_muse.py"
OUT_DIR="/home/jakub/muse_glimmer_studio/results/sched_sweep"
mkdir -p "$OUT_DIR"

run_cfg() {
  local LABEL="$1"
  local BATCHED="$2"
  local LPT="$3"
  local ADAPT="$4"
  local ATTN_BE="${5:-}"
  local LOG="${OUT_DIR}/${LABEL}_server.log"

  pkill -f "vllm.entrypoints.openai.api_server.*8005" 2>/dev/null || true
  sleep 2

  echo "================================================================"
  echo "  SCHED SWEEP: ${LABEL} (batched=${BATCHED}, long_prefill_thresh=${LPT}, adaptive=${ADAPT}, attn=${ATTN_BE:-auto})"
  echo "================================================================"

  MUSE_NVFP4_MODE=hybrid MAX_BATCHED_TOKENS="$BATCHED" LONG_PREFILL_THRESHOLD="$LPT" \
    LONG_PREFILL_ADAPTIVE="$ADAPT" ATTENTION_BACKEND="$ATTN_BE" LOG_FILE="$LOG" \
    FOREGROUND=1 bash /home/jakub/muse_glimmer_studio/start_muse_glimmer.sh > "$LOG" 2>&1 &
  local SRV_PID=$!

  local OK=0
  for i in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8005/health >/dev/null 2>&1; then
      echo "Server healthy after $((i*2))s"
      OK=1
      break
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "ERROR: Server died early for ${LABEL}!"
      tail -n 30 "$LOG"
      return 1
    fi
    sleep 2
  done
  if [ "$OK" = "0" ]; then
    echo "ERROR: Timeout waiting for ${LABEL}"
    kill -TERM "$SRV_PID" 2>/dev/null || true
    return 1
  fi

  # Measure single-stream prefill speed (10K, 41K, 163K) + decode c=1
  "$PY" "$BENCH" --mode speed --prefill-lens 8192,32768,131072 --out "${OUT_DIR}/${LABEL}_speed.json"
  # Measure concurrency c=1..8 + Mixed 2x24K bg P10 + 6xP0 interactive probes!
  "$PY" "$BENCH" --mode concurrency --out "${OUT_DIR}/${LABEL}_conc.json"

  kill -TERM "$SRV_PID" 2>/dev/null || true
  sleep 2
  pkill -f "vllm.entrypoints.openai.api_server.*8005" 2>/dev/null || true
  sleep 1
}

run_cfg "b4096_lpt1024" 4096 1024 0 ""
run_cfg "b4096_lpt512"  4096 512  0 ""
run_cfg "b4096_lpt256"  4096 256  0 ""
run_cfg "b2048_lpt512"  2048 512  0 ""
run_cfg "b1536_lpt384"  1536 384  0 ""
run_cfg "b4096_lpt512_fa" 4096 512 0 "FLASH_ATTN" || true

echo "=== SCHEDULER SWEEP COMPLETE ==="
