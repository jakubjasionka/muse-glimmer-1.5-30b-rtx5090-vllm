#!/usr/bin/env bash
set -euo pipefail
LABEL="$1"
MODE="$2"
LIN_BE="${3:-}"
EXTRA="${4:-}"

LOG="/home/jakub/muse_glimmer_studio/results/${LABEL}_server.log"
mkdir -p /home/jakub/muse_glimmer_studio/results

pkill -f "vllm.entrypoints.openai.api_server.*8005" 2>/dev/null || true
sleep 2

echo "================================================================"
echo "  BENCHMARK RUN: ${LABEL} (MUSE_NVFP4_MODE=${MODE}, LINEAR_BACKEND=${LIN_BE:-auto})"
echo "================================================================"

MUSE_NVFP4_MODE="$MODE" LINEAR_BACKEND="$LIN_BE" LOG_FILE="$LOG" EXTRA_ARGS="$EXTRA" \
  FOREGROUND=1 bash /home/jakub/muse_glimmer_studio/start_muse_glimmer.sh > "$LOG" 2>&1 &
SRV_PID=$!
trap 'kill -TERM "$SRV_PID" 2>/dev/null || true; sleep 2; pkill -f "vllm.entrypoints.openai.api_server.*8005" 2>/dev/null || true' EXIT

for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8005/health >/dev/null 2>&1; then
    echo "Server healthy after $((i*2))s"
    break
  fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: Server died early!"
    tail -n 60 "$LOG"
    exit 1
  fi
  sleep 2
done

grep -E "Model loading|Available KV|GPU KV cache|Backends selected|linear    \||abliteration|Graph capturing" "$LOG" | tail -n 25
nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,power.draw --format=csv

PY="/home/jakub/muse_glimmer_studio/.venv/bin/python"
BENCH="/home/jakub/muse_glimmer_studio/bench_suite_muse.py"

echo "--- PPL (${LABEL}) ---"
"$PY" "$BENCH" --mode ppl --out "/home/jakub/muse_glimmer_studio/results/${LABEL}_ppl.json"
echo "--- SPEED (${LABEL}) ---"
"$PY" "$BENCH" --mode speed --prefill-lens 2048,8192,16384,32768,65536,131072 --out "/home/jakub/muse_glimmer_studio/results/${LABEL}_speed.json"
echo "--- CONCURRENCY (${LABEL}) ---"
"$PY" "$BENCH" --mode concurrency --out "/home/jakub/muse_glimmer_studio/results/${LABEL}_conc.json"

echo "=== DONE ${LABEL} ==="
