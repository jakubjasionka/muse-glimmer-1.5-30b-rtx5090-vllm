#!/usr/bin/env bash
# Launcher for meta-models/Muse-Glimmer-1.5-30B-NVFP4 + OpenUncensored runtime abliteration
# + Vision Tower + DFlash-2 NVFP4 drafter on RTX 5090 (32 GiB VRAM, sm_120).
# Weights & JIT caches live on KIOXIA /mnt/e; isolated Python 3.12 venv lives on Linux /.
set -euo pipefail

VENV="/home/jakub/muse_glimmer_studio/.venv"
MODEL_DIR="${MODEL_DIR:-/mnt/e/models/muse_glimmer_1_5/Muse-Glimmer-1.5-30B-NVFP4}"
DFLASH_MODEL="${DFLASH_MODEL:-/mnt/e/models/muse_glimmer_1_5/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
SERVED_NAME="${SERVED_NAME:-muse-glimmer-1.5-30b-uncensored-nvfp4}"
CACHE_BASE="/mnt/e/cache"
LOG_FILE="${LOG_FILE:-/home/jakub/muse_glimmer_studio/vllm_muse.log}"
PID_FILE="${PID_FILE:-/home/jakub/muse_glimmer_studio/vllm_muse.pid}"

PORT="${PORT:-8005}"
KV_DTYPE="${KV_DTYPE:-fp8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
SCHEDULING_POLICY="${SCHEDULING_POLICY:-priority}"
SPEC_TOKENS="${SPEC_TOKENS:-15}"
DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
ENABLE_VISION="${ENABLE_VISION:-1}"
LIMIT_MM_PER_PROMPT="${LIMIT_MM_PER_PROMPT:-{\"image\":8,\"video\":0}}"
LINEAR_BACKEND="${LINEAR_BACKEND:-}"
DISABLE_EXTENSIBLE_KV="${DISABLE_EXTENSIBLE_KV:-1}"
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES-}"
CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-1 2 4 8 16 32 48 64 96 128}"
MUSE_NVFP4_MODE="${MUSE_NVFP4_MODE:-hybrid}"
MUSE_NVFP4_W4A16_MAX_M="${MUSE_NVFP4_W4A16_MAX_M:-32}"
MUSE_HYBRID_B12X_GATEUP="${MUSE_HYBRID_B12X_GATEUP:-1}"
MUSE_USE_FUSED_ABLIT="${MUSE_USE_FUSED_ABLIT:-1}"
MUSE_ATTN_W4A4_SCALES="${MUSE_ATTN_W4A4_SCALES:-/mnt/e/models/muse_glimmer_1_5/attn_w4a4_scales.safetensors}"
MUSE_ABLITERATION_EDIT="${MUSE_ABLITERATION_EDIT-/mnt/e/models/muse_glimmer_1_5/abliteration/abliteration_edit.safetensors}"
MUSE_ABLITERATION_SCALE="${MUSE_ABLITERATION_SCALE:-1.0}"
MUSE_SM120_ATTN_MODE="${MUSE_SM120_ATTN_MODE:-fp8}"
MUSE_SM120_ATTN_MIN_Q="${MUSE_SM120_ATTN_MIN_Q:-128}"
KV_OFFLOAD_RAM_MAX_GB="${KV_OFFLOAD_RAM_MAX_GB:-40}"
MUSE_KV_OFFLOAD_DYNAMIC="${MUSE_KV_OFFLOAD_DYNAMIC:-1}"
MUSE_KV_RAM_RESERVE_GB="${MUSE_KV_RAM_RESERVE_GB:-12}"
MUSE_KV_RAM_MIN_GB="${MUSE_KV_RAM_MIN_GB:-0}"
MUSE_KV_RAM_SLAB_MB="${MUSE_KV_RAM_SLAB_MB:-256}"
MUSE_KV_RAM_HYSTERESIS_GB="${MUSE_KV_RAM_HYSTERESIS_GB:-1.5}"
MUSE_KV_RAM_POLL_SEC="${MUSE_KV_RAM_POLL_SEC:-0.25}"
MUSE_KV_RAM_PREPIN_AHEAD="${MUSE_KV_RAM_PREPIN_AHEAD:-1}"
MUSE_KV_RAM_THP="${MUSE_KV_RAM_THP:-1}"
MUSE_KV_RAM_STATUS_FILE="${MUSE_KV_RAM_STATUS_FILE:-/tmp/vllm_muse_dynamic_ram_status.json}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-256}"
LONG_PREFILL_ADAPTIVE="${LONG_PREFILL_ADAPTIVE:-0}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-muse}"
REASONING_PARSER="${REASONING_PARSER:-muse}"
FOREGROUND="${FOREGROUND:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ ! -d "$MODEL_DIR" ]; then
    echo "ERROR: Model dir not found: $MODEL_DIR" >&2
    exit 1
fi

mkdir -p \
    "$CACHE_BASE/vllm_${MUSE_NVFP4_MODE}" \
    "$CACHE_BASE/flashinfer" \
    "$CACHE_BASE/triton" \
    "$CACHE_BASE/inductor_${MUSE_NVFP4_MODE}" \
    "$CACHE_BASE/nv" \
    "$CACHE_BASE/xdg" \
    "$CACHE_BASE/humming" \
    /tmp/vllm_muse_tmp

# Stop any previous instance started by this script (or listening on the same port)
STOP_PIDS=""
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE" 2>/dev/null || true)
    [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null && STOP_PIDS="$OLD_PID"
    rm -f "$PID_FILE"
fi
PORT_PIDS=$(pgrep -f "vllm\.entrypoints\.openai\.api_server.*--port ${PORT}(\$|[[:space:]])" 2>/dev/null || true)
for p in $PORT_PIDS; do
    case " $STOP_PIDS " in *" $p "*) ;; *) STOP_PIDS="$STOP_PIDS $p" ;; esac
done
if [ -n "${STOP_PIDS// /}" ]; then
    echo "Stopping previous Muse-Glimmer vLLM (PIDs:${STOP_PIDS})..."
    for p in $STOP_PIDS; do kill -TERM "$p" 2>/dev/null || true; done
    for _ in {1..40}; do
        ALIVE=0
        for p in $STOP_PIDS; do kill -0 "$p" 2>/dev/null && ALIVE=1; done
        [ "$ALIVE" -eq 0 ] && break
        sleep 0.5
    done
    for p in $STOP_PIDS; do kill -KILL "$p" 2>/dev/null || true; done
fi

# CUDA / JIT environment (keep root NVMe clean; caches on /mnt/e & /tmp)
export CUDA_HOME="$VENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export FLASHINFER_CUDA_ARCH_LIST="12.0f"
export TORCH_CUDA_ARCH_LIST="12.0"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
export VLLM_CACHE_ROOT="$CACHE_BASE/vllm_${MUSE_NVFP4_MODE}"
export FLASHINFER_WORKSPACE_BASE="$CACHE_BASE/flashinfer"
export TRITON_CACHE_DIR="$CACHE_BASE/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/inductor_${MUSE_NVFP4_MODE}"
export CUDA_CACHE_PATH="$CACHE_BASE/nv"
export XDG_CACHE_HOME="$CACHE_BASE/xdg"
export HUMMING_CACHE_DIR="$CACHE_BASE/humming"
export HF_HOME="$CACHE_BASE/hf"
export HF_HUB_OFFLINE="1"
export TMPDIR="/tmp/vllm_muse_tmp"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="1"
export TOKENIZERS_PARALLELISM="false"
export VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES="0"

export MUSE_NVFP4_MODE
export MUSE_NVFP4_W4A16_MAX_M
export MUSE_HYBRID_B12X_GATEUP
export MUSE_USE_FUSED_ABLIT
export MUSE_ATTN_W4A4_SCALES
export MUSE_ABLITERATION_EDIT
export MUSE_ABLITERATION_SCALE
export MUSE_SM120_ATTN_MODE
export MUSE_SM120_ATTN_MIN_Q
export MUSE_KV_OFFLOAD_DYNAMIC
export MUSE_KV_RAM_RESERVE_GB
export MUSE_KV_RAM_MIN_GB
export MUSE_KV_RAM_SLAB_MB
export MUSE_KV_RAM_HYSTERESIS_GB
export MUSE_KV_RAM_POLL_SEC
export MUSE_KV_RAM_PREPIN_AHEAD
export MUSE_KV_RAM_THP
export MUSE_KV_RAM_STATUS_FILE

NVIDIA_LIBS=$(find "$VENV/lib/python3.12/site-packages/nvidia" -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: -)
export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

read -r -a CG_SIZES_ARR <<< "$CUDAGRAPH_CAPTURE_SIZES"

CMD=(
    "$VENV/bin/python" -m vllm.entrypoints.openai.api_server
    --model "$MODEL_DIR"
    --served-model-name "$SERVED_NAME"
    --tensor-parallel-size 1
    --dtype bfloat16
    --kv-cache-dtype "$KV_DTYPE"
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
    --scheduling-policy "$SCHEDULING_POLICY"
    --enable-prefix-caching
    --enable-chunked-prefill
    --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
    --cudagraph-capture-sizes "${CG_SIZES_ARR[@]}"
    --generation-config auto
    --enable-auto-tool-choice
    --tool-call-parser "$TOOL_CALL_PARSER"
    --reasoning-parser "$REASONING_PARSER"
    --enable-prompt-tokens-details
    --host 0.0.0.0
    --port "$PORT"
)

if [ "$ENABLE_VISION" = "0" ]; then
    CMD+=(--language-model-only)
elif [ -n "$LIMIT_MM_PER_PROMPT" ]; then
    CMD+=(--limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT")
fi

if [ -n "$LINEAR_BACKEND" ]; then
    CMD+=(--linear-backend "$LINEAR_BACKEND")
fi

if [ "$DISABLE_EXTENSIBLE_KV" = "1" ]; then
    CMD+=(--disable-extensible-kv-cache)
fi

if [ -n "$KV_CACHE_MEMORY_BYTES" ]; then
    CMD+=(--kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES")
fi

if [ "${LONG_PREFILL_THRESHOLD}" -gt 0 ] 2>/dev/null; then
    CMD+=(--long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD")
    if [ "$LONG_PREFILL_ADAPTIVE" = "1" ]; then
        CMD+=(--long-prefill-token-threshold-adaptive)
    fi
fi

if [ -n "$ATTENTION_BACKEND" ]; then
    CMD+=(--attention-backend "$ATTENTION_BACKEND")
fi

KV_OFFLOAD_DESC="off"
if [ -n "$KV_OFFLOAD_RAM_MAX_GB" ] && awk "BEGIN {exit !($KV_OFFLOAD_RAM_MAX_GB > 0)}" 2>/dev/null; then
    CMD+=(--kv-offloading-backend native --kv-offloading-size "$KV_OFFLOAD_RAM_MAX_GB")
    if [ "$MUSE_KV_OFFLOAD_DYNAMIC" = "1" ]; then
        KV_OFFLOAD_DESC="ram_dynamic(max=${KV_OFFLOAD_RAM_MAX_GB}G,res=${MUSE_KV_RAM_RESERVE_GB}G,slab=${MUSE_KV_RAM_SLAB_MB}M)"
    else
        KV_OFFLOAD_DESC="ram_static(${KV_OFFLOAD_RAM_MAX_GB}G)"
    fi
fi

if [ "${SPEC_TOKENS}" -gt 0 ] 2>/dev/null; then
    if [ ! -d "$DFLASH_MODEL" ]; then
        echo "ERROR: DFlash-2 model dir not found: $DFLASH_MODEL" >&2
        exit 1
    fi
    CMD+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"${DFLASH_MODEL}\",\"num_speculative_tokens\":${SPEC_TOKENS},\"kv_cache_dtype\":\"${DRAFT_KV_DTYPE}\"}")
    SPEC_DESC="dflash2(k=${SPEC_TOKENS},kv=${DRAFT_KV_DTYPE})"
else
    SPEC_DESC="off"
fi

if [ -n "$EXTRA_ARGS" ]; then
    # shellcheck disable=SC2206
    CMD+=($EXTRA_ARGS)
fi

echo "Starting Muse-Glimmer-1.5-30B-NVFP4 on :${PORT} | nvfp4=${MUSE_NVFP4_MODE} sm120_attn=${MUSE_SM120_ATTN_MODE} lin_be=${LINEAR_BACKEND:-auto} kv=${KV_DTYPE} offload=${KV_OFFLOAD_DESC} len=${MAX_MODEL_LEN} seqs=${MAX_NUM_SEQS} batched=${MAX_BATCHED_TOKENS} sched=${SCHEDULING_POLICY} vision=${ENABLE_VISION} spec=${SPEC_DESC} ablit=${MUSE_ABLITERATION_EDIT:+on} util=${GPU_MEM_UTIL}"
if [ "$FOREGROUND" = "1" ]; then
    exec "${CMD[@]}"
else
    : > "$LOG_FILE"
    nohup "${CMD[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
    NEW_PID=$!
    echo "$NEW_PID" > "$PID_FILE"
    echo "PID=$NEW_PID | Log: $LOG_FILE"
fi
