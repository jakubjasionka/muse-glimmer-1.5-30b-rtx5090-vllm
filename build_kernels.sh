#!/usr/bin/env bash
# Reproducible SM120 (RTX 5090 Blackwell) CUDA kernel build script for Muse-Glimmer-1.5-30B-NVFP4.
# Builds:
#   1. libmuse_sm120_ops.so  — Zero-Repack Hybrid NVFP4 W4A16 + Fused Abliteration/GemmaRMSNorm/Add
#   2. libmuse_sm120_attn.so — Two-Level FP16->FP16 (550T) & FP8->FP16 (1099T) Paged Causal Prefill Attention
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
ARCH="${CUDA_ARCH:-sm_120}"

if [ ! -x "$NVCC" ]; then
    echo "ERROR: nvcc not found (set NVCC=/path/to/nvcc)" >&2
    exit 1
fi

echo "Building with $NVCC for $ARCH..."
"$NVCC" -O3 --use_fast_math -std=c++17 -arch="$ARCH" --shared -Xcompiler -fPIC \
    "$DIR/muse_sm120_ops.cu" -o "$DIR/libmuse_sm120_ops.so"
"$NVCC" -O3 --use_fast_math -std=c++17 -arch="$ARCH" --shared -Xcompiler -fPIC \
    "$DIR/muse_sm120_attn.cu" -o "$DIR/libmuse_sm120_attn.so"

echo "Built:"
ls -lh "$DIR/libmuse_sm120_ops.so" "$DIR/libmuse_sm120_attn.so"
