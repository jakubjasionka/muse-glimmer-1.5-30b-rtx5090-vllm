# Muse-Glimmer-1.5-30B-NVFP4 on a Single RTX 5090 (`sm_120`)

Full-stack **1M-context (`1,048,576` tokens, FP8 KV)**, **Dynamic Elastic RAM-only Cold KV Offloading (`40 GiB` / `~6.3M` tokens over PCIe 5.0)**, **Vision Tower**, **DFlash-2 (`K=15`) speculative decoding**, **OpenUncensored runtime abliteration**, and **custom SM120 CUDA kernels** for **`meta-models/Muse-Glimmer-1.5-30B-NVFP4`** in vLLM on a single consumer **NVIDIA GeForce RTX 5090 (32 GiB VRAM)**.

### Headline Numbers (Single RTX 5090, `sm_120`, 600 W cap)

| Metric | Stock / W4A16 Baseline | **This Stack (`hybrid_cal` + SM120 `fp8` Attn)** | Improvement |
|---|---:|---:|---|
| **Context Capacity (8-bit FP8 KV)** | `1,048,576` target | **`1,208,255` VRAM KV (`1.15×` 1M)** + **`~6.3M` Dynamic RAM Cold KV (`40 GiB` ceiling)** | **0.00 GiB RAM at idle** |
| **417K VRAM-Evicted Reload (PCIe 5.0)** | `60.24–60.72 s` cold prefill | **`0.685–0.804 s` (`518K–608K` eff. tok/s)** (`19.5–19.8 GB/s` H2D, `23.3 GB/s` D2H) | **`75.5–87.9×` faster (EXACT)** |
| **Prefill @ 10.3K** | 4,659 tok/s (W4A16) | **`16,216 tok/s` (`0.64 s`)** | **3.48×** vs W4A16 |
| **Prefill @ 162.9K** | 7,115 tok/s (FlashInfer) | **`10,902 tok/s` (`14.95 s`)** | **1.53×** vs FI (**3.19×** vs W4A16) |
| **Prefill @ 325.7K** | 4,449 tok/s (`73.2 s`, FI) | **`7,914 tok/s` (`41.16 s`)** | **1.78×** (-32.1 s, EXACT Needle) |
| **Prefill @ 509.4K** | 3,107 tok/s (`164.0 s`, FI) | **`6,047 tok/s` (`84.23 s`)** | **1.95×** (-79.7 s, EXACT Needle) |
| **Global Attn Kernel Peak (`Q=4096, KV=512K`)** | 203.9 TFLOPs (`171.9 ms`, FI) | **`513.9 TFLOPs` (`68.2 ms`)** | **2.52×** (bypasses RTX 5090 50% FP32 cap) |
| **Decode `c=1` (DFlash-2 `K=15`)** | 232.5–236.3 tok/s | **233.9–254.4 tok/s** (Math **389 tok/s**, Vision **393 tok/s**) | **0% decode loss** (pure W4A16 `M<=32`) |
| **Uniform Concurrency `c=8`** | 454.7 tok/s (W4A16) | **`897.7 tok/s`** (`TTFT p99 = 495 ms`) | **1.97×** |
| **Mixed `2×24K bg + 6×P0` TTFT P50 / P99** | 7,967 / 8,328 ms (W4A16) | **`500.5 / 526.4 ms`** (`max_gap = 89.0 ms`) | **15.8× lower TTFT** |
| **Quality (`n=8,188` PPL, 4 domains)** | 2.8245 (Hybrid + FI) | **`2.8216`** (`Top-1 = 94.79%` vs W4A16, **5/5 EXACT Needle**) | **Zero quality regression** |

---

## Key Engineering Breakthroughs

### 1. Bypassing RTX 5090's 50% FP32-Accumulation Tensor Core Throttle (`muse_sm120_attn.cu`)

On consumer GeForce RTX 5090 (`sm_120`), NVIDIA caps FP32-accumulating Tensor Core MMAs at **50% rate** while leaving **FP16-accumulating** MMAs unthrottled (measured directly via PTX microbenchmarks on RTX 5090 +200 MHz GPC):
- `mma.m16n8k16.f32.bf16`: **280.4 TFLOPs** (50% throttled → FlashInfer saturates at **204 TFLOPs**)
- `mma.m16n8k16.f16.f16`: **550.5 TFLOPs** (**1.96×** unthrottled)
- `mma.m16n8k32.f16.e4m3`: **1,099.0 TFLOPs** (**3.92×** unthrottled)

Muse-Glimmer 1.5 30B has 52 decoder layers: `39` Sliding-Window (`W=2048`, linear `O(L)`) + `13` Global NoPE layers (`H_q=32, H_kv=2, D=128`) with weightless FP32 `qk_norm` on both `Q` and `K`. Because `qk_norm` bounds `Q, K` to `O(1)`, we use **Two-Level Accumulation** (unthrottled `FP16` inner MMA tile accumulation + exact `FP32` outer online softmax & running `O_fp32` immune to 1M-context drift):

- **Variant 1 (`MUSE_SM120_ATTN_MODE=fp16`)**: `mma.m16n8k16.f16.f16`, shared 1× FP8→FP16 tile dequant in SMEM, hardware `ldmatrix.m8n8.x4` + `ldmatrix.m8n8.x4.trans` (zero software V transpose, 0 bank conflicts). Hits **310–375 TFLOPs** (`cos = 0.999996` vs FlashInfer).
- **Variant 2 (`MUSE_SM120_ATTN_MODE=fp8`, Default)**: `mma.m16n8k32.f16.e4m3`, reads FP8 E4M3 paged KV directly with zero dequantization, `B_c=128`, streaming tile-max-normalized FP8 `P` quantization (`P_peak = 16.0`, 10 full octaves of FP8 normal precision, overflow-proof). Hits **490–525 TFLOPs** (`cos = 0.99945` vs FlashInfer).
- **Both variants** feature **0 register spills**, 1-sync `cp.async.cg.shared.global` double-buffered KV prefetching, software-pipelined `ldmatrix`, packed `__hmax2` reductions, conditional `O_fp32` rescaling, and **L2-aware Split-KV** (`blockIdx.z = split_id`) that eliminates `1024 % 170` wave-tail quantization and keeps every split inside RTX 5090's 96 MB L2 cache up to 1M tokens.
- Hooked cleanly into vLLM's `FlashInferImpl.forward` (`patches/muse_glimmer_sm120_attn.patch`) strictly for the 13 global causal prefill layers; SWA layers, bidirectional Vision prefixes, and XQA decode remain on FlashInfer.

### 2. Zero-Extra-VRAM Hybrid NVFP4 W4A16/W4A4 (`muse_sm120_ops.cu`, `patches/muse_glimmer_nvfp4_mode.patch`)

Stores every text decoder weight **once** in CUTLASS NVFP4 layout (`0.00 MB` extra VRAM) behind `torch.library.custom_op` (fullgraph `torch.compile` + CUDA-Graph safe):
- **`M <= 32` (`c=1..2` DFlash-2 decode):** Zero-repack W4A16 (`b12x_a16` for wide `gate_up_proj` + custom SM120 `nvfp4_w4a16_v4_kernel` for `down/qkv/out_gate/o_proj`, `cos = 1.0000000` vs Marlin W4A16).
- **`M > 32` (`c=4..8` decode & prefill):** Static-calibrated CUTLASS W4A4 FP4 Tensor Cores (`calibrate_attn_scales.py` fixes CUDA-Graph padding contamination on dynamic `amax` and lifts `c=8` from `470` to `898–922 tok/s`).
- Strictly gated on `model_tag == "backbone"` so `DFlash-2` stays on `HummingNvFp4LinearKernel` (W4A16).

### 3. Single-Pass Fused Abliteration + GemmaRMSNorm + Residual Add (`muse_sm120_ops.cu`, `patches/muse_glimmer_abliteration.patch`)

Replaces 104× cuBLAS `gemv2T` + Triton norm dispatches (`3.06 ms/step`) with a single-pass register-resident FP32 CUDA kernel (`3.76 us/call` = `0.39 ms/step`), saving **`~2.67 ms/step`** across all 52 layers while applying `OpenUncensored` abliteration at runtime (`s=1.0`, `2.77 MB` VRAM).

### 4. SeedInfer-Style Low-Latency Scheduler & Priority Gateway (`priority_gateway.py`)

Using `--max-num-batched-tokens 4096 --long-prefill-token-threshold 256 --scheduling-policy priority` plus the lightweight reverse proxy `priority_gateway.py` (`:8006 -> :8005`):
- **0% single-user prefill loss** (vLLM bypasses `long_prefill_token_threshold` when `num_eligible_reqs <= 1`).
- **15.8× lower mixed-load TTFT P50/P99** (`500.5 / 526.4 ms` vs `7,967 / 8,328 ms`) and continuous `89 ms` max inter-token gap while two heavy 24K–30K background prefills run concurrently.

### 5. Dynamic Elastic RAM-Only Cold KV Offloading (`patches/muse_glimmer_dynamic_kv_offload.patch`)

Turns idle host RAM (`62 GiB`) into an elastic, **RAM-only** cold KV cache (strictly no disk/NVMe tier) over **PCIe 5.0 ×16** while protecting the OS from OOM/swapping:
- **Zero `/dev/shm` Cap & Zero Idle Bloat:** Replaces stock `/dev/shm` files (`32 GiB` tmpfs cap + eager full pinning) with a `MAP_PRIVATE | MAP_ANONYMOUS` virtual reservation (`40 GiB` ceiling = `162 × 253.5 MiB` slabs ≈ **`~6.3M` tokens**) consuming **`0.00 GiB` physical RAM at startup**.
- **Lazy On-Demand Slab Pinning + 1-Slab Background Pre-Pin:** Slabs are faulted (`MADV_POPULATE_WRITE`) and CUDA-registered (`cudaHostRegister`) only when first used, with packed lowest-slab allocation and 1-slab background pre-pinning ahead of demand (`~23.3 GB/s` async `GPU→RAM` store, `~19.5–19.8 GB/s` `RAM→GPU` reload).
- **Real-Time Linux `/proc/meminfo` Pressure Governor:** Polls `MemAvailable` every `0.25 s` (even while vLLM is idle) using vLLM's `manager.lock` exclusion protocol. When OS headroom falls below `MUSE_KV_RAM_RESERVE_GB` (default `12 GiB`), cold `ref_cnt == 0` slabs are evicted, unregistered (`cudaHostUnregister`), and immediately returned to Linux via `madvise(MADV_DONTNEED)` (`~10 ms/slab`) — verified under a live `35.4 GiB` RAM pressure balloon (`12.13 → 6.19 GiB` pinned, `15.60 → 9.64 GiB` `VmRSS`, `MemAvailable` held at `12.1 GiB`, `0 MiB` swap growth, uninterrupted serving).
- **Three Upstream vLLM Fixes Included:**
  1. `DFlashSlidingWindowManager.reachable_block_mask` + `_num_unbacked_leading_blocks`: anchors DFlash-2's `64`-token drafter window at `hit_tokens` (512-aligned) instead of `boundary_tokens`, fixing an **87.5% (`7/8`) spurious RAM-reload miss** whenever `prompt_tokens % 512 >= 64` (verified `75.5×` reload on worst-case `rem=511`!).
  2. Excludes local `OffloadingConnector` from disaggregated `enable_mm_embeds=True` auto-activation, saving **`2.13 GiB` VRAM** on multimodal models with `video=0`.
  3. Exempts `KVCacheAccess.IN_PROCESS` connectors from the `expandable_segments:True` rejection, retaining the full **`1,208,255` VRAM KV tokens** without `--enable-cumem-allocator` overhead.

---

## Repository Layout

| File | Description |
|---|---|
| `muse_sm120_attn.cu` | SM120 Two-Level `FP16→FP16` (V1) & `FP8→FP16` (V2) paged causal prefill attention kernels + L2-aware Split-KV |
| `muse_sm120_ops.cu` | Zero-repack NVFP4 W4A16 kernel + single-pass fused Abliteration + GemmaRMSNorm + Add kernel |
| `muse_sm120_ops.py` | Python `ctypes` + `torch.library.custom_op` bridge (symlinked into vLLM's `site-packages`) |
| `build_kernels.sh` | One-command `nvcc` SM120 build script producing `libmuse_sm120_ops.so` and `libmuse_sm120_attn.so` |
| `patches/muse_glimmer_abliteration.patch` | vLLM patch adding runtime abliteration hook + fused CUDA norm |
| `patches/muse_glimmer_nvfp4_mode.patch` | vLLM patch adding `MUSE_NVFP4_MODE=hybrid\|w4a4\|w4a16\|stock` + static attention scale loader |
| `patches/muse_glimmer_sm120_attn.patch` | vLLM `flashinfer.py` patch dispatching global prefill attention to `muse_sm120_attn` (`fp8`/`fp16`/`off`) |
| `patches/muse_glimmer_dynamic_kv_offload.patch` | Dynamic elastic RAM-only slab pool, `/proc/meminfo` OS pressure governor, `DFlashSlidingWindowManager` alignment fix, and multimodal/`IN_PROCESS` VRAM fixes |
| `bench_kv_offload.py` | End-to-end verification of idle 0-RSS startup, 1.7M VRAM overflow → PCIe 5.0 RAM reload (`75–88×`, EXACT Needle), live OS pressure balloon shrink/regrow, and zero-regression decode/Vision |
| `calibrate_attn_scales.py` | Out-of-distribution static `input_scale` calibrator for 156 attention NVFP4 projections |
| `start_muse_glimmer.sh` | Production vLLM launcher (`:8005`) with 1M FP8 KV, Vision, DFlash-2, Hybrid NVFP4, SM120 `fp8` Attn |
| `priority_gateway.py` | SeedInfer-style OpenAI reverse proxy (`:8006 -> :8005`) injecting request priority by prompt size |
| `bench_sm120_attn.py` | Standalone FlashInfer vs SM120 `fp16` / `fp8` accuracy (`cos`/`rel_L2`) & TFLOPs microbenchmark |
| `bench_suite_muse.py` | End-to-end verification (Text/Vision/Abliteration/DFlash-2), PPL/KL5, 10K–512K Needle, and Concurrency suite |
| `run_attn_ab.sh` / `run_ab_mode.sh` / `sweep_latency_streaming.sh` | Reproducible automated A/B benchmark harnesses |
| `BENCHMARK_REPORT.md` | Full engineering & benchmark report (all modes, domains, concurrency sweeps, raw metrics) |

---

## Quickstart

### 1. Requirements
- NVIDIA RTX 5090 (`sm_120`, 32 GiB VRAM), CUDA 12.8+ / 13.x (`nvcc`), Python 3.12
- `vLLM` nightly with native Muse-Glimmer 1.5 support (`v0.36.0rc1.dev517+` / PR #75696), `FlashInfer 0.7.7+`, `PyTorch 2.14+`
- Models (download from Hugging Face):
  - `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
  - `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash-2` drafter)
  - Optional: `abliteration_edit.safetensors` (extracted from `sandpies/Muse-Glimmer-1.5-30B-OpenUncensored`)

### 2. Build SM120 CUDA Kernels & Apply vLLM Patches
```bash
# 1. Compile both SM120 shared libraries
bash build_kernels.sh

# 2. Symlink Python ops bridge into your vLLM venv site-packages
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
ln -sf "$(pwd)/muse_sm120_ops.py" "$SITE/muse_sm120_ops.py"

# 3. Apply the 4 reproducible vLLM patches
(cd "$SITE" && patch -p0 < "$(pwd)/patches/muse_glimmer_abliteration.patch")
(cd "$SITE" && patch -p0 < "$(pwd)/patches/muse_glimmer_nvfp4_mode.patch")
(cd "$SITE" && patch -p0 < "$(pwd)/patches/muse_glimmer_sm120_attn.patch")
(cd "$SITE" && patch -p1 < "$(pwd)/patches/muse_glimmer_dynamic_kv_offload.patch")
```

### 3. Calibrate Static Attention W4A4 Scales (One-Time, ~15s)
```bash
python calibrate_attn_scales.py \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --out /path/to/attn_w4a4_scales.safetensors
```

### 4. Launch Server & Priority Gateway
```bash
# Direct vLLM server on :8005 (defaults: hybrid NVFP4 + SM120 fp8 attention + 1M FP8 KV + Vision + DFlash-2)
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
DFLASH_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
MUSE_ATTN_W4A4_SCALES=/path/to/attn_w4a4_scales.safetensors \
bash start_muse_glimmer.sh

# Optional: SeedInfer Priority Gateway on :8006 -> :8005
python priority_gateway.py --port 8006 --upstream http://127.0.0.1:8005
```

### 5. Runtime Mode Switches
```bash
MUSE_SM120_ATTN_MODE=fp8  bash start_muse_glimmer.sh  # Default: 514T FP8->FP16 global prefill (1.95x @ 509K)
MUSE_SM120_ATTN_MODE=fp16 bash start_muse_glimmer.sh  # 324T FP16->FP16 global prefill (cos=0.999996)
MUSE_SM120_ATTN_MODE=off  bash start_muse_glimmer.sh  # Stock FlashInfer attention (204T)
MUSE_NVFP4_MODE=w4a16     bash start_muse_glimmer.sh  # Pure W4A16 (zero activation quant, PPL 2.7745)
KV_OFFLOAD_RAM_MAX_GB=40 MUSE_KV_RAM_RESERVE_GB=12 bash start_muse_glimmer.sh  # Default: elastic 0..40 GiB RAM KV cache
KV_OFFLOAD_RAM_MAX_GB=0   bash start_muse_glimmer.sh  # Disable RAM cold KV offloading
```

---

## Detailed Benchmarks

See [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) for the complete 4-way quantization A/B (`w4a16`, `stock`, `hybrid_cal`, `w4a4_cal`), 3-way attention A/B (`FlashInfer`, `SM120 fp16`, `SM120 fp8`), scheduler sweep (`b4096_lpt256`), and raw JSON results under `results/`.

## License

MIT
