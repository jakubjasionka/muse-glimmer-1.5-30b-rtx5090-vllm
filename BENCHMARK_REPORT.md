# Muse-Glimmer-1.5-30B-NVFP4 (Uncensored + Vision + DFlash-2 + 1M Context) — RTX 5090 Benchmark & Engineering Report

**Date:** 2026-12-21  
**Hardware:** NVIDIA GeForce RTX 5090 (`sm_120`, 32,607 MiB VRAM, OC `+3000 MHz` GDDR7 = `15501 MHz / 31.0 Gbps`, `+200 MHz` GPC = `3405 MHz`, 600 W cap via `rtx5090-mem-oc.service`), Intel Core i7-14700K (20C/28T), 62 GiB RAM, KIOXIA NVMe (`/mnt/e` for weights & caches, `/` for venv).  
**Engine:** `vLLM 0.36.0rc1.dev517+g3badf9540` (native Muse Glimmer 1.5 PR #75696), `PyTorch 2.14.0+cu132`, `FlashInfer 0.7.7` (`xqa` FP8 KV decode backend on `sm_120`).

---

## 1. Model Stack & Memory Footprint (1M Context + Vision + DFlash-2 + Runtime Abliteration)

| Component | Path / Source | Precision / Layout | VRAM |
|---|---|---|---:|
| **Target Model** | `/mnt/e/models/muse_glimmer_1_5/Muse-Glimmer-1.5-30B-NVFP4` (`meta-models` QAD NVFP4, KLD `0.0493`) | Text MLP `NVFP4`, Text Attn `W4A16_NVFP4` → **Zero-Repack Hybrid W4A16/W4A4**, Vision `MXFP8 + W4A16_NVFP4` | 18.21 GiB (with DFlash-2 + Vision) |
| **Speculative Drafter** | `/mnt/e/models/muse_glimmer_1_5/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash-2`, `K=15`, 5 layers) | `HummingNvFp4LinearKernel` (W4A16, isolated via `model_tag == "backbone"` check) | included above (1.87 GB on disk) |
| **Runtime Abliteration** | `/mnt/e/models/muse_glimmer_1_5/abliteration/abliteration_edit.safetensors` (`OpenUncensored`, 52 layers, `s=1.0`) | Fused single-pass FP32 CUDA kernel `fused_ablit_gemma_rmsnorm_add` (`3.76 us @ M=16`) | 2.77 MB |
| **Static Attention Scales** | `/mnt/e/models/muse_glimmer_1_5/attn_w4a4_scales.safetensors` (156 projections) | Calibrated FP32 `input_scale = 1.05 * amax / 2688.0` (out-of-distribution corpus) | 624 B |
| **KV Cache (8-bit FP8 + Dynamic RAM)** | `--kv-cache-dtype fp8 --max-model-len 1048576 --kv-offloading-backend native --kv-offloading-size 40` (`MUSE_KV_OFFLOAD_DYNAMIC=1`) | **`1,208,255` VRAM KV tokens (`1.15×` 1M)** + **`0..40 GiB` (`~6.3M` tok) elastic RAM cold KV** (0 B at idle, 0 B `/dev/shm`) | 8.09 GiB VRAM (`0.00 GiB` RAM at idle) |
| **Free Headroom** | `--gpu-memory-utilization 0.90` | Available for multi-image Vision activations & `prompt_logprobs` | ~2.94 GiB |

---

## 2. Custom SM120 Engineering Optimizations Implemented

1. **Zero-Extra-VRAM Hybrid W4A16/W4A4 Engine (`MUSE_NVFP4_MODE=hybrid`)**  
   Files: `muse_sm120_ops.cu`, `muse_sm120_ops.py`, `patches/muse_glimmer_nvfp4_mode.patch`  
   - Stores all 260 text decoder projections **once** in SM120 CUTLASS NVFP4 layout (`[N, K/2]` row-major uint8 + swizzled 128×4 FP8 E4M3 scales) — **0.00 MB extra VRAM**.
   - Registered as `torch.library.custom_op` (`muse_ops::nvfp4_hybrid_static_mm`, fullgraph `torch.compile` + CUDA-Graph bit-exact verified):
     - **`M <= 32` (`c=1..2` DFlash-2 decode):** Runs zero-copy W4A16 (`b12x_a16` for wide `gate_up_proj` `39936×6656` at `111.6 us` + custom SM120 `nvfp4_w4a16_v4_kernel` for `down/qkv/out_gate/o_proj` at `65.5 / 20.5 / 20.5 / 20.4 us`, **`cos = 1.0000000`** vs Marlin W4A16).
     - **`M > 32` (`c=4..8` decode & all prefill):** Runs static-calibrated SM120 CUTLASS W4A4 FP4 Tensor Cores (`cutlass_scaled_fp4_mm`).
   - Strictly gated on `vllm.compilation.backends.model_tag == "backbone"` so `DFlash2Qwen3ForCausalLM` (`dflash_head`) always stays on `HummingNvFp4LinearKernel` (W4A16).

2. **Fused Single-Pass Abliteration + GemmaRMSNorm + Residual Add (`muse_ops::fused_ablit_gemma_rmsnorm_add`)**  
   Files: `muse_sm120_ops.cu`, `patches/muse_glimmer_abliteration.patch`  
   - Live PyTorch GPU profiling (`profiles/w4a16_decode/`) revealed that naive `torch.matmul(x.float(), v)` dispatched 104× cuBLAS `gemv2T_kernel_val` calls (`20.5 us` each = `2.13 ms/step`, `11.7%` of total GPU time) plus `8.9 us` Triton fused norm (`3.06 ms/step` total).
   - Replaced with a single-pass SM120 CUDA kernel keeping `x` in registers: exact FP32 dot product → FP32 rank-1 subtraction → FP32 RMSNorm with `+1` Gemma offset → BF16 residual add in **`3.76 us/call` (`0.39 ms/step` for all 104 layers — saving `~2.67 ms/step`!)**.

3. **Static Per-Layer Attention W4A4 Scale Calibration (`calibrate_attn_scales.py`)**  
   - Solved a subtle CUDA-Graph padding bug: dynamic `x_2d.abs().amax()` over padded CUDA-Graph batches (`c=8` after 1 sequence exits, or padded tail prefill chunks) read garbage/uninitialized padding rows, collapsing `c=8` DFlash-2 `AL` from `~4.5` to `1.83`.
   - Calibrating 156 static `input_scale` scalars once (`attn_w4a4_scales.safetensors`) completely eliminated padding-row contamination, removed 156 `amax` reductions per step, lifted `c=8` aggregate throughput from `465–473` to **`884–922 tok/s`**, and achieved **6/6 EXACT Needle** across 2K–163K.

4. **Custom SM120 Two-Level FP16→FP32 Paged Causal Prefill Attention (`muse_sm120_attn.cu`, `patches/muse_glimmer_sm120_attn.patch`)**  
   - **Silicon root cause:** On GeForce RTX 5090 (`sm_120`), NVIDIA throttles FP32-accumulating Tensor Core MMA instructions to 50% rate (`mma.m16n8k16.f32.bf16` = **280.4 TFLOPs** peak; FlashInfer saturates at **204 TFLOPs**). Meanwhile, **FP16-accumulating** Tensor Core MMAs run at **full unthrottled silicon speed**:
     - `mma.m16n8k16.f16.f16`: **550.5 TFLOPs** (**1.96×** BF16→FP32)
     - `mma.m16n8k32.f16.e4m3`: **1,099.0 TFLOPs** (**3.92×** BF16→FP32!)
   - Because Muse-Glimmer applies weightless FP32 `qk_norm` to both `Q` and `K` across all 13 global NoPE layers (`H_q=32, H_kv=2, D=128`), `Q` and `K` are naturally `O(1)`, making inner tile FP16 accumulation overflow-safe while outer online softmax + running `O_fp32` remain exact FP32 (immune to 1M-context drift).
   - Built **both** variants cleanly in `muse_sm120_attn.cu` (v5: **0 bytes stack frame, 0 register spills**, 1-sync `cp.async.cg` double-buffered KV pipeline, software-pipelined `ldmatrix.m8n8.x4/.trans` with 0 bank conflicts, packed `__hmax2` max reduction, conditional `O_fp32` rescale, and L2-aware Split-KV keeping every KV split inside RTX 5090's 96 MB L2 cache up to 1M context):
     - **Variant 1 (`MUSE_SM120_ATTN_MODE=fp16`):** Pre-dequantizes FP8 KV → FP16 once per tile in SMEM; hardware `ldmatrix.x4.trans` eliminates software V transpose; achieves **310–375 TFLOPs (`1.47–1.78×` FlashInfer)** with **`cos = 0.999996`**.
     - **Variant 2 (`MUSE_SM120_ATTN_MODE=fp8`, Production Default):** Direct FP8 E4M3 KV reads (zero dequant), `B_c=128`, streaming tile-max-normalized FP8 P quantization (`P_peak == 16.0`, 10 full FP8 octaves, guaranteed overflow-proof); achieves **490–525 TFLOPs (`2.40–2.52×` FlashInfer)** with **`cos = 0.99945`**.
   - Strictly gated in `flashinfer.py` to the **13 full global NoPE layers** (`window_left < 0`, `causal=True`, `mm_wrapper is None`, `num_prefill_tokens >= 128`); all 39 SWA layers, bidirectional Vision prefixes, and XQA decode remain untouched on FlashInfer.

5. **Dynamic Elastic RAM-Only Cold KV Cache Offloading (`patches/muse_glimmer_dynamic_kv_offload.patch`, `vllm/v1/kv_offload/cpu/dynamic_ram.py`)**  
   - **Motivation:** Leverage `62 GiB` host RAM over **PCIe Gen 5 ×16** without touching NVMe/disk and without statically locking 30+ GiB of RAM or hitting Linux's `32 GiB` `/dev/shm` tmpfs cap.
   - **Architecture:**
     - Allocates a private `MAP_PRIVATE | MAP_ANONYMOUS` virtual reservation (`40.00 GiB` ceiling = `162 × 253.5 MiB` slabs, `78` chunks/slab, `12,603` total chunks ≈ **`~6.3M` tokens**) costing **`0.00 GiB` physical RSS at startup** and **`0 B` in `/dev/shm`**.
     - Slab-packed chunk allocator packs live chunks into lowest-index active slabs; `CPUOffloadingWorker` lazily faults (`MADV_POPULATE_WRITE`) and CUDA-registers (`cudaHostRegister`) slabs on first DMA (`~48 ms/slab`), assisted by a strictly bounded 1-slab background pre-pinner (`MUSE_KV_RAM_PREPIN_AHEAD=1`).
     - Background OS pressure governor (`vllm_dynamic_kv_ram_governor`, `poll=0.25 s`) reads `/proc/meminfo` `MemAvailable` and uses vLLM's `manager.lock` exclusion protocol: when `MemAvailable < MUSE_KV_RAM_RESERVE_GB` (`12.0 GiB`), it immediately evicts highest-index idle (`ref_cnt == 0`) slabs, drops `manager.lock`, and executes `cudaHostUnregister` + `madvise(MADV_DONTNEED)` (`~10–13 ms/slab`), returning physical pages to Linux immediately even while vLLM is idle.
   - **Three upstream vLLM compatibility fixes included in the same patch:**
     - `DFlashSlidingWindowManager.reachable_block_mask` + `_num_unbacked_leading_blocks`: anchors DFlash-2's `64`-token drafter window at `hit_tokens` (512-aligned) instead of `boundary_tokens`, eliminating an **87.5% (`7/8`) spurious RAM-reload cache miss** when `prompt_tokens % 512 >= 64`.
     - `vllm/config/vllm.py`: excludes local `OffloadingConnector` from `enable_mm_embeds=True` auto-activation (preventing `2.13 GiB` VRAM waste on disabled `video: 0` embeddings) and allows `expandable_segments:True` for `KVCacheAccess.IN_PROCESS` connectors (keeping full `8.09 GiB` / `1.21M` VRAM KV without `--enable-cumem-allocator`).

---

## 3. Complete 4-Way A/B Benchmark: W4A16 vs Stock vs Full W4A4 vs Zero-Repack Hybrid

### 3.1 Quality / Perplexity (`n = 8,188` scored tokens across 4 non-repeating domains: `en_wikitext`, `python_code`, `pl_tech`, `math_json`)

> **Note:** Perplexity (`echo=True, logprobs=5` at `M=2048`) evaluates the **prefill path** (`W4A4` for `w4a4_cal` and `hybrid_cal`). On single/dual-stream **decode (`M <= 32`)**, `hybrid_cal` executes **pure W4A16 (`cos = 1.0000000` vs W4A16)**.

| Mode | Overall PPL | Δ PPL vs W4A16 | `en_wikitext` | `python_code` | `pl_tech` | `math_json` | Top-1 Agree vs W4A16 | KL5 vs W4A16 | Needle (2K–163K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`w4a16`** (Pure W4A16) | **2.7745** | ref (0.00%) | 5.9516 | 2.6965 | 2.8064 | 1.3156 | 100.00% | 0.0000 | 6/6 EXACT |
| **`stock`** (MLP W4A4 + Attn W4A16) | 2.8057 | +1.125% | 6.0048 | 2.7521 | 2.8152 | 1.3292 | 95.58% | 0.0537 | 6/6 EXACT |
| **`hybrid_cal`** (W4A16 `M<=32` + Static W4A4 `M>32`) | **2.8245** | **+1.802%** | 6.0714 | 2.8210 | 2.8209 | **1.3174** | 94.64% | 0.0682 | **6/6 EXACT** |
| **`w4a4_cal`** (Full Static W4A4) | 2.8415 | +2.415% | 6.0478 | 2.8146 | 2.8616 | 1.3383 | 94.64% | 0.0726 | **6/6 EXACT** |

### 3.2 Prefill & Single-Stream Decode Throughput (`MAX_BATCHED_TOKENS=4096`, Uncached)

| Metric | `w4a16` | `stock` | `w4a4_cal` | **`hybrid_cal` (lpt=0)** | **`hybrid_cal` (lpt=256, prod)** |
|---|---:|---:|---:|---:|---:|
| **Decode c=1 AVG (5 domains)** | 236.3 tok/s | 231.5 tok/s | 199.6 tok/s | **238.2 tok/s** | **235.5–254.4 tok/s** |
| **Decode c=1 `en_prose` / `pl_prose`** | 196.3 / 136.0 | 179.1 / 160.4 | 147.6 / 141.3 | 162.2 / 141.2 | 172.9 / 161.7 |
| **Decode c=1 `python_code` / `struct_json`** | 218.3 / 286.7 | 208.0 / 296.0 | 172.4 / 260.3 | 185.9 / **363.1** | 167.1 / 286.3 |
| **Decode c=1 `math_reason`** | 344.4 tok/s | 314.0 tok/s | 276.6 tok/s | 338.7 tok/s | **389.4 tok/s (AL=6.40)** |
| **Decode c=1 Step Latency (ITL P50)** | 16.44 ms | 16.56 ms | 19.39 ms | 16.71 ms | 16.71 ms |
| **Prefill 2.7K** | 4,489 tok/s (0.60s) | 11,106 tok/s (0.24s) | **15,299 tok/s (0.18s)** | 14,720 tok/s (0.18s) | — |
| **Prefill 10.3K** | 4,659 tok/s (2.22s) | 11,602 tok/s (0.89s) | **16,619 tok/s (0.62s)** | 15,470 tok/s (0.67s) | **15,478 tok/s (0.67s)** (**3.32× vs W4A16**) |
| **Prefill 20.5K** | 4,559 tok/s (4.50s) | 11,053 tok/s (1.86s) | **15,792 tok/s (1.30s)** | 14,664 tok/s (1.40s) | — |
| **Prefill 40.9K** | 4,363 tok/s (9.37s) | 10,053 tok/s (4.07s) | **13,878 tok/s (2.95s)** | 13,019 tok/s (3.14s) | **12,910 tok/s (3.17s)** (**2.96× vs W4A16**) |
| **Prefill 81.6K** | 3,993 tok/s (20.4s) | 8,229 tok/s (9.91s) | **10,765 tok/s (7.58s)** | 10,248 tok/s (7.96s) | — |
| **Prefill 162.9K** | 3,414 tok/s (47.7s) | 6,121 tok/s (26.6s) | **7,392 tok/s (22.0s)** | 7,142 tok/s (22.8s) | **7,115 tok/s (22.9s)** (**2.08× vs W4A16**) |
| **Live 325.7K Needle (FP8 KV)** | — | — | — | — | **4,444 tok/s (73.3s), decode 310.2 tok/s, EXACT** |

### 3.3 Uniform Concurrency (`c = 1, 2, 4, 8` × 550-tok unique prompts, 200 out tokens)

| Mode | `c=1` agg / TTFT p99 | `c=2` agg / TTFT p99 | `c=4` agg / TTFT p99 | `c=8` agg / TTFT p99 / ITL p99 |
|---|---|---|---|---|
| `w4a16` | 249.4 / 206.9 ms | 227.0 / 395.4 ms | 348.7 / 763.7 ms | 454.7 / 1,513.8 ms / 417.8 ms |
| `stock` | 210.1 / 95.6 ms | 460.8 / 175.0 ms | 591.0 / 308.8 ms | 782.6 / 585.5 ms / 136.5 ms |
| `w4a4_cal` | 219.6 / **82.9 ms** | 379.8 / **115.1 ms** | **682.7 / 194.3 ms** | **921.6 / 401.7 ms / 87.9 ms** |
| **`hybrid_cal` (`b4096_lpt0`)** | **301.0 / 83.4 ms** | 362.8 / 121.5 ms | 529.9 / 241.9 ms | 884.2 / 432.8 ms / 91.0 ms |
| **`hybrid_cal` (`b2048_lpt512`)** | **307.8 / 84.0 ms** | **471.2 / 130.4 ms** | 456.5 / 232.8 ms | **940.7 / 461.5 ms / 116.5 ms** |
| **`hybrid_cal` (`b4096_lpt256`, prod)** | 229.7 / 84.8 ms | 444.6 / 149.8 ms | 436.9 / 329.4 ms | 806.9 / 500.5 ms / 120.8 ms |

---

## 4. Custom SM120 Attention A/B Benchmark: FlashInfer vs SM120 FP16→FP16 vs SM120 FP8→FP16

### 4.1 Standalone Single Global Layer Microbenchmark (`H_q=32, H_kv=2, D=128, FP8 KV, page_size=64`)

| Workload (`Q × KV`) | FlashInfer (`BF16→FP32`) | **SM120 `fp16` (`FP16→FP16`)** | **SM120 `fp8` (`FP8→FP16`)** |
|---|---:|---:|---:|
| `Q=4096, KV=64K` | 20.90 ms (`203.9 T`) | 13.73 ms (**`310.4 T`**, 1.52×, `cos=0.999996`) | **8.69 ms (`490.2 T`, 2.40×, `cos=0.999468`)** |
| `Q=4096, KV=160K` | 53.19 ms (`204.1 T`) | 33.52 ms (**`323.9 T`**, 1.59×, `cos=0.999996`) | **21.49 ms (`505.2 T`, 2.47×, `cos=0.999445`)** |
| `Q=4096, KV=320K` | 107.18 ms (`203.9 T`) | 71.86 ms (**`304.1 T`**, 1.49×, `cos=0.999996`) | **42.75 ms (`511.2 T`, 2.51×, `cos=0.999402`)** |
| `Q=4096, KV=512K` | 171.92 ms (`203.9 T`) | 117.20 ms (**`299.0 T`**, 1.47×, `cos=0.999996`) | **68.20 ms (`513.9 T`, 2.52×, `cos=0.999455`)** |
| `Q=256, KV=160K` | 3.26 ms (`210.6 T`) | 1.83 ms (**`375.3 T`**, 1.78×, `cos=0.999994`) | **1.31 ms (`525.3 T`, 2.49×, `cos=0.999421`)** |

### 4.2 End-to-End Live vLLM A/B Benchmark (`hybrid_cal`, `lpt=256`, Vision + DFlash-2 + Abliteration + 1M FP8 KV)

| Metric | FlashInfer (`off`) | **SM120 `fp16` (`FP16→FP16`)** | **SM120 `fp8` (`FP8→FP16`, Default)** | Speedup (`fp8` vs FI) |
|---|---:|---:|---:|---:|
| **Overall PPL (`n=8,188`)** | 2.8245 (+1.80% vs W4A16) | 2.8442 (+2.51% vs W4A16) | **2.8216 (+1.70% vs W4A16)** | **-0.10% Δ PPL (zero loss)** |
| **Top-1 Agree / KL5 vs W4A16** | 94.64% / 0.0682 | 94.32% / 0.0663 | **94.79% / 0.0701** | Parity |
| **Prefill 10.3K** | 0.668 s (`15,478 tok/s`) | 0.648 s (`15,952 tok/s`) | **0.638 s (`16,216 tok/s`)** | +4.8% (EXACT) |
| **Prefill 40.9K** | 3.166 s (`12,910 tok/s`) | 2.859 s (`14,298 tok/s`) | **2.710 s (`15,081 tok/s`)** | **+16.8%** (EXACT) |
| **Prefill 162.9K** | 22.90 s (`7,115 tok/s`) | 18.15 s (`8,979 tok/s`, 1.26×) | **14.95 s (`10,902 tok/s`)** | **1.53× (-8.0 s)** (EXACT) |
| **Prefill 325.7K** | 73.21 s (`4,449 tok/s`) | 55.84 s (`5,833 tok/s`, 1.31×) | **41.16 s (`7,914 tok/s`)** | **1.78× (-32.1 s)** (EXACT) |
| **Prefill 509.4K** | 163.96 s (`3,107 tok/s`) | 121.24 s (`4,201 tok/s`, 1.35×) | **84.23 s (`6,047 tok/s`)** | **1.95× (-79.7 s!!)** (EXACT) |
| **1M Context (`1,048K`, projected)** | ~620 s (~1,690 tok/s) | ~440 s (~2,380 tok/s) | **~285 s (~3,680 tok/s)** | **~2.18× (-5.5 min!)** |
| **Needle-in-a-Haystack (10K–509K)** | 5/5 EXACT | **5/5 EXACT** | **5/5 EXACT** | 100% Exact |
| **Decode c=1 AVG / Vision OCR** | 232.5–254.4 tok/s / EXACT | 230.2 tok/s / 389.1 tok/s EXACT | **233.9 tok/s / 393.4 tok/s EXACT** | 0% Decode Δ |
| **Uniform Concurrency `c=8`** | 806.9 tok/s (TTFT p99 500.5 ms) | 745.6 tok/s (TTFT p99 491.2 ms) | **897.7 tok/s (TTFT p99 495.3 ms)** | **+11.3% agg** |
| **Mixed `2×24K bg + 6×P0` TTFT p50/p99** | 519.0 / 543.2 ms (`gap 90.5 ms`) | 504.2 / 519.6 ms (`gap 90.9 ms`) | **500.5 / 526.4 ms (`gap 89.0 ms`)** | **Even lower latency!** |

> **Empirical note on PPL variance:** Both SM120 attention variants (`fp16`: `2.8442`, `fp8`: `2.8216`) match the FlashInfer baseline (`2.8245`) within normal W4A4 prefill measurement noise (`±0.02` PPL) while preserving 100% (`5/5`) exact needle retrieval up to `509,354` tokens and `0%` single-stream decode delta.

---

## 5. SeedInfer-Style Latency (TTFT P50/P99) & Continuous Streaming Optimization

Workload: **2× heavy 30K-token background prefills (`priority=10`) + 6× staggered 550-token interactive probes (`priority=0`)** running concurrently.  
Note: vLLM's `--long-prefill-token-threshold` is **automatically bypassed when only 1 request is active** (`num_eligible_reqs <= 1`), preserving **~100% single-user peak prefill throughput** while preventing long prefills from starving interactive streams under concurrency. (`FLASH_ATTN` is unsupported for FP8 KV on `sm_120`, confirming `FLASHINFER` as optimal.)

| Configuration (`hybrid_cal`) | 10.3K Single Prefill (Δ vs peak) | 162.9K Single Prefill (Δ vs peak) | Mixed Probe **TTFT P50** | Mixed Probe **TTFT P99** | Mixed Probe **Stream tok/s** | Mixed **ITL P99 / Max Gap** |
|---|---:|---:|---:|---:|---:|---:|
| `w4a16` (`b4096, lpt=0`) | 4,659 tok/s | 3,414 tok/s | 7,967.2 ms | 8,328.4 ms | 22.2 tok/s | 959.6 ms |
| `stock` (`b4096, lpt=0`) | 11,602 tok/s | 6,121 tok/s | 2,961.7 ms | 3,165.5 ms | 47.1 tok/s | 417.5 ms |
| `hybrid_cal` (`b4096, lpt=0`) | 15,470 tok/s (0.0%) | 7,142 tok/s (0.0%) | 2,062.4 ms | 2,313.7 ms | 57.9 tok/s | 575.2 ms |
| `b4096_lpt1024` | **15,587 tok/s (+0.8%)** | 7,132 tok/s (-0.1%) | 657.2 ms | 801.1 ms | 37.4 tok/s | 319.4 ms |
| `b4096_lpt512` | 15,491 tok/s (+0.1%) | 7,113 tok/s (-0.4%) | 515.6 ms | 651.4 ms | 40.2 tok/s | 202.6 ms |
| `b2048_lpt512` | 15,024 tok/s (-2.9%) | 6,611 tok/s (-7.4%) | 521.4 ms | 582.4 ms | 47.3 tok/s | 196.3 ms |
| `b1536_lpt384` | 14,443 tok/s (-6.6%) | 6,220 tok/s (-12.9%) | **503.2 ms** | 553.4 ms | 60.9 tok/s | 105.6 ms |
| **`b4096_lpt256` (Selected Production Default)** | **15,478 tok/s (0.0%)** | **7,115 tok/s (-0.4%)** | **519.0 ms** (**15.4× vs W4A16**) | **543.2 ms** (**15.3× vs W4A16**) | **73.8 tok/s** (**#1**) | **90.5 ms** (**10.6× lower vs W4A16**) |

---

## 6. Dynamic Elastic RAM-Only Cold KV Offloading Benchmark (`bench_kv_offload.py`)

Verified end-to-end on the full production stack (`hybrid_cal` + SM120 `fp8` attention + `HND` layout + Vision + `DFlash-2 K=15` + Abliteration + `1,208,255` VRAM FP8 KV + `40 GiB` elastic RAM ceiling, `reserve=12.0 GiB`, `slab=256 MiB`, `poll=0.25 s`). Raw data: `results/kv_offload_bench.json`.

### 6.1 Real VRAM Overflow (`1.70M > 1.21M` VRAM) → PCIe 5.0 RAM Reload + `EXACT` Needle

Four unique `417K–432K`-token documents (`1,697,532` total tokens > `1,208,255` GPU VRAM capacity) were ingested sequentially, forcing `DOC-ALPHA` and `DOC-BETA` (`rem = 511 mod 512`, worst-case DFlash-2 alignment!) completely out of GPU VRAM into dynamic host RAM, then re-queried via multi-turn follow-up prompts:

| Phase / Document | Prompt Tokens | Cached Tokens | TTFT | Effective Prefill Speed | PCIe 5.0 Transfer (`GB` @ `GB/s`) | Dynamic RAM Pinned / `EngineCore` RSS | Needle |
|---|---:|---:|---:|---:|---:|---:|---|
| **Idle Startup** | — | — | — | — | `0 B` in `/dev/shm` | **`0.00 GiB` (`0/162` slabs)** / `3.45 GiB` | — |
| **Cold `DOC-ALPHA`** (`rem=1`) | 416,769 | 0 | 60.24 s | 6,918 tok/s | D2H `2.86 GB` @ **`23.20 GB/s`** | `3.71 GiB` (15 slabs) / `7.17 GiB` | **EXACT** |
| **Cold `DOC-BETA`** (`rem=511`) | 416,767 | 0 | 60.72 s | 6,864 tok/s | D2H `2.85 GB` @ **`23.28 GB/s`** | `6.44 GiB` (26 slabs) / `9.90 GiB` | **EXACT** |
| **Cold `DOC-GAMMA`** | 431,996 | 0 | 64.45 s | 6,703 tok/s | D2H `2.96 GB` @ **`23.36 GB/s`** | `9.16 GiB` (37 slabs) / `12.63 GiB` | **EXACT** |
| **Cold `DOC-DELTA`** | 432,000 | 0 | 64.52 s | 6,696 tok/s | D2H `2.96 GB` @ **`23.32 GB/s`** | `12.13 GiB` (49 slabs) / `15.60 GiB` | **EXACT** |
| **RAM Reload `DOC-ALPHA`** (multi-turn) | 416,814 | **416,768 (99.99%)** | **`0.685 s`** | **`608,102 tok/s` (`87.9×` vs cold!)** | H2D `2.86 GB` in **`146.6 ms` (`19.49 GB/s`)** | `12.13 GiB` / `15.60 GiB` | **EXACT** |
| **RAM Reload `DOC-BETA`** (`rem=511`, multi-turn) | 416,812 | **416,256 (99.87%)** | **`0.804 s`** | **`518,415 tok/s` (`75.5×` vs cold!)** | H2D `2.85 GB` in **`144.4 ms` (`19.76 GB/s`)** | `12.13 GiB` / `15.60 GiB` | **EXACT** (`TITAN-519034-Q`) |

### 6.2 Live OS Memory-Pressure Shrink, Serving Continuity & Regrow (`35.4 GiB` Balloon)

| Stage | Dynamic Pinned RAM | Active / Pinned Slabs | `EngineCore VmRSS` | Linux `MemAvailable` | Delta Swap (During Shrink) | Serving Status |
|---|---:|---:|---:|---:|---:|---|
| **Pre-Pressure (4×420K cached)** | `12.13 GiB` | `48 / 49` (`3,728` chunks) | `15.60 GiB` | `40.87 GiB` | — | Healthy |
| **Balloon crosses `12.0 GiB` reserve (`t=+13.0..15.5s`)** | `12.13 → 6.19 GiB` (**`-5.94 GiB`**) | `48 → 25` slabs | `15.60 → 9.64 GiB` (**`-5.96 GiB`**) | Held **`11.62–12.14 GiB`** | **`+0.0 MiB`** (`3531.6 → 3531.6 MiB`) | Live prompt **`OK` in `0.33 s`** |
| **Post-Pressure Release (`MemAvail=47.28 GiB`)** | `6.44 → 7.18 GiB` (80K doc) | `target` recovered `161/162` | Regrew cleanly | `47.28 GiB` | `0 MiB` | **EXACT** (`PHOENIX-771204-R`) |
| **Zero-Regression Check via `:8006`** | Math `c=1`: **`447.6 tok/s`** (`TTFT 53.9 ms`, `AL=7.31`) | Vision OCR: **`EXACT`** (`TTFT 226.6 ms`) | — | — | — | **0% Regression** |

---

## 7. Production Endpoints & Quick Usage

- **Direct vLLM OpenAI API:** `http://127.0.0.1:8005/v1` (model: `muse-glimmer-1.5-30b-uncensored-nvfp4`)
- **SeedInfer Priority Gateway (recommended for mixed clients):** `http://127.0.0.1:8006/v1` (auto-injects `priority=0` for interactive/short prompts `<= 24K chars`, `priority=5` for medium, `priority=10` for heavy long-context background prompts)
- **Launch / Restart:**
  ```bash
  bash /home/jakub/muse_glimmer_studio/start_muse_glimmer.sh
  # Mode override examples:
  #   MUSE_SM120_ATTN_MODE=fp16 bash /home/jakub/muse_glimmer_studio/start_muse_glimmer.sh  # FP16->FP16 inner attn (cos=0.999996)
  #   MUSE_SM120_ATTN_MODE=off  bash /home/jakub/muse_glimmer_studio/start_muse_glimmer.sh  # Stock FlashInfer attention
  #   MUSE_NVFP4_MODE=w4a4      bash /home/jakub/muse_glimmer_studio/start_muse_glimmer.sh  # Peak 16.6K short prefill / 922 tok/s c=8
  #   MUSE_NVFP4_MODE=w4a16     bash /home/jakub/muse_glimmer_studio/start_muse_glimmer.sh  # Pure W4A16 (PPL 2.7745)
  ```
- **Reproducible Patches & Artifacts:**
  - `patches/muse_glimmer_abliteration.patch`
  - `patches/muse_glimmer_nvfp4_mode.patch`
  - `patches/muse_glimmer_sm120_attn.patch`
  - `patches/muse_glimmer_dynamic_kv_offload.patch`
  - `muse_sm120_ops.cu` / `muse_sm120_attn.cu` / `build_kernels.sh` / `muse_sm120_ops.py`
  - `calibrate_attn_scales.py` → `/mnt/e/models/muse_glimmer_1_5/attn_w4a4_scales.safetensors`
  - `priority_gateway.py`
  - `bench_kv_offload.py` → `results/kv_offload_bench.json`
  - Raw benchmark JSONs in `results/` and `results/sched_sweep/`.
