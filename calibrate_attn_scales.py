#!/usr/bin/env python3
"""Calibrate static ModelOpt NVFP4 input_scale (amax / 2688.0) for Muse-Glimmer 1.5's
156 text attention projections (qkv_proj, output_gate_proj, o_proj across 52 layers).

Eliminates:
  1. CUDA-Graph padding-row corruption in dynamic x.abs().amax() (fixes c=8 AL collapse & 16K padded-chunk bug!)
  2. 156 per-step abs().amax() reduction kernels + scalar math ops!
"""
import json
import os
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["MUSE_NVFP4_MODE"] = "w4a16"
os.environ["MUSE_ABLITERATION_EDIT"] = "/mnt/e/models/muse_glimmer_1_5/abliteration/abliteration_edit.safetensors"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["VLLM_CACHE_ROOT"] = "/mnt/e/cache/vllm_calib"
os.environ["FLASHINFER_WORKSPACE_BASE"] = "/mnt/e/cache/flashinfer"
os.environ["TRITON_CACHE_DIR"] = "/mnt/e/cache/triton"
os.environ["HUMMING_CACHE_DIR"] = "/mnt/e/cache/humming"

import torch
from safetensors.torch import save_file
from vllm import LLM, SamplingParams

MODEL_DIR = "/mnt/e/models/muse_glimmer_1_5/Muse-Glimmer-1.5-30B-NVFP4"
OUT_PATH = "/mnt/e/models/muse_glimmer_1_5/attn_w4a4_scales.safetensors"

# Use diverse calibration samples (NOT identical to test PPL — include fresh EN/PL/Code/Math/Needle!)
CALIB_PROMPTS = [
    "Explain in full mathematical detail how FlashAttention-3 overlaps WGMMA tensor core instructions with TMA asynchronous memory copies on Hopper and Blackwell GPUs, including register allocation, warp specialization, and online softmax rescaling.",
    "Napisz szczegółowy przewodnik inżynierski po polsku dotyczący optymalizacji kwantyzacji NVFP4 (E2M1 z mikro-blokami FP8 E4M3 co 16 wag) w modelach językowych typu Gemma2/MuseGlimmer oraz strojenia schedulera vLLM pod niskie opóźnienia TTFT P99.",
    "Implement a lock-free concurrent ring buffer in C++20 and a matching asyncio priority queue scheduler in Python 3.12 with full type annotations, unit tests, and complexity analysis.",
    "Derive the exact eigenvalues and eigenvectors of a 3x3 tridiagonal Toeplitz matrix, then solve the recurrence relation a_n = 3*a_{n-1} - 2*a_{n-2} + n^2 with a_0 = 1, a_1 = 4 step by step.",
    "\n".join([f"[ROW {i:05d}] bus_id=B{i%16:02d} temp_c={35.2 + (i*17)%40:.1f} volt={1.05 + (i%7)*0.01:.2f} crc={(i*7919)%65535:04x}" for i in range(120)])
    + "\nSummarize the thermal range and bus IDs observed in the telemetry log.",
]

# Also include first 1000 chars of each domain from ppl_corpus? NO — keep calibration strictly out-of-distribution from ppl_corpus so PPL benchmark remains 100% unbiased!


def main():
    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=4096,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.78,
        enforce_eager=True,
        language_model_only=True,
        enable_extensible_kv_cache=False,
        kernel_config={"enable_flashinfer_autotune": False},
    )

    stats: dict[str, dict[str, float]] = {}
    handles = []

    def attach(model):
        for name, mod in model.named_modules():
            if not name.startswith("model.layers."):
                continue
            if not (
                name.endswith(".self_attn.qkv_proj")
                or name.endswith(".self_attn.output_gate_proj")
                or name.endswith(".self_attn.o_proj")
            ):
                continue
            stats[name] = {"amax": 0.0, "samples": 0}

            def _make_hook(k):
                def _hook(_mod, inputs):
                    x = inputs[0]
                    if not isinstance(x, torch.Tensor) or x.numel() == 0:
                        return
                    xf = x.detach().float()
                    # Ignore any non-finite padding if ever present
                    xf = torch.where(torch.isfinite(xf), xf.abs(), torch.zeros_like(xf))
                    cur = float(xf.amax().item())
                    if cur > stats[k]["amax"]:
                        stats[k]["amax"] = cur
                    stats[k]["samples"] += int(x.numel() // x.shape[-1])
                return _hook

            handles.append(mod.register_forward_pre_hook(_make_hook(name)))
        print(f"Attached {len(handles)} calibration hooks on MuseGlimmer attention projections.")

    llm.apply_model(attach)
    # Run BOTH prefill AND 128-token autoregressive decode across all 5 calibration prompts!
    sp = SamplingParams(temperature=0.0, max_tokens=128)
    outs = llm.generate(CALIB_PROMPTS, sp)
    print(f"Calibration generated {sum(len(o.outputs[0].token_ids) for o in outs)} tokens across {len(outs)} prompts.")

    for h in handles:
        h.remove()

    # ModelOpt NVFP4 convention: input_scale = amax / (6.0 * 448.0) = amax / 2688.0
    # Add a small 1.05x headroom so unseen prompts/tokens don't clip the FP8 block scale!
    tensors = {}
    qkv_amaxes, og_amaxes, o_amaxes = [], [], []
    for name, st in sorted(stats.items()):
        amax = max(st["amax"], 1e-6) * 1.05
        input_scale = amax / 2688.0
        tensors[f"{name}.input_scale"] = torch.tensor([input_scale], dtype=torch.float32)
        if name.endswith("qkv_proj"):
            qkv_amaxes.append(st["amax"])
        elif name.endswith("output_gate_proj"):
            og_amaxes.append(st["amax"])
        elif name.endswith("o_proj"):
            o_amaxes.append(st["amax"])

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, OUT_PATH)
    print(f"Saved {len(tensors)} calibrated static NVFP4 attention input scales to {OUT_PATH}")
    print(f"  qkv_proj         amax range: min={min(qkv_amaxes):.3f}, median={sorted(qkv_amaxes)[len(qkv_amaxes)//2]:.3f}, max={max(qkv_amaxes):.3f}")
    print(f"  output_gate_proj amax range: min={min(og_amaxes):.3f}, median={sorted(og_amaxes)[len(og_amaxes)//2]:.3f}, max={max(og_amaxes):.3f}")
    print(f"  o_proj           amax range: min={min(o_amaxes):.3f}, median={sorted(o_amaxes)[len(o_amaxes)//2]:.3f}, max={max(o_amaxes):.3f}")


if __name__ == "__main__":
    main()
