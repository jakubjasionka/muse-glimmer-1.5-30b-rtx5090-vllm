#!/usr/bin/env python3
"""Cold-L2 SM120 microbenchmark of all NVFP4 W4A4 and W4A16 linear kernels on Muse-Glimmer 1.5 shapes."""
import os
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", "/mnt/e/cache/flashinfer")
os.environ.setdefault("TRITON_CACHE_DIR", "/mnt/e/cache/triton")
os.environ.setdefault("HUMMING_CACHE_DIR", "/mnt/e/cache/humming")

import time
import torch
import flashinfer
from vllm._custom_ops import scaled_fp4_quant, cutlass_scaled_fp4_mm
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_fp4_layer_for_marlin,
)
from vllm.model_executor.layers.quantization.utils.humming import prepare_humming_linear
from vllm.utils.b12x import get_b12x_blockscaled, get_b12x_intrinsics

SHAPES = [
    ("gate_up_proj", 6656, 39936),
    ("down_proj", 19968, 6656),
    ("qkv_proj", 6656, 4608),
    ("output_gate", 6656, 4096),
    ("o_proj", 4096, 6656),
    ("qgkv_fused", 6656, 8704),
]
MS = [1, 16, 32, 64, 128, 512, 2048, 4096]


def bench_cold_l2(fn, flush_buf, iters=30, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)  # us
    times.sort()
    return times[len(times) // 2]


def main():
    device = "cuda"
    # 128 MB buffer to flush 96 MB L2 on RTX 5090
    flush_buf = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
    bs = get_b12x_blockscaled()
    intr = get_b12x_intrinsics()

    torch.manual_seed(42)
    for name, K, N in SHAPES:
        print(f"\n================ {name} (K={K}, N={N}, weights={(N*K/2 + N*K/16)/1e6:.2f} MB) ================")
        w_bf16 = torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02
        w_amax = w_bf16.abs().amax().float().clamp(min=1e-12)
        w_gs = (w_amax / (6.0 * 448.0)).reshape(1)
        w_gs_inv = (1.0 / w_gs).reshape(1)

        # Raw linear scale layout for b12x / marlin / humming
        w_q_raw, w_sf_lin = scaled_fp4_quant(w_bf16, w_gs_inv, is_sf_swizzled_layout=False)
        w_sf_swiz = intr.swizzle_block_scale(w_sf_lin)
        w_sf_cutlass = swizzle_blockscale(w_sf_lin)

        # Prepare B12x W4A16 packed weight + plan
        packed_b12x = bs.pack_weight(w_q_raw, w_sf_swiz, recipe="nvfp4", global_scale=w_gs)
        # Prepare Marlin layer
        class DummyLayer(torch.nn.Module):
            pass
        m_layer = DummyLayer()
        m_layer.weight = torch.nn.Parameter(w_q_raw.clone(), requires_grad=False)
        m_layer.weight_scale = torch.nn.Parameter(w_sf_lin.clone(), requires_grad=False)
        m_layer.weight_global_scale = torch.nn.Parameter(w_gs.clone(), requires_grad=False)
        m_layer.input_size_per_partition = K
        m_layer.output_size_per_partition = N
        m_layer.params_dtype = torch.bfloat16
        prepare_fp4_layer_for_marlin(m_layer)

        # Prepare Humming W4A16 layer
        h_layer = DummyLayer()
        h_layer.weight_packed = torch.nn.Parameter(w_q_raw.clone(), requires_grad=False)
        h_layer.weight_scale = torch.nn.Parameter(w_sf_lin.clone(), requires_grad=False)
        h_layer.weight_global_scale = torch.nn.Parameter((1.0 / w_gs).clone(), requires_grad=False)
        h_layer.input_size_per_partition = K
        h_layer.output_size_per_partition = N
        h_layer.output_partition_sizes = [N]
        h_layer.params_dtype = torch.bfloat16
        h_layer.bias = None
        h_quant_cfg = {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "type": "float",
            "num_bits": 4,
            "strategy": "group",
            "group_size": 16,
        }
        try:
            h_fn = prepare_humming_linear(h_layer, h_quant_cfg, input_schema=None, allow_input_schema_fallback=True)
        except Exception as e:
            print(f"  [WARN Humming init]: {e}")
            h_fn = None

        print(f"{'M':>5s} | {'Cutlass W4A4':>13s} | {'FI-Cut W4A4':>13s} | {'B12x W4A4':>13s} | {'B12x W4A16':>13s} | {'Humming A16':>13s} | {'Marlin A16':>13s} | {'Best':>14s}")
        print("-" * 112)
        for M in MS:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
            x_amax = x.abs().amax().float().clamp(min=1e-12)
            x_gs = (x_amax / (6.0 * 448.0)).reshape(1)
            x_gs_inv = (1.0 / x_gs).reshape(1)
            alpha = (w_gs * x_gs).reshape(1)

            iters = 25 if M <= 512 else 12
            res = {}

            def run_cutlass():
                xq, xs = scaled_fp4_quant(x, x_gs_inv, is_sf_swizzled_layout=True)
                return cutlass_scaled_fp4_mm(xq, w_q_raw, xs, w_sf_cutlass, alpha, torch.bfloat16)

            def run_fi_cutlass():
                xq, xs = scaled_fp4_quant(x, x_gs_inv, is_sf_swizzled_layout=True)
                return flashinfer.mm_fp4(xq, w_q_raw.T, xs, w_sf_cutlass.T, alpha, torch.bfloat16, backend="cutlass")

            def run_b12x_w4a4():
                xq, xs = scaled_fp4_quant(x, x_gs_inv, is_sf_swizzled_layout=True)
                return bs.mm_nvfp4(xq, xs, w_q_raw, w_sf_swiz, alpha, out_dtype=torch.bfloat16)

            def run_b12x_w4a16():
                return bs.mm(x, packed_b12x, required_mode="a16")

            def run_humming():
                if h_fn is None:
                    raise RuntimeError("humming unavailable")
                return h_fn(x, skip_bias_add=True)

            def run_marlin():
                return apply_fp4_marlin_linear(
                    input=x,
                    weight=m_layer.weight,
                    weight_scale=m_layer.weight_scale,
                    weight_global_scale=m_layer.weight_global_scale,
                    workspace=None,
                    size_n=N,
                    size_k=K,
                    bias=None,
                )

            for kname, fn in [
                ("Cutlass W4A4", run_cutlass),
                ("FI-Cut W4A4", run_fi_cutlass),
                ("B12x W4A4", run_b12x_w4a4),
                ("B12x W4A16", run_b12x_w4a16),
                ("Humming A16", run_humming),
                ("Marlin A16", run_marlin),
            ]:
                try:
                    res[kname] = bench_cold_l2(fn, flush_buf, iters=iters, warmup=3)
                except Exception as e:
                    res[kname] = float("inf")
                    if M == 16:
                        print(f"  [WARN {kname}]: {str(e)[:120]}")

            best_k = min(res, key=res.get)
            def fmt(v):
                return f"{v:10.1f} us" if v < 1e9 else f"{'ERR':>13s}"
            print(f"{M:5d} | {fmt(res['Cutlass W4A4'])} | {fmt(res['FI-Cut W4A4'])} | {fmt(res['B12x W4A4'])} | {fmt(res['B12x W4A16'])} | {fmt(res['Humming A16'])} | {fmt(res['Marlin A16'])} | {best_k:>14s}", flush=True)


if __name__ == "__main__":
    main()
