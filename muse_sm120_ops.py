"""torch.library custom ops for Muse-Glimmer 1.5 SM120 zero-extra-VRAM optimizations:
  1. muse_ops::fused_ablit_gemma_rmsnorm_add  — 1-pass FP32 abliteration + GemmaRMSNorm + residual add (3.76 us @ M=16)
  2. muse_ops::nvfp4_hybrid_static_mm         — M <= cutoff: zero-repack W4A16 (b12x_a16 for wide N / custom SM120 v4),
                                                M >  cutoff: static-scale CUTLASS W4A4 FP4 Tensor Core GEMM
  3. muse_ops::nvfp4_hybrid_dynamic_mm        — M <= cutoff: zero-repack W4A16 (custom SM120 v4),
                                                M >  cutoff: dynamic-scale CUTLASS W4A4 FP4 Tensor Core GEMM

All ops are opaque to TorchDynamo / Inductor (single dynamic-shape graph, zero guards, 100% CUDA-Graph safe!).
"""
import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch

_THIS_DIR = Path(__file__).resolve().parent
_LIB_PATH = os.environ.get(
    "MUSE_SM120_OPS_SO",
    str(_THIS_DIR / "libmuse_sm120_ops.so"),
)
_ATTN_LIB_PATH = os.environ.get(
    "MUSE_SM120_ATTN_SO",
    str(_THIS_DIR / "libmuse_sm120_attn.so"),
)

_WORKSPACES: dict[int, torch.Tensor] = {}
_ATTN_WORKSPACES: dict[int, torch.Tensor] = {}
_B12X_BS = None
_USE_B12X_GATEUP = os.environ.get("MUSE_HYBRID_B12X_GATEUP", "1").strip().lower() not in ("0", "false", "no")


def get_sm120_attn_variant() -> int:
    """Parse MUSE_SM120_ATTN_MODE: 'off'|'0' -> 0, 'fp16'|'1' -> 1, 'fp8'|'2' -> 2."""
    raw = os.environ.get("MUSE_SM120_ATTN_MODE", "off").strip().lower()
    if raw in ("fp16", "1", "v1"):
        return 1
    if raw in ("fp8", "2", "v2"):
        return 2
    return 0


def get_sm120_attn_min_q() -> int:
    try:
        return int(os.environ.get("MUSE_SM120_ATTN_MIN_Q", "128"))
    except ValueError:
        return 128


@lru_cache(maxsize=1)
def _get_attn_lib():
    lib = ctypes.CDLL(_ATTN_LIB_PATH)
    lib.muse_sm120_paged_prefill_attn.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.muse_sm120_paged_prefill_attn.restype = ctypes.c_int
    return lib


def _get_attn_workspace(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    ws = _ATTN_WORKSPACES.get(idx)
    if ws is None:
        # 144 MiB supports S=4 Split-KV at Q=4096, H_q=32, D=128 (and S=8 at Q<=2048).
        # Lazily allocated ONLY when MUSE_SM120_ATTN_MODE is fp16 or fp8!
        ws = torch.empty(144 * 1024 * 1024, dtype=torch.uint8, device=device)
        _ATTN_WORKSPACES[idx] = ws
    return ws


def muse_sm120_paged_prefill_attn(
    variant: int,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    qo_indptr: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    page_size: int,
    sm_scale: float,
    k_scale: float,
    v_scale: float,
    kv_layout: str = "NHD",
    max_kv_len: int = 0,
    forced_splits: int = 0,
) -> None:
    num_reqs = qo_indptr.numel() - 1
    total_q, num_q_heads, head_dim = q.shape
    if kv_layout == "NHD":
        num_kv_heads = k_cache.shape[2]
        ks_p, ks_t, ks_h = k_cache.stride(0), k_cache.stride(1), k_cache.stride(2)
        vs_p, vs_t, vs_h = v_cache.stride(0), v_cache.stride(1), v_cache.stride(2)
    else:
        num_kv_heads = k_cache.shape[1]
        ks_p, ks_h, ks_t = k_cache.stride(0), k_cache.stride(1), k_cache.stride(2)
        vs_p, vs_h, vs_t = v_cache.stride(0), v_cache.stride(1), v_cache.stride(2)
    ws = _get_attn_workspace(q.device)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    rc = _get_attn_lib().muse_sm120_paged_prefill_attn(
        int(variant),
        q.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        out.data_ptr(),
        qo_indptr.data_ptr(),
        paged_kv_indptr.data_ptr(),
        paged_kv_indices.data_ptr(),
        paged_kv_last_page_len.data_ptr(),
        int(total_q),
        int(num_reqs),
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        int(page_size),
        int(q.stride(0)),
        int(q.stride(1)),
        int(out.stride(0)),
        int(out.stride(1)),
        int(ks_p),
        int(ks_t),
        int(ks_h),
        int(vs_p),
        int(vs_t),
        int(vs_h),
        float(sm_scale),
        float(k_scale),
        float(v_scale),
        ws.data_ptr(),
        int(ws.numel()),
        int(max_kv_len),
        int(forced_splits),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"muse_sm120_paged_prefill_attn failed rc={rc}")


@lru_cache(maxsize=1)
def _get_lib():
    lib = ctypes.CDLL(_LIB_PATH)
    lib.nvfp4_w4a16_sm120_auto.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.nvfp4_w4a16_sm120_auto.restype = ctypes.c_int

    lib.muse_fused_ablit_gemma_rmsnorm_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.muse_fused_ablit_gemma_rmsnorm_add.restype = ctypes.c_int
    return lib


def _get_workspace(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    ws = _WORKSPACES.get(idx)
    if ws is None:
        # 48 MB covers max split_k=16 * M=32 * N=40960 * 4B (~80MB worst case -> allocate 84 MB)
        ws = torch.empty(84 * 1024 * 1024, dtype=torch.uint8, device=device)
        _WORKSPACES[idx] = ws
    return ws


def _get_b12x_bs():
    global _B12X_BS
    if _B12X_BS is None:
        from vllm.utils.b12x import get_b12x_blockscaled
        _B12X_BS = get_b12x_blockscaled()
    return _B12X_BS


def _run_zero_repack_w4a16(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
) -> torch.Tensor:
    M, K = x_2d.shape
    N = weight.shape[0]
    # For wide N >= 16384 (gate_up_proj: 39936 x 6656) and M >= 8, b12x zero-copy A16 is 111.6 us vs 131 us!
    # Note: weight_global_scale in ModelOpt is already multiplier (amax / 2688).
    if _USE_B12X_GATEUP and N >= 16384 and M >= 8 and x_2d.dtype == torch.bfloat16:
        bs = _get_b12x_bs()
        pk = bs.pack_weight(
            weight, weight_scale, recipe="nvfp4", global_scale=weight_global_scale
        )
        return bs.mm(x_2d, pk, required_mode="a16")

    x_c = x_2d.contiguous()
    out = torch.empty((M, N), dtype=x_c.dtype, device=x_c.device)
    ws = _get_workspace(x_c.device)
    stream = torch.cuda.current_stream(x_c.device).cuda_stream
    rc = _get_lib().nvfp4_w4a16_sm120_auto(
        x_c.data_ptr(),
        weight.data_ptr(),
        weight_scale.data_ptr(),
        weight_global_scale.data_ptr(),
        out.data_ptr(),
        ws.data_ptr(),
        M,
        N,
        K,
        stream,
    )
    if rc != 0:
        raise RuntimeError(
            f"nvfp4_w4a16_sm120_auto failed rc={rc} for M={M}, N={N}, K={K}"
        )
    return out


# ---------------------------------------------------------------------------
# Custom Op 1: Fused Abliteration + GemmaRMSNorm + Residual Add
# ---------------------------------------------------------------------------
@torch.library.custom_op("muse_ops::fused_ablit_gemma_rmsnorm_add", mutates_args=())
def fused_ablit_gemma_rmsnorm_add(
    x: torch.Tensor,
    residual: torch.Tensor,
    v: torch.Tensor,
    sv: torch.Tensor,
    w_norm: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.reshape(-1, D).contiguous()
    r_2d = residual.reshape(-1, D).contiguous()
    M = x_2d.shape[0]
    out = torch.empty_like(x_2d)
    if M > 0:
        stream = torch.cuda.current_stream(x_2d.device).cuda_stream
        rc = _get_lib().muse_fused_ablit_gemma_rmsnorm_add(
            x_2d.data_ptr(),
            r_2d.data_ptr(),
            v.data_ptr(),
            sv.data_ptr(),
            w_norm.data_ptr(),
            out.data_ptr(),
            M,
            D,
            float(eps),
            stream,
        )
        if rc != 0:
            raise RuntimeError(
                f"muse_fused_ablit_gemma_rmsnorm_add failed rc={rc} M={M} D={D}"
            )
    return out.view(orig_shape)


@fused_ablit_gemma_rmsnorm_add.register_fake
def _fake_fused_ablit(
    x: torch.Tensor,
    residual: torch.Tensor,
    v: torch.Tensor,
    sv: torch.Tensor,
    w_norm: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(x)


# ---------------------------------------------------------------------------
# Custom Op 2: Hybrid NVFP4 Static-Scale Linear (MLP layers)
#   M <= w4a16_max_m -> Zero-Repack W4A16 (0 MB extra VRAM, exact W4A16 quality!)
#   M >  w4a16_max_m -> Static-scale SM120 CUTLASS W4A4 FP4 Tensor Cores!
# ---------------------------------------------------------------------------
@torch.library.custom_op("muse_ops::nvfp4_hybrid_static_mm", mutates_args=())
def nvfp4_hybrid_static_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    alpha: torch.Tensor,
    output_size: int,
    w4a16_max_m: int,
) -> torch.Tensor:
    from vllm._custom_ops import cutlass_scaled_fp4_mm, scaled_fp4_quant
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        slice_nvfp4_output,
    )

    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])
    M = x_2d.shape[0]
    K_pad = weight.shape[1] * 2

    if M <= w4a16_max_m and M <= 32 and x_2d.shape[1] == K_pad and (K_pad % 128) == 0:
        out = _run_zero_repack_w4a16(x_2d, weight, weight_scale, weight_global_scale)
    else:
        x_q, x_sf = scaled_fp4_quant(
            x_2d,
            input_global_scale_inv,
            is_sf_swizzled_layout=True,
            padded_n=K_pad,
        )
        out = cutlass_scaled_fp4_mm(
            x_q,
            weight,
            x_sf,
            weight_scale,
            alpha,
            x_2d.dtype,
        )
    out = slice_nvfp4_output(out, output_size)
    return out.view(*orig_shape[:-1], output_size)


@nvfp4_hybrid_static_mm.register_fake
def _fake_hybrid_static_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    alpha: torch.Tensor,
    output_size: int,
    w4a16_max_m: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], output_size))


# ---------------------------------------------------------------------------
# Custom Op 3: Hybrid NVFP4 Dynamic-Scale Linear (Attention layers)
#   M <= w4a16_max_m -> Zero-Repack W4A16 (0 MB extra VRAM, exact W4A16 quality!)
#   M >  w4a16_max_m -> Dynamic amax/2688 SM120 CUTLASS W4A4 FP4 Tensor Cores!
# ---------------------------------------------------------------------------
@torch.library.custom_op("muse_ops::nvfp4_hybrid_dynamic_mm", mutates_args=())
def nvfp4_hybrid_dynamic_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    output_size: int,
    w4a16_max_m: int,
) -> torch.Tensor:
    from vllm._custom_ops import cutlass_scaled_fp4_mm, scaled_fp4_quant
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        slice_nvfp4_output,
    )

    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])
    M = x_2d.shape[0]
    K_pad = weight.shape[1] * 2

    if M <= w4a16_max_m and M <= 32 and x_2d.shape[1] == K_pad and (K_pad % 128) == 0:
        out = _run_zero_repack_w4a16(x_2d, weight, weight_scale, weight_global_scale)
    else:
        xf = x_2d.float()
        x_amax = torch.where(torch.isfinite(xf), xf.abs(), torch.zeros_like(xf)).amax().clamp(min=1e-12)
        x_gs = (x_amax * (1.0 / 2688.0)).reshape(1)
        x_gs_inv = (2688.0 / x_amax).reshape(1)
        alpha = (weight_global_scale * x_gs).reshape(1)
        x_q, x_sf = scaled_fp4_quant(
            x_2d,
            x_gs_inv,
            is_sf_swizzled_layout=True,
            padded_n=K_pad,
        )
        out = cutlass_scaled_fp4_mm(
            x_q,
            weight,
            x_sf,
            weight_scale,
            alpha,
            x_2d.dtype,
        )
    out = slice_nvfp4_output(out, output_size)
    return out.view(*orig_shape[:-1], output_size)


@nvfp4_hybrid_dynamic_mm.register_fake
def _fake_hybrid_dynamic_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    output_size: int,
    w4a16_max_m: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], output_size))
