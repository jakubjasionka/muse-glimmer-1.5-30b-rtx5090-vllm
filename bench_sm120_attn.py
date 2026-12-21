#!/usr/bin/env python3
"""Accuracy + TFLOPs benchmark: FlashInfer vs custom SM120 FP16->FP16 & FP8->FP16 paged causal prefill attention (v5 + Split-KV)."""
import ctypes
import math
import torch
import flashinfer

LIB_PATH = "/home/jakub/muse_glimmer_studio/libmuse_sm120_attn.so"
lib = ctypes.CDLL(LIB_PATH)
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

ATTN_WS = torch.empty(144 * 1024 * 1024, dtype=torch.uint8, device="cuda")


def run_muse_attn(
    variant: int,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    page_size: int,
    sm_scale: float,
    k_scale: float,
    v_scale: float,
    max_kv_len: int = 0,
    forced_splits: int = 0,
    kv_layout: str = "NHD",
):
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
    stream = torch.cuda.current_stream().cuda_stream
    rc = lib.muse_sm120_paged_prefill_attn(
        variant,
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), out.data_ptr(),
        qo_indptr.data_ptr(), kv_indptr.data_ptr(), kv_indices.data_ptr(), kv_last_page_len.data_ptr(),
        total_q, num_reqs, num_q_heads, num_kv_heads, head_dim, page_size,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        ks_p, ks_t, ks_h, vs_p, vs_t, vs_h,
        float(sm_scale), float(k_scale), float(v_scale),
        ATTN_WS.data_ptr(), ATTN_WS.numel(), int(max_kv_len), int(forced_splits),
        stream,
    )
    assert rc == 0, f"muse_sm120_paged_prefill_attn failed rc={rc}"


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def metrics(ref: torch.Tensor, got: torch.Tensor):
    r = ref.float().reshape(-1)
    g = got.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(r, g, dim=0).item()
    diff = (r - g).abs()
    max_err = diff.max().item()
    rel_l2 = (diff.norm() / r.norm().clamp(min=1e-12)).item()
    nan_cnt = (~torch.isfinite(g)).sum().item()
    return cos, max_err, rel_l2, nan_cnt


def test_correctness():
    print("=== 1. Correctness vs FlashInfer (both S=1 and Split-KV S=4) ===")
    torch.manual_seed(42)
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    H_q, H_kv, D = 32, 2, 128
    sm_scale = 1.0 / math.sqrt(D)

    cases = [
        ("single_full_4K_NHD_p64_S1",     [4096], [4096],  64, "NHD", 1.0,  1.0,  True,  1),
        ("single_full_4K_NHD_p64_S4",     [4096], [4096],  64, "NHD", 1.0,  1.0,  True,  4),
        ("chunked_q4096_kv16384_p64_S4",  [4096], [16384], 64, "NHD", 1.15, 0.85, True,  4),
        ("unaligned_q777_kv5003_p64_S4",  [777],  [5003],  64, "NHD", 0.75, 1.35, True,  4),
        ("HND_p128_q1024_kv8192_S3",      [1024], [8192], 128, "HND", 1.25, 0.90, True,  3),
        ("ragged_B3_NHD_p64_S4",          [130, 513, 255], [130, 4099, 1000], 64, "NHD", 0.92, 1.11, True, 4),
    ]

    for name, q_lens, kv_lens, ps, layout, ks, vs, use_qknorm, fs in cases:
        total_q = sum(q_lens)
        num_pages_per_req = [(k + ps - 1) // ps for k in kv_lens]
        total_pages = sum(num_pages_per_req)

        q = torch.randn(total_q, H_q, D, device="cuda", dtype=torch.bfloat16)
        if use_qknorm:
            q = rms_norm(q)

        if layout == "NHD":
            raw_kv = torch.randn(total_pages, ps, H_kv, 2 * D, device="cuda", dtype=torch.bfloat16)
            if use_qknorm:
                raw_kv[..., :D] = rms_norm(raw_kv[..., :D])
            raw_kv_fp8 = raw_kv.clamp(-400, 400).to(torch.float8_e4m3fn)
            k_cache = raw_kv_fp8[..., :D]
            v_cache = raw_kv_fp8[..., D:]
        else:
            raw_kv = torch.randn(total_pages, H_kv, ps, 2 * D, device="cuda", dtype=torch.bfloat16)
            if use_qknorm:
                raw_kv[..., :D] = rms_norm(raw_kv[..., :D])
            raw_kv_fp8 = raw_kv.clamp(-400, 400).to(torch.float8_e4m3fn)
            k_cache = raw_kv_fp8[..., :D]
            v_cache = raw_kv_fp8[..., D:]

        qo_indptr_cpu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int32)
        kv_indptr_cpu = torch.tensor([0] + list(torch.tensor(num_pages_per_req).cumsum(0).tolist()), dtype=torch.int32)
        perm = torch.randperm(total_pages, dtype=torch.int32)
        kv_last_cpu = torch.tensor([(k - 1) % ps + 1 for k in kv_lens], dtype=torch.int32)

        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, layout)
        wrapper.plan(
            qo_indptr_cpu, kv_indptr_cpu, perm, kv_last_cpu,
            H_q, H_kv, D, ps, causal=True,
            q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn,
            sm_scale=sm_scale,
        )
        out_ref = wrapper.run(
            q, (k_cache.contiguous(), v_cache.contiguous()),
            q_scale=1.0, k_scale=ks, v_scale=vs,
        )

        qo_gpu, kv_ind_gpu, kv_idx_gpu, kv_last_gpu = qo_indptr_cpu.cuda(), kv_indptr_cpu.cuda(), perm.cuda(), kv_last_cpu.cuda()

        for v_id, v_name in [(1, "FP16->FP16"), (2, "FP8->FP16 ")]:
            out = torch.empty_like(q)
            run_muse_attn(
                v_id, q, k_cache, v_cache, out,
                qo_gpu, kv_ind_gpu, kv_idx_gpu, kv_last_gpu,
                ps, sm_scale, ks, vs, max_kv_len=max(kv_lens), forced_splits=fs, kv_layout=layout,
            )
            torch.cuda.synchronize()
            cos, max_e, rel_l2, nans = metrics(out_ref, out)
            print(f"  [{name:30s}] {v_name}: cos={cos:.6f}  rel_L2={rel_l2:.5f}  max_err={max_e:.4f}  nan={nans}")


def bench_tflops():
    print("\n=== 2. Throughput Benchmark (1 Global Layer: H_q=32, H_kv=2, D=128, FP8 KV, p=64) ===")
    torch.manual_seed(0)
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    H_q, H_kv, D, ps = 32, 2, 128, 64
    sm_scale = 1.0 / math.sqrt(D)

    def measure(fn, warmup=3, iters=8):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    for Q_LEN, kv_list in [(4096, [65536, 163840, 327680, 524288]), (256, [163840])]:
        print(f"--- Q_LEN={Q_LEN} ---")
        q = rms_norm(torch.randn(Q_LEN, H_q, D, device="cuda", dtype=torch.bfloat16))
        for kv_len in kv_list:
            num_pages = kv_len // ps
            k_cache = torch.empty(num_pages, ps, H_kv, D, device="cuda", dtype=torch.float8_e4m3fn)
            v_cache = torch.empty(num_pages, ps, H_kv, D, device="cuda", dtype=torch.float8_e4m3fn)
            chunk = 1024
            for p0 in range(0, num_pages, chunk):
                p1 = min(num_pages, p0 + chunk)
                k_cache[p0:p1].copy_(rms_norm(torch.randn(p1 - p0, ps, H_kv, D, device="cuda", dtype=torch.bfloat16)).to(torch.float8_e4m3fn))
                v_cache[p0:p1].copy_(torch.randn(p1 - p0, ps, H_kv, D, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn))

            qo_cpu = torch.tensor([0, Q_LEN], dtype=torch.int32)
            kvi_cpu = torch.tensor([0, num_pages], dtype=torch.int32)
            idx_cpu = torch.arange(num_pages, dtype=torch.int32)
            last_cpu = torch.tensor([ps], dtype=torch.int32)

            wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
            wrapper.plan(
                qo_cpu, kvi_cpu, idx_cpu, last_cpu,
                H_q, H_kv, D, ps, causal=True,
                q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn,
                sm_scale=sm_scale,
            )
            qo_gpu, kvi_gpu, idx_gpu, last_gpu = qo_cpu.cuda(), kvi_cpu.cuda(), idx_cpu.cuda(), last_cpu.cuda()
            out_fi = torch.empty_like(q)
            out_v1 = torch.empty_like(q)
            out_v2 = torch.empty_like(q)

            avg_kv = kv_len - Q_LEN / 2.0
            flops = 4.0 * H_q * Q_LEN * avg_kv * D

            t_fi = measure(lambda: wrapper.run(q, (k_cache, v_cache), q_scale=1.0, k_scale=1.0, v_scale=1.0, out=out_fi))
            t_v1 = measure(lambda: run_muse_attn(1, q, k_cache, v_cache, out_v1, qo_gpu, kvi_gpu, idx_gpu, last_gpu, ps, sm_scale, 1.0, 1.0, max_kv_len=kv_len))
            t_v2 = measure(lambda: run_muse_attn(2, q, k_cache, v_cache, out_v2, qo_gpu, kvi_gpu, idx_gpu, last_gpu, ps, sm_scale, 1.0, 1.0, max_kv_len=kv_len))

            cos1, _, _, n1 = metrics(out_fi, out_v1)
            cos2, _, _, n2 = metrics(out_fi, out_v2)
            tf_fi = flops / (t_fi * 1e9)
            tf_v1 = flops / (t_v1 * 1e9)
            tf_v2 = flops / (t_v2 * 1e9)
            print(
                f"  KV={kv_len//1024:3d}K | "
                f"FI: {t_fi:6.2f}ms ({tf_fi:5.1f}T) | "
                f"V1-FP16: {t_v1:6.2f}ms ({tf_v1:5.1f}T, {t_fi/t_v1:.2f}x, cos={cos1:.6f}) | "
                f"V2-FP8: {t_v2:6.2f}ms ({tf_v2:5.1f}T, {t_fi/t_v2:.2f}x, cos={cos2:.6f})"
            )
            del k_cache, v_cache
            torch.cuda.empty_cache()


if __name__ == "__main__":
    test_correctness()
    bench_tflops()
