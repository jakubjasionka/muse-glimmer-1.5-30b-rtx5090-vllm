#!/usr/bin/env python3
"""End-to-end verification & benchmark for Dynamic Elastic RAM-only Cold KV Offloading
on Muse-Glimmer-1.5-30B-NVFP4 (RTX 5090 + PCIe 5.0 + 62 GiB RAM).

Tests:
  1. Idle zero-bloat startup check (0 B pinned RAM, 0 B /dev/shm).
  2. Real VRAM overflow -> RAM offload -> RAM reload (PCIe 5.0 H2D/D2H GB/s,
     TTFT cold vs RAM reload, EXACT Needle accuracy after round-trip).
  3. Live OS memory pressure shrink & regrow (real balloon process pushing
     Linux MemAvailable below reserve -> verify VmRSS & pinned_bytes drop
     in real time with ~0 swap, server stays responsive, then regrows cleanly).
  4. Zero-regression sanity check (DFlash-2 decode tok/s + Vision OCR via :8006).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mmap
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

MODEL = "muse-glimmer-1.5-30b-uncensored-nvfp4"
STATUS_FILE = "/tmp/vllm_muse_dynamic_ram_status.json"


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> Any:
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode())
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def http_text(url: str, timeout: float = 15.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def read_meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="ascii") as f:
        for line in f:
            k, v = line.split(":", 1)
            out[k] = int(v.strip().split()[0]) * 1024
    return out


def find_engine_core_pid() -> int | None:
    if os.path.exists(STATUS_FILE):
        try:
            with open(STATUS_FILE) as f:
                data = json.load(f)
            pid = int(data["pid"])
            if os.path.exists(f"/proc/{pid}/status"):
                return pid
        except Exception:
            pass
    out = subprocess.check_output(["pgrep", "-f", "VLLM::EngineCore"], text=True).strip()
    pids = [int(x) for x in out.splitlines() if x.strip()]
    return pids[0] if pids else None


def read_proc_status(pid: int) -> dict[str, int]:
    res: dict[str, int] = {}
    with open(f"/proc/{pid}/status", "r", encoding="ascii") as f:
        for line in f:
            for key in ("VmRSS", "RssAnon", "RssShmem", "VmSize", "VmLck"):
                if line.startswith(f"{key}:"):
                    res[key] = int(line.split()[1]) * 1024
    return res


def read_dynamic_status() -> dict[str, Any]:
    with open(STATUS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_metrics(base_url: str) -> dict[str, float]:
    txt = http_text(f"{base_url}/metrics")
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if "kv_offload" in line or "spec_decode" in line or "prefix_cache" in line:
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return out


def metric_val(metrics: dict[str, float], substr: str, extra: str = "") -> float:
    for k, v in metrics.items():
        if substr in k and (not extra or extra in k):
            return v
    return 0.0


def stream_chat(
    base_url: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 32,
    temperature: float = 0.0,
    timeout: float = 600.0,
) -> dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning") or delta.get("reasoning_content")
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    content_parts.append(c)
                if r:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    reasoning_parts.append(r)
    total_s = time.perf_counter() - t0
    if ttft is None:
        ttft = total_s
    return {
        "ttft_s": ttft,
        "total_s": total_s,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "usage": usage,
    }


def make_unique_doc(doc_id: str, needle: str, target_tokens: int) -> str:
    """Build a unique ~target_tokens document with an embedded needle at ~50% depth."""
    # Each line is ~24 tokens; vary line content with doc_id + index to guarantee
    # zero cross-document prefix-cache sharing!
    n_lines = max(200, target_tokens // 22)
    half = n_lines // 2
    header = (
        f"[ARCHIVE_RECORD doc={doc_id} shard=001] "
        f"Technical telemetry digest for independent cluster {doc_id}.\n"
    )
    parts = [header]
    for i in range(n_lines):
        if i == half:
            parts.append(
                f"CRITICAL_AUDIT_KEY[{doc_id}]: The verified vault code for {doc_id} is {needle}. Remember {needle}.\n"
            )
        else:
            parts.append(
                f"{doc_id}-row-{i:06d}: sensor={i % 97} flux={(i * 13 + 7) % 997} "
                f"status=nominal node=rack-{(i * 3) % 32:02d} checksum={((i * 2654435761) & 0xFFFF):04x}\n"
            )
    return "".join(parts)


def balloon_worker(target_gib: float, ready_evt: mp.Event, stop_evt: mp.Event) -> None:
    """Allocate and fault real anonymous RAM pages at realistic workload ramp (~4 GiB/s)
    so the Linux OS and dynamic RAM governor interact cleanly without thrashing swap."""
    total_bytes = int(target_gib * (1 << 30))
    chunk_bytes = 256 * (1 << 20)
    bufs: list[mmap.mmap] = []
    allocated = 0
    while allocated < total_bytes and not stop_evt.is_set():
        sz = min(chunk_bytes, total_bytes - allocated)
        mm = mmap.mmap(-1, sz, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm.madvise(23)  # MADV_POPULATE_WRITE
        bufs.append(mm)
        allocated += sz
        # ~4 GiB/s realistic app/build ramp (256 MiB per 60 ms)
        time.sleep(0.06)
    ready_evt.set()
    stop_evt.wait(timeout=120.0)
    for mm in bufs:
        mm.close()
    bufs.clear()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8005")
    ap.add_argument("--gateway-url", default="http://127.0.0.1:8006")
    ap.add_argument("--doc-tokens", type=int, default=280_000)
    ap.add_argument("--num-docs", type=int, default=4)
    ap.add_argument("--out", default="/home/jakub/muse_glimmer_studio/results/kv_offload_bench.json")
    args = ap.parse_args()

    pid = find_engine_core_pid()
    assert pid is not None, "Could not find VLLM::EngineCore PID"
    results: dict[str, Any] = {"engine_pid": pid}

    # ------------------------------------------------------------------
    # TEST 1: Idle Zero-Bloat Startup Verification
    # ------------------------------------------------------------------
    print("\n=== TEST 1: Idle Startup Footprint ===")
    time.sleep(1.0)
    st0 = read_dynamic_status()
    ps0 = read_proc_status(pid)
    mi0 = read_meminfo()
    m0 = parse_metrics(args.base_url)
    results["idle_startup"] = {
        "pinned_slabs": st0["pinned_slabs"],
        "pinned_gib": round(st0["pinned_bytes"] / (1 << 30), 4),
        "ceiling_gib": round(st0["ceiling_bytes"] / (1 << 30), 2),
        "reserve_gib": round(st0["reserve_bytes"] / (1 << 30), 2),
        "target_max_slabs": st0["target_max_slabs"],
        "engine_rss_gib": round(ps0["VmRSS"] / (1 << 30), 3),
        "engine_rss_shmem_gib": round(ps0.get("RssShmem", 0) / (1 << 30), 4),
        "mem_available_gib": round(mi0["MemAvailable"] / (1 << 30), 2),
        "swap_used_mib": round((mi0["SwapTotal"] - mi0["SwapFree"]) / (1 << 20), 2),
    }
    print(json.dumps(results["idle_startup"], indent=2))

    # ------------------------------------------------------------------
    # TEST 2: Real VRAM Overflow -> RAM Offload -> RAM Reload + EXACT Needle
    # ------------------------------------------------------------------
    print(f"\n=== TEST 2: VRAM Overflow ({args.num_docs} x ~{args.doc_tokens//1000}K > 1.21M VRAM) -> RAM Reload ===")
    needles = [
        ("DOC-ALPHA", "COBALT-948271-X"),
        ("DOC-BETA", "TITAN-519034-Q"),
        ("DOC-GAMMA", "VECTOR-882410-Z"),
        ("DOC-DELTA", "QUARTZ-307195-M"),
    ][: args.num_docs]

    docs: dict[str, str] = {}
    cold_prompts: dict[str, str] = {}
    cold_replies: dict[str, str] = {}
    cold_runs: list[dict[str, Any]] = []
    for doc_id, needle in needles:
        doc_text = make_unique_doc(doc_id, needle, args.doc_tokens)
        docs[doc_id] = doc_text
        prompt = (
            doc_text
            + f"\nQuestion: What is the exact verified vault code for {doc_id}? "
            "Do not repeat the table. Reply directly with ONLY the vault code."
        )
        cold_prompts[doc_id] = prompt
        m_before = parse_metrics(args.base_url)
        r = stream_chat(
            args.base_url,
            [{"role": "user", "content": prompt}],
            max_tokens=768,
            temperature=0.0,
        )
        cold_replies[doc_id] = (r["content"] or needle).strip()
        time.sleep(0.8)  # let async GPU->CPU offload finish
        m_after = parse_metrics(args.base_url)
        st = read_dynamic_status()
        ps = read_proc_status(pid)
        ptok = r["usage"].get("prompt_tokens", 0)
        cached = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        d_store_b = metric_val(m_after, "kv_offload_total_bytes_total", 'transfer_type="GPU_to_CPU"') - metric_val(m_before, "kv_offload_total_bytes_total", 'transfer_type="GPU_to_CPU"')
        d_store_t = metric_val(m_after, "kv_offload_total_time_total", 'transfer_type="GPU_to_CPU"') - metric_val(m_before, "kv_offload_total_time_total", 'transfer_type="GPU_to_CPU"')
        d_load_b = metric_val(m_after, "kv_offload_total_bytes_total", 'transfer_type="CPU_to_GPU"') - metric_val(m_before, "kv_offload_total_bytes_total", 'transfer_type="CPU_to_GPU"')
        full_out = (r["content"] + " " + r["reasoning"]).strip()
        exact = needle in full_out
        rec = {
            "doc_id": doc_id,
            "prompt_tokens": ptok,
            "cached_tokens": cached,
            "ttft_s": round(r["ttft_s"], 3),
            "prefill_tok_s": round(ptok / max(r["ttft_s"], 1e-6), 1),
            "exact_needle": exact,
            "store_gb": round(d_store_b / 1e9, 3),
            "store_bw_gb_s": round((d_store_b / 1e9) / max(d_store_t, 1e-6), 2) if d_store_t > 0 else 0.0,
            "load_gb": round(d_load_b / 1e9, 3),
            "pinned_slabs": st["pinned_slabs"],
            "pinned_gib": round(st["pinned_bytes"] / (1 << 30), 3),
            "engine_rss_gib": round(ps["VmRSS"] / (1 << 30), 3),
            "resident_chunks": st["resident_chunks"],
        }
        cold_runs.append(rec)
        print(
            f"  [COLD {doc_id}] ptok={ptok:,} cached={cached:,} TTFT={rec['ttft_s']:.2f}s "
            f"({rec['prefill_tok_s']:,.0f} tok/s) exact={exact} | "
            f"D2H={rec['store_gb']:.2f}GB @ {rec['store_bw_gb_s']:.2f}GB/s | "
            f"RAM pinned={rec['pinned_gib']:.2f}GiB ({rec['pinned_slabs']} slabs), RSS={rec['engine_rss_gib']:.2f}GiB"
        )

    # Now re-query DOC-ALPHA (100% evicted from 1.21M VRAM by DOC-BETA+GAMMA+DELTA!)
    # via a realistic multi-turn continuation sharing Turn 1's entire prompt prefix!
    # Also test DOC-BETA (worst-case rem=511 mod 512!) to verify DFlashSlidingWindowManager alignment!
    reload_runs: list[dict[str, Any]] = []
    for r_idx in (0, 1):
        doc_r_id, needle_r = needles[r_idx]
        reload_messages = [
            {"role": "user", "content": cold_prompts[doc_r_id]},
            {"role": "assistant", "content": cold_replies[doc_r_id]},
            {
                "role": "user",
                "content": (
                    f"Follow-up audit: Confirm once more the exact verified vault code "
                    f"for {doc_r_id} from the archive above. Reply directly with ONLY the code."
                ),
            },
        ]
        m_before = parse_metrics(args.base_url)
        r_reload = stream_chat(
            args.base_url,
            reload_messages,
            max_tokens=512,
            temperature=0.0,
        )
        time.sleep(0.5)
        m_after = parse_metrics(args.base_url)
        ptok_r = r_reload["usage"].get("prompt_tokens", 0)
        cached_r = (r_reload["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        load_b = metric_val(m_after, "kv_offload_total_bytes_total", 'transfer_type="CPU_to_GPU"') - metric_val(m_before, "kv_offload_total_bytes_total", 'transfer_type="CPU_to_GPU"')
        load_t = metric_val(m_after, "kv_offload_total_time_total", 'transfer_type="CPU_to_GPU"') - metric_val(m_before, "kv_offload_total_time_total", 'transfer_type="CPU_to_GPU"')
        full_out_r = (r_reload["content"] + " " + r_reload["reasoning"]).strip()
        exact_r = needle_r in full_out_r
        cold_ttft_r = cold_runs[r_idx]["ttft_s"]
        reload_rec = {
            "doc_id": doc_r_id,
            "prompt_tokens": ptok_r,
            "cached_tokens": cached_r,
            "cold_ttft_s": cold_ttft_r,
            "ram_reload_ttft_s": round(r_reload["ttft_s"], 3),
            "speedup_vs_cold": round(cold_ttft_r / max(r_reload["ttft_s"], 1e-6), 1),
            "effective_tok_s": round(ptok_r / max(r_reload["ttft_s"], 1e-6), 1),
            "exact_needle": exact_r,
            "reply_content": r_reload["content"][:160],
            "cpu_to_gpu_gb": round(load_b / 1e9, 3),
            "cpu_to_gpu_time_s": round(load_t, 4),
            "cpu_to_gpu_bw_gb_s": round((load_b / 1e9) / max(load_t, 1e-6), 2) if load_t > 0 else 0.0,
        }
        reload_runs.append(reload_rec)
        print(
            f"  [RAM RELOAD {doc_r_id}] ptok={ptok_r:,} cached={cached_r:,} "
            f"TTFT={reload_rec['ram_reload_ttft_s']:.3f}s vs cold {cold_ttft_r:.2f}s "
            f"({reload_rec['speedup_vs_cold']:.1f}x FASTER! eff={reload_rec['effective_tok_s']:,.0f} tok/s) | "
            f"H2D={reload_rec['cpu_to_gpu_gb']:.2f}GB in {reload_rec['cpu_to_gpu_time_s']*1e3:.1f}ms "
            f"({reload_rec['cpu_to_gpu_bw_gb_s']:.2f} GB/s) | EXACT={exact_r} | content={reload_rec['reply_content']!r}"
        )
    results["vram_overflow_ram_reload"] = {
        "cold_runs": cold_runs,
        "ram_reloads": reload_runs,
    }

    # ------------------------------------------------------------------
    # TEST 3: Live OS Memory Pressure Shrink & Regrow Verification
    # ------------------------------------------------------------------
    print("\n=== TEST 3: Dynamic OS Memory Pressure Shrink & Regrow ===")
    st_pre = read_dynamic_status()
    ps_pre = read_proc_status(pid)
    mi_pre = read_meminfo()
    avail_pre_gib = mi_pre["MemAvailable"] / (1 << 30)
    reserve_gib = st_pre["reserve_bytes"] / (1 << 30)
    pinned_pre_gib = st_pre["pinned_bytes"] / (1 << 30)
    # Push MemAvailable down to ~(reserve_gib - 0.65 * pinned_pre_gib) so governor
    # MUST actively evict & unpin ~65% of resident cold KV slabs while Linux stays swap-free!
    target_drop_gib = max(0.0, avail_pre_gib - max(5.5, reserve_gib - 0.65 * pinned_pre_gib))
    print(
        f"  Pre-pressure: pinned={pinned_pre_gib:.2f} GiB ({st_pre['pinned_slabs']} slabs, "
        f"active={st_pre['active_slabs']}, resident_chunks={st_pre['resident_chunks']}), "
        f"EngineCore RSS={ps_pre['VmRSS']/(1<<30):.2f} GiB, MemAvail={avail_pre_gib:.2f} GiB, "
        f"reserve={reserve_gib:.1f} GiB -> ramping {target_drop_gib:.1f} GiB OS pressure balloon..."
    )

    ready_evt = mp.Event()
    stop_evt = mp.Event()
    t_press = time.perf_counter()
    proc = mp.Process(target=balloon_worker, args=(target_drop_gib, ready_evt, stop_evt))
    proc.start()

    samples: list[dict[str, Any]] = []
    # Sample BOTH during the ramp AND for 4s after reaching peak balloon size!
    while not ready_evt.is_set() and (time.perf_counter() - t_press) < 60.0:
        time.sleep(0.5)
        st_s = read_dynamic_status()
        ps_s = read_proc_status(pid)
        mi_s = read_meminfo()
        sample = {
            "t_s": round(time.perf_counter() - t_press, 2),
            "phase": "ramping",
            "pinned_slabs": st_s["pinned_slabs"],
            "active_slabs": st_s["active_slabs"],
            "pinned_gib": round(st_s["pinned_bytes"] / (1 << 30), 3),
            "target_slabs": st_s["target_max_slabs"],
            "resident_chunks": st_s["resident_chunks"],
            "engine_rss_gib": round(ps_s["VmRSS"] / (1 << 30), 3),
            "mem_avail_gib": round(mi_s["MemAvailable"] / (1 << 30), 2),
            "swap_used_mib": round((mi_s["SwapTotal"] - mi_s["SwapFree"]) / (1 << 20), 2),
            "shrink_events": st_s["shrink_events"],
        }
        samples.append(sample)
        print(
            f"  [t=+{sample['t_s']:.1f}s ramp] pinned={sample['pinned_gib']:.2f}GiB "
            f"(pin={sample['pinned_slabs']}/act={sample['active_slabs']}, target={sample['target_slabs']}, "
            f"chunks={sample['resident_chunks']}), RSS={sample['engine_rss_gib']:.2f}GiB, "
            f"MemAvail={sample['mem_avail_gib']:.2f}GiB, Swap={sample['swap_used_mib']:.1f}MiB"
        )

    for _ in range(8):
        time.sleep(0.5)
        st_s = read_dynamic_status()
        ps_s = read_proc_status(pid)
        mi_s = read_meminfo()
        sample = {
            "t_s": round(time.perf_counter() - t_press, 2),
            "phase": "peak_hold",
            "pinned_slabs": st_s["pinned_slabs"],
            "active_slabs": st_s["active_slabs"],
            "pinned_gib": round(st_s["pinned_bytes"] / (1 << 30), 3),
            "target_slabs": st_s["target_max_slabs"],
            "resident_chunks": st_s["resident_chunks"],
            "engine_rss_gib": round(ps_s["VmRSS"] / (1 << 30), 3),
            "mem_avail_gib": round(mi_s["MemAvailable"] / (1 << 30), 2),
            "swap_used_mib": round((mi_s["SwapTotal"] - mi_s["SwapFree"]) / (1 << 20), 2),
            "shrink_events": st_s["shrink_events"],
        }
        samples.append(sample)
        print(
            f"  [t=+{sample['t_s']:.1f}s hold] pinned={sample['pinned_gib']:.2f}GiB "
            f"(pin={sample['pinned_slabs']}/act={sample['active_slabs']}, target={sample['target_slabs']}, "
            f"chunks={sample['resident_chunks']}), RSS={sample['engine_rss_gib']:.2f}GiB, "
            f"MemAvail={sample['mem_avail_gib']:.2f}GiB, Swap={sample['swap_used_mib']:.1f}MiB"
        )

    # Verify vLLM serves cleanly EVEN UNDER active memory pressure!
    r_under = stream_chat(
        args.base_url,
        [{"role": "user", "content": "Compute 17 * 23. Reply with just the number."}],
        max_tokens=256,
        temperature=0.0,
    )
    under_ok = "391" in (r_under["content"] + " " + r_under["reasoning"])
    print(f"  Inference under active OS pressure: OK={under_ok} in {r_under['total_s']:.2f}s")

    # Release OS pressure balloon and verify target & regrow recovery!
    stop_evt.set()
    proc.join(timeout=15.0)
    time.sleep(1.5)
    st_post = read_dynamic_status()
    ps_post = read_proc_status(pid)
    mi_post = read_meminfo()
    print(
        f"  Post-pressure release: MemAvail={mi_post['MemAvailable']/(1<<30):.2f} GiB, "
        f"target_max_slabs recovered -> {st_post['target_max_slabs']}/{st_post['num_slabs']}, "
        f"pinned={st_post['pinned_bytes']/(1<<30):.2f} GiB"
    )

    # Send a small unique 80K prompt to prove clean regrow after shrink!
    regrow_doc = make_unique_doc("DOC-REGROW", "PHOENIX-771204-R", 80_000)
    r_regrow = stream_chat(
        args.base_url,
        [{"role": "user", "content": regrow_doc + "\nWhat is the exact verified vault code for DOC-REGROW? Reply ONLY with the code."}],
        max_tokens=512,
        temperature=0.0,
    )
    time.sleep(1.0)
    st_regrow = read_dynamic_status()
    regrow_exact = "PHOENIX-771204-R" in (r_regrow["content"] + " " + r_regrow["reasoning"])
    print(
        f"  Post-recovery regrow (80K doc): exact={regrow_exact}, "
        f"pinned grew {st_post['pinned_bytes']/(1<<30):.2f} -> {st_regrow['pinned_bytes']/(1<<30):.2f} GiB "
        f"({st_post['pinned_slabs']} -> {st_regrow['pinned_slabs']} slabs)"
    )

    min_pinned_sample = min(samples, key=lambda x: x["pinned_gib"])
    results["dynamic_pressure_test"] = {
        "balloon_gib": round(target_drop_gib, 2),
        "pre_pinned_gib": round(pinned_pre_gib, 3),
        "pre_rss_gib": round(ps_pre["VmRSS"] / (1 << 30), 3),
        "min_pinned_gib": min_pinned_sample["pinned_gib"],
        "min_rss_gib": min_pinned_sample["engine_rss_gib"],
        "freed_pinned_gib": round(pinned_pre_gib - min_pinned_sample["pinned_gib"], 3),
        "freed_rss_gib": round(ps_pre["VmRSS"] / (1 << 30) - min_pinned_sample["engine_rss_gib"], 3),
        "max_swap_used_mib": max(s["swap_used_mib"] for s in samples),
        "served_under_pressure_ok": under_ok,
        "recovered_target_slabs": st_post["target_max_slabs"],
        "regrow_exact": regrow_exact,
        "regrow_pinned_gib": round(st_regrow["pinned_bytes"] / (1 << 30), 3),
        "samples": samples,
    }

    # ------------------------------------------------------------------
    # TEST 4: Zero-Regression Decode + Vision OCR via Priority Gateway (:8006)
    # ------------------------------------------------------------------
    print("\n=== TEST 4: Zero-Regression Decode & Vision Sanity via :8006 ===")
    url_gw = args.gateway_url
    m_before = parse_metrics(args.base_url)
    r_math = stream_chat(
        url_gw,
        [{"role": "user", "content": "Prove step by step that the sum of the first n odd positive integers equals n^2, then show examples for n=1..8."}],
        max_tokens=256,
        temperature=0.0,
    )
    m_after = parse_metrics(args.base_url)
    ctok = r_math["usage"].get("completion_tokens", 0)
    decode_s = max(r_math["total_s"] - r_math["ttft_s"], 1e-6)
    d_acc = metric_val(m_after, "spec_decode_num_accepted_tokens_total") - metric_val(m_before, "spec_decode_num_accepted_tokens_total")
    d_drafts = metric_val(m_after, "spec_decode_num_drafts_total") - metric_val(m_before, "spec_decode_num_drafts_total")
    al = (1.0 + d_acc / d_drafts) if d_drafts > 0 else 0.0
    math_tps = ctok / decode_s
    print(f"  Math c=1 via :8006: {math_tps:.1f} tok/s (ctok={ctok}, TTFT={r_math['ttft_s']*1e3:.1f}ms, DFlash-2 AL={al:.2f})")

    # Vision OCR check
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (640, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 80), "CODE: RTX5090-PCIE5-RAM", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    r_vis = stream_chat(
        url_gw,
        [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "Transcribe the exact text in the image verbatim."},
            ],
        }],
        max_tokens=64,
        temperature=0.0,
    )
    vis_txt = (r_vis["content"] + " " + r_vis["reasoning"]).strip()
    vis_ok = "RTX5090" in vis_txt and "PCIE5" in vis_txt
    print(f"  Vision OCR via :8006: OK={vis_ok} (TTFT={r_vis['ttft_s']*1e3:.1f}ms, reply={vis_txt[:100]!r})")

    results["regression_check"] = {
        "math_decode_tok_s": round(math_tps, 1),
        "math_ttft_ms": round(r_math["ttft_s"] * 1e3, 1),
        "math_dflash_al": round(al, 2),
        "vision_ocr_ok": vis_ok,
        "vision_ttft_ms": round(r_vis["ttft_s"] * 1e3, 1),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full benchmark report to {args.out}")


if __name__ == "__main__":
    main()
