#!/usr/bin/env python3
"""Profile live decode step on Muse-Glimmer vLLM (:8005) and summarize top GPU kernels + busy%."""
import asyncio, glob, gzip, json, sys, time
from collections import defaultdict
import httpx

async def trigger():
    async with httpx.AsyncClient() as client:
        await client.post("http://127.0.0.1:8005/v1/chat/completions", json={
            "model": "muse-glimmer-1.5-30b-uncensored-nvfp4",
            "messages": [{"role": "user", "content": "Say ok."}],
            "max_tokens": 16, "temperature": 0.0, "reasoning_effort": "low",
        }, timeout=120)
        r1 = await client.post("http://127.0.0.1:8005/start_profile", timeout=30)
        print("start_profile:", r1.status_code, flush=True)
        t0 = time.perf_counter()
        r = await client.post("http://127.0.0.1:8005/v1/chat/completions", json={
            "model": "muse-glimmer-1.5-30b-uncensored-nvfp4",
            "messages": [{"role": "user", "content": "Write a technical paragraph explaining FlashAttention tiling in SRAM."}],
            "max_tokens": 128, "temperature": 0.0, "reasoning_effort": "low",
        }, timeout=120)
        dt = time.perf_counter() - t0
        r2 = await client.post("http://127.0.0.1:8005/stop_profile", timeout=60)
        u = r.json().get("usage", {})
        print(f"decode done in {dt:.3f}s | out={u.get('completion_tokens')} | stop_profile={r2.status_code}", flush=True)

def analyze(trace_dir: str):
    files = sorted(glob.glob(f"{trace_dir}/*.json*"))
    print("Trace files:", files)
    for f in files:
        data = json.load(gzip.open(f) if f.endswith(".gz") else open(f))
        evts = data.get("traceEvents", [])
        by_name = defaultdict(lambda: [0, 0.0])
        tot_gpu = 0.0
        gpu_spans = []
        for e in evts:
            if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
                dur = e.get("dur", 0.0)
                name = e.get("name", "")[:95]
                by_name[name][0] += 1
                by_name[name][1] += dur
                tot_gpu += dur
                gpu_spans.append((e["ts"], e["ts"] + dur))
        if not gpu_spans:
            continue
        gpu_spans.sort()
        merged = [list(gpu_spans[0])]
        for s, en in gpu_spans[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], en)
            else:
                merged.append([s, en])
        busy = sum(e - s for s, e in merged)
        wall = merged[-1][1] - merged[0][0]
        print(f"\n=== {f} | wall={wall/1000:.2f}ms | GPU busy={busy/1000:.2f}ms ({busy/wall*100:.1f}%) | sum_kernels={tot_gpu/1000:.2f}ms ===")
        for name, (cnt, dur) in sorted(by_name.items(), key=lambda x: -x[1][1])[:25]:
            print(f"  {dur/1000:8.2f} ms ({dur/tot_gpu*100:5.1f}%) | x{cnt:5d} (avg {dur/cnt:6.1f} us) | {name}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze(sys.argv[2])
    else:
        asyncio.run(trigger())
