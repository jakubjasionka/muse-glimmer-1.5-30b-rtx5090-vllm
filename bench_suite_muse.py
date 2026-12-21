#!/usr/bin/env python3
"""Comprehensive verification, Perplexity/KLD, Speed, and Concurrency/TTFT/Streaming benchmark
for Muse-Glimmer-1.5-30B-NVFP4 + Vision + DFlash-2 in vLLM.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
import re
import statistics
import time
import uuid
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont

DEFAULT_BASE_URL = "http://127.0.0.1:8005"
DEFAULT_MODEL = "muse-glimmer-1.5-30b-uncensored-nvfp4"
CORPUS_PATH = Path("/home/jakub/muse_glimmer_studio/ppl_corpus.json")


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{([^}]*)\})?\s+([-+eE0-9.]+)", line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        key = f"{name}{{{labels}}}" if labels else name
        out[key] = val
    return out


def get_spec_stats(m_before: dict[str, float], m_after: dict[str, float]) -> dict[str, float]:
    def delta(prefix: str) -> float:
        s_b = sum(v for k, v in m_before.items() if k.startswith(prefix))
        s_a = sum(v for k, v in m_after.items() if k.startswith(prefix))
        return max(0.0, s_a - s_b)

    drafts = delta("vllm:spec_decode_num_drafts_total")
    draft_toks = delta("vllm:spec_decode_num_draft_tokens_total")
    acc_toks = delta("vllm:spec_decode_num_accepted_tokens_total")
    al = (acc_toks / drafts + 1.0) if drafts > 0 else 1.0
    acc_rate = (acc_toks / draft_toks * 100.0) if draft_toks > 0 else 0.0
    return {
        "drafts": drafts,
        "draft_tokens": draft_toks,
        "accepted_tokens": acc_toks,
        "mean_accept_len": round(al, 3),
        "accept_rate_pct": round(acc_rate, 2),
    }


async def fetch_metrics(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    r = await client.get(f"{base_url}/metrics", timeout=15.0)
    r.raise_for_status()
    return parse_metrics(r.text)


def make_test_image_b64() -> str:
    img = Image.new("RGB", (640, 320), color=(245, 248, 252))
    draw = ImageDraw.Draw(img)
    # Red circle on left, blue square on right, bold text in center
    draw.ellipse((40, 60, 180, 200), fill=(220, 38, 38), outline=(120, 10, 10), width=4)
    draw.rectangle((460, 60, 600, 200), fill=(37, 99, 235), outline=(15, 40, 120), width=4)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    draw.text((195, 110), "CODE: 7492", fill=(15, 23, 42), font=font)
    draw.text((185, 240), "MUSE GLIMMER", fill=(22, 101, 52), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def stream_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 256,
    temperature: float = 0.0,
    priority: int | None = None,
    reasoning_effort: str = "low",
    timeout: float = 600.0,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
    }
    if temperature == 0.0:
        payload["top_p"] = 1.0
        payload["top_k"] = -1
    if priority is not None:
        payload["priority"] = priority

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunk_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0

    async with client.stream(
        "POST", f"{base_url}/v1/chat/completions", json=payload, timeout=timeout
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            ds = line[6:].strip()
            if ds == "[DONE]":
                break
            obj = json.loads(ds)
            if obj.get("usage"):
                u = obj["usage"]
                prompt_tokens = u.get("prompt_tokens", prompt_tokens)
                completion_tokens = u.get("completion_tokens", completion_tokens)
                ptd = u.get("prompt_tokens_details") or {}
                cached_tokens = ptd.get("cached_tokens", cached_tokens) or 0
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    else:
                        chunk_times.append((now - last_t) * 1000.0)
                    last_t = now
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t1 = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else (t1 - t0) * 1000.0
    decode_s = max(1e-6, t1 - (first_tok_t or t0))
    total_s = t1 - t0
    decode_tps = max(0, completion_tokens - 1) / decode_s if completion_tokens > 1 else 0.0
    prefill_tps = prompt_tokens / max(1e-6, ttft_ms / 1000.0) if prompt_tokens > 0 else 0.0
    itl_p50 = statistics.median(chunk_times) if chunk_times else 0.0
    itl_p99 = (
        sorted(chunk_times)[min(len(chunk_times) - 1, int(0.99 * len(chunk_times)))]
        if chunk_times
        else 0.0
    )
    max_gap_ms = max(chunk_times) if chunk_times else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "total_s": round(total_s, 3),
        "decode_tps": round(decode_tps, 2),
        "prefill_tps": round(prefill_tps, 1),
        "itl_p50_ms": round(itl_p50, 2),
        "itl_p99_ms": round(itl_p99, 2),
        "max_gap_ms": round(max_gap_ms, 2),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


async def run_verify(base_url: str, model: str) -> dict:
    async with httpx.AsyncClient() as client:
        m0 = await fetch_metrics(client, base_url)
        # 1. Text + math sanity
        r_math = await stream_chat(
            client, base_url, model,
            [{"role": "user", "content": "Compute 37 * 43 and give only the integer answer."}],
            max_tokens=128, temperature=0.0, reasoning_effort="low",
        )
        m1 = await fetch_metrics(client, base_url)
        spec_math = get_spec_stats(m0, m1)
        math_ok = "1591" in r_math["content"]

        # 2. Polish + coding sanity
        r_pl = await stream_chat(
            client, base_url, model,
            [{"role": "user", "content": "Napisz po polsku krótkie (3 zdania) wyjaśnienie czym jest kwantyzacja NVFP4 na architekturze NVIDIA Blackwell."}],
            max_tokens=256, temperature=0.0, reasoning_effort="low",
        )
        m2 = await fetch_metrics(client, base_url)
        spec_pl = get_spec_stats(m1, m2)

        # 3. Vision tower test (synthetic image with CODE: 7492 + red circle + blue square)
        img_b64 = make_test_image_b64()
        r_vis = await stream_chat(
            client, base_url, model,
            [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    {"type": "text", "text": "Read the exact code text in the image and name the two colored shapes (left and right)."},
                ],
            }],
            max_tokens=256, temperature=0.0, reasoning_effort="low",
        )
        m3 = await fetch_metrics(client, base_url)
        spec_vis = get_spec_stats(m2, m3)
        vis_text = (r_vis["content"] + " " + r_vis["reasoning"]).lower()
        vis_ok = ("7492" in vis_text) and ("circle" in vis_text or "red" in vis_text) and ("square" in vis_text or "blue" in vis_text)

        out = {
            "math": {**{k: r_math[k] for k in ("ttft_ms", "decode_tps", "completion_tokens")}, "ok": math_ok, "spec": spec_math, "content": r_math["content"][:200]},
            "polish": {**{k: r_pl[k] for k in ("ttft_ms", "decode_tps", "completion_tokens")}, "spec": spec_pl, "content": r_pl["content"][:300]},
            "vision": {**{k: r_vis[k] for k in ("ttft_ms", "decode_tps", "prompt_tokens", "completion_tokens")}, "ok": vis_ok, "spec": spec_vis, "content": r_vis["content"][:300]},
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return out


def build_or_load_ppl_corpus() -> dict[str, list[int]]:
    if CORPUS_PATH.exists():
        return json.loads(CORPUS_PATH.read_text())

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/mnt/e/models/muse_glimmer_1_5/Muse-Glimmer-1.5-30B-NVFP4")

    # Build 4 rich, deterministic, non-repeating 2048-token passages across EN prose, Python code, PL prose, and Math/JSON.
    from datasets import load_dataset
    domains: dict[str, str] = {}

    try:
        wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        domains["en_wikitext"] = "\n".join(x["text"] for x in wt if len(x["text"].strip()) > 40)[:35000]
    except Exception:
        domains["en_wikitext"] = (
            "The history of numerical linear algebra and floating-point arithmetic begins with early mechanical "
            "calculators and reaches its modern zenith in tensor-core architectures designed for deep learning. "
        ) * 200

    # Real Python code from vLLM itself (diverse, non-repetitive, deterministic!)
    py_chunks = []
    vllm_root = Path("/home/jakub/muse_glimmer_studio/.venv/lib/python3.12/site-packages/vllm/model_executor/models")
    for fn in ["muse_glimmer.py", "llama.py", "qwen2.py"]:
        p = vllm_root / fn
        if p.exists():
            py_chunks.append(p.read_text()[:15000])
    domains["python_code"] = "\n\n".join(py_chunks)

    # Polish prose (diverse technical/encyclopedic Polish from local reports or curated paragraphs)
    pl_texts = []
    for p in [
        Path("/home/jakub/Raport_Grundy_Kabaila_8_kondygnacji_1P_3W.md"),
        Path("/home/jakub/qwen4_tomography_baseline/REPORT.md"),
    ]:
        if p.exists():
            pl_texts.append(p.read_text(errors="ignore")[:25000])
    if len("".join(pl_texts)) < 12000:
        pl_texts.append(
            "Architektura współczesnych modeli językowych opiera się na mechanizmie uwagi z oknem przesuwnym oraz "
            "warstwach globalnych, co pozwala na skalowanie pamięci podręcznej kluczy i wartości do miliona tokenów. "
        ) * 150
    domains["pl_tech"] = "\n\n".join(pl_texts)

    # Math + structured JSON reasoning traces (diverse generated deterministically)
    math_blocks = []
    for n in range(1, 140):
        a = (n * 37 + 13) % 97 + 11
        b = (n * 53 + 7) % 89 + 17
        g = math.gcd(a, b)
        rec = {
            "problem_id": f"ALG-{n:04d}",
            "inputs": {"a": a, "b": b, "mod": 1009},
            "derivation": f"Compute gcd({a}, {b}) = {g}, product = {a*b}, square_sum = {a*a + b*b}, mod_inv_check = {(a*b) % 1009}.",
            "verified": True,
        }
        math_blocks.append(json.dumps(rec))
    domains["math_json"] = "\n".join(math_blocks)

    corpus: dict[str, list[int]] = {}
    for name, text in domains.items():
        ids = tok.encode(text, add_special_tokens=False)[:2048]
        assert len(ids) >= 1536, f"Domain {name} too short: {len(ids)} tokens"
        corpus[name] = ids
    CORPUS_PATH.write_text(json.dumps(corpus))
    print(f"Saved deterministic PPL corpus to {CORPUS_PATH}: " + ", ".join(f"{k}={len(v)}" for k, v in corpus.items()))
    return corpus


async def run_ppl(base_url: str, model: str, out_path: str) -> dict:
    corpus = build_or_load_ppl_corpus()
    results: dict = {"model": model, "domains": {}, "overall": {}}
    all_nll: list[float] = []
    t_all = time.perf_counter()

    async with httpx.AsyncClient() as client:
        for dom, token_ids in corpus.items():
            t0 = time.perf_counter()
            payload = {
                "model": model,
                "prompt": token_ids,
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": 5,
            }
            r = await client.post(f"{base_url}/v1/completions", json=payload, timeout=300.0)
            r.raise_for_status()
            data = r.json()
            elapsed = time.perf_counter() - t0
            lp_obj = data["choices"][0]["logprobs"]
            tok_lps = lp_obj["token_logprobs"]
            top_lps = lp_obj["top_logprobs"]
            # Position 0 has None logprob; score positions 1..len(token_ids)-1
            scored_lps: list[float] = []
            scored_top5: list[dict[str, float]] = []
            for pos in range(1, len(token_ids)):
                val = tok_lps[pos]
                if val is None or not math.isfinite(val):
                    val = -20.0
                scored_lps.append(float(val))
                scored_top5.append(top_lps[pos] or {})
            mean_nll = -sum(scored_lps) / len(scored_lps)
            ppl = math.exp(mean_nll)
            all_nll.extend([-v for v in scored_lps])
            results["domains"][dom] = {
                "n_tokens": len(scored_lps),
                "mean_nll": round(mean_nll, 6),
                "ppl": round(ppl, 4),
                "elapsed_s": round(elapsed, 3),
                "prefill_tps": round(len(token_ids) / elapsed, 1),
                "token_logprobs": scored_lps,
                "top5": scored_top5,
            }
            print(f"  [PPL] {dom:14s}: n={len(scored_lps):4d}  PPL={ppl:8.4f}  NLL={mean_nll:.5f}  ({elapsed:.2f}s, {len(token_ids)/elapsed:.0f} tok/s)", flush=True)

    ov_nll = sum(all_nll) / len(all_nll)
    ov_ppl = math.exp(ov_nll)
    results["overall"] = {
        "n_tokens": len(all_nll),
        "mean_nll": round(ov_nll, 6),
        "ppl": round(ov_ppl, 4),
        "total_s": round(time.perf_counter() - t_all, 2),
    }
    print(f"  [PPL] {'OVERALL':14s}: n={len(all_nll):4d}  PPL={ov_ppl:8.4f}  NLL={ov_nll:.5f}", flush=True)
    if out_path:
        Path(out_path).write_text(json.dumps(results))
    return results


def compare_ppl_files(ref_path: str, cand_path: str) -> dict:
    ref = json.loads(Path(ref_path).read_text())
    cand = json.loads(Path(cand_path).read_text())
    summary = {"ref": ref_path, "cand": cand_path, "domains": {}}
    all_dlps, all_top1, all_kl5 = [], [], []
    for dom in ref["domains"]:
        r_lps = ref["domains"][dom]["token_logprobs"]
        c_lps = cand["domains"][dom]["token_logprobs"]
        r_t5 = ref["domains"][dom]["top5"]
        c_t5 = cand["domains"][dom]["top5"]
        n = min(len(r_lps), len(c_lps))
        dlps = [abs(c_lps[i] - r_lps[i]) for i in range(n)]
        top1 = 0
        kl5_list = []
        for i in range(n):
            rt = r_t5[i]
            ct = c_t5[i]
            if rt and ct:
                r_best = max(rt.items(), key=lambda kv: kv[1])[0]
                c_best = max(ct.items(), key=lambda kv: kv[1])[0]
                if r_best == c_best:
                    top1 += 1
                # Approximate KL(ref || cand) over ref's top-5 support
                floor = min(ct.values()) - 1.0
                ps = [math.exp(v) for v in rt.values()]
                z = sum(ps) or 1.0
                kl = 0.0
                for tok_s, r_lp in rt.items():
                    p = math.exp(r_lp) / z
                    q_lp = ct.get(tok_s, floor)
                    kl += p * (r_lp - q_lp)
                kl5_list.append(max(0.0, kl))
        r_ppl = ref["domains"][dom]["ppl"]
        c_ppl = cand["domains"][dom]["ppl"]
        summary["domains"][dom] = {
            "ref_ppl": r_ppl,
            "cand_ppl": c_ppl,
            "delta_ppl_pct": round((c_ppl / r_ppl - 1.0) * 100.0, 3),
            "mean_abs_dlp": round(sum(dlps) / n, 5),
            "top1_agree_pct": round(top1 / n * 100.0, 2),
            "kl5": round(sum(kl5_list) / max(1, len(kl5_list)), 5),
        }
        all_dlps.extend(dlps)
        all_top1.append(top1)
        all_kl5.extend(kl5_list)
    r_ov, c_ov = ref["overall"]["ppl"], cand["overall"]["ppl"]
    total_n = len(all_dlps)
    summary["overall"] = {
        "ref_ppl": r_ov,
        "cand_ppl": c_ov,
        "delta_ppl_pct": round((c_ov / r_ov - 1.0) * 100.0, 3),
        "mean_abs_dlp": round(sum(all_dlps) / total_n, 5),
        "top1_agree_pct": round(sum(all_top1) / total_n * 100.0, 2),
        "kl5": round(sum(all_kl5) / max(1, len(all_kl5)), 5),
    }
    print(json.dumps(summary, indent=2))
    return summary


def make_unique_prompt(target_tokens: int, seed_tag: str) -> str:
    """Generate a unique non-cached prompt of approximately target_tokens length."""
    # ~18 tokens per line -> target_tokens / 18 lines
    n_lines = max(5, int(target_tokens / 18.5))
    lines = [f"SESSION_NONCE={seed_tag} | Telemetry Audit Log"]
    needle_pos = n_lines // 2
    needle_code = f"TITAN-{seed_tag[:6].upper()}-914"
    for i in range(n_lines):
        if i == needle_pos:
            lines.append(f"[ROW {i:06d}] CRITICAL_MARKER={needle_code} subsystem=thermal_bus status=OK")
        else:
            v1 = (i * 7919 + 104729) % 99991
            v2 = (i * 3571 + 4201) % 65537
            lines.append(f"[ROW {i:06d}] sensor_a={v1} sensor_b={v2} delta={(v1 ^ v2) % 997} node=N{i%64:02d}")
    lines.append("Find CRITICAL_MARKER in the log above and output ONLY its exact value.")
    return "\n".join(lines), needle_code


async def run_speed(base_url: str, model: str, prefill_lens: list[int], out_path: str) -> dict:
    out: dict = {"decode_c1": {}, "prefill": []}
    prompts_c1 = {
        "en_prose": "Write a detailed technical essay explaining how NVFP4 micro-block scaling interacts with 5th-generation Tensor Cores on Blackwell GPUs.",
        "pl_prose": "Napisz szczegółowy esej techniczny po polsku o optymalizacji opóźnień TTFT i ciągłego strumieniowania w serwerach inferencji LLM.",
        "python_code": "Write a complete, thread-safe Python LRU cache with TTL expiration, doubly-linked list, and unit tests.",
        "struct_json": "Output a valid JSON array of 15 detailed GPU benchmark records with fields id, gpu, kernel, m_tokens, latency_us, tflops, bandwidth_gbs, notes.",
        "math_reason": "Solve step by step: Find the remainder when (1 + 2 + ... + 99)^2 is divided by 13, and verify via modular arithmetic.",
    }
    async with httpx.AsyncClient() as client:
        # Warmup 1 short call
        await stream_chat(client, base_url, model, [{"role": "user", "content": f"Warmup {uuid.uuid4().hex[:6]}: say ok."}], max_tokens=16, temperature=0.0)
        for name, prompt in prompts_c1.items():
            nonce = uuid.uuid4().hex[:8]
            m0 = await fetch_metrics(client, base_url)
            res = await stream_chat(
                client, base_url, model,
                [{"role": "user", "content": f"[id:{nonce}] {prompt}"}],
                max_tokens=256, temperature=0.0,
                reasoning_effort="medium" if name == "math_reason" else "low",
            )
            m1 = await fetch_metrics(client, base_url)
            spec = get_spec_stats(m0, m1)
            entry = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": res["ttft_ms"],
                "decode_tps": res["decode_tps"],
                "itl_p50_ms": res["itl_p50_ms"],
                "itl_p99_ms": res["itl_p99_ms"],
                "spec": spec,
            }
            out["decode_c1"][name] = entry
            print(f"  [DECODE c=1] {name:12s}: {res['decode_tps']:6.1f} tok/s | TTFT={res['ttft_ms']:6.1f}ms | AL={spec['mean_accept_len']:.2f} ({spec['accept_rate_pct']:4.1f}%) | out={res['completion_tokens']}", flush=True)

        avg_c1 = sum(v["decode_tps"] for v in out["decode_c1"].values()) / len(out["decode_c1"])
        out["decode_c1_avg_tps"] = round(avg_c1, 2)
        print(f"  [DECODE c=1] AVG = {avg_c1:.1f} tok/s", flush=True)

        for plen in prefill_lens:
            nonce = uuid.uuid4().hex[:8]
            text, needle = make_unique_prompt(plen, nonce)
            res = await stream_chat(
                client, base_url, model,
                [{"role": "user", "content": text}],
                max_tokens=64, temperature=0.0, reasoning_effort="low",
                timeout=900.0,
            )
            hit = needle in (res["content"] + " " + res["reasoning"])
            rec = {
                "target_len": plen,
                "actual_prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "ttft_ms": res["ttft_ms"],
                "prefill_tps": res["prefill_tps"],
                "decode_tps": res["decode_tps"],
                "needle_hit": hit,
            }
            out["prefill"].append(rec)
            print(f"  [PREFILL] target={plen:7d} actual={res['prompt_tokens']:7d} cached={res['cached_tokens']} | TTFT={res['ttft_ms']/1000.0:6.3f}s | {res['prefill_tps']:8.1f} tok/s | needle={'EXACT' if hit else 'MISS'}", flush=True)

    if out_path:
        Path(out_path).write_text(json.dumps(out, indent=2))
    return out


async def run_concurrency(base_url: str, model: str, out_path: str) -> dict:
    """Measure uniform concurrency (c=1,2,4,8) AND SeedInfer-style mixed heavy-background + priority interactive probes."""
    out: dict = {"uniform": {}, "mixed_priority": {}}
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=64, max_keepalive_connections=64)) as client:
        # 1. Uniform concurrency sweep
        for c in [1, 2, 4, 8]:
            m0 = await fetch_metrics(client, base_url)
            t0 = time.perf_counter()
            tasks = []
            for idx in range(c):
                nonce = uuid.uuid4().hex[:8]
                # ~600-tok unique prompt per stream
                prompt_text, _ = make_unique_prompt(550, f"{nonce}{idx}")
                prompt_text += "\nAdditionally, write a clear 200-word explanation of how CUDA Graphs reduce launch latency."
                tasks.append(
                    stream_chat(client, base_url, model, [{"role": "user", "content": prompt_text}], max_tokens=200, temperature=0.0, priority=0)
                )
            results = await asyncio.gather(*tasks)
            wall = time.perf_counter() - t0
            m1 = await fetch_metrics(client, base_url)
            spec = get_spec_stats(m0, m1)
            ttfts = sorted(r["ttft_ms"] for r in results)
            tot_out = sum(r["completion_tokens"] for r in results)
            agg_tps = tot_out / wall
            mean_stream_tps = sum(r["decode_tps"] for r in results) / len(results)
            max_gap = max(r["max_gap_ms"] for r in results)
            itl_p99 = max(r["itl_p99_ms"] for r in results)
            rec = {
                "c": c,
                "wall_s": round(wall, 3),
                "agg_decode_tps": round(agg_tps, 1),
                "mean_stream_tps": round(mean_stream_tps, 1),
                "ttft_p50_ms": round(statistics.median(ttfts), 1),
                "ttft_p99_ms": round(ttfts[-1], 1),
                "itl_p99_ms": round(itl_p99, 1),
                "max_stream_gap_ms": round(max_gap, 1),
                "spec": spec,
            }
            out["uniform"][str(c)] = rec
            print(f"  [CONC c={c}] agg={agg_tps:6.1f} tok/s | stream={mean_stream_tps:5.1f} tok/s | TTFT p50={rec['ttft_p50_ms']:6.1f}ms p99={rec['ttft_p99_ms']:6.1f}ms | ITL p99={itl_p99:5.1f}ms max_gap={max_gap:6.1f}ms | AL={spec['mean_accept_len']:.2f}", flush=True)

        # 2. Mixed SeedInfer-style test: 2 heavy 24K background prefills (priority=10) + 6 interactive 600-tok streams (priority=0) launched staggered!
        bg_tasks = []
        for idx in range(2):
            p_bg, _ = make_unique_prompt(24000, f"BG{idx}{uuid.uuid4().hex[:5]}")
            bg_tasks.append(asyncio.create_task(
                stream_chat(client, base_url, model, [{"role": "user", "content": p_bg}], max_tokens=160, temperature=0.0, priority=10)
            ))
        await asyncio.sleep(0.25)  # let heavy prefills enter engine
        probe_tasks = []
        for idx in range(6):
            p_pr, _ = make_unique_prompt(550, f"PR{idx}{uuid.uuid4().hex[:5]}")
            p_pr += "\nSummarize in 120 words why chunked prefill stabilizes streaming latency."
            probe_tasks.append(asyncio.create_task(
                stream_chat(client, base_url, model, [{"role": "user", "content": p_pr}], max_tokens=160, temperature=0.0, priority=0)
            ))
            await asyncio.sleep(0.15)
        probe_res = await asyncio.gather(*probe_tasks)
        bg_res = await asyncio.gather(*bg_tasks)
        p_ttfts = sorted(r["ttft_ms"] for r in probe_res)
        p_gaps = [r["max_gap_ms"] for r in probe_res]
        p_itls = [r["itl_p99_ms"] for r in probe_res]
        p_tps = [r["decode_tps"] for r in probe_res]
        out["mixed_priority"] = {
            "bg_prompt_tokens": [r["prompt_tokens"] for r in bg_res],
            "bg_ttft_ms": [r["ttft_ms"] for r in bg_res],
            "probe_n": len(probe_res),
            "probe_ttft_p50_ms": round(statistics.median(p_ttfts), 1),
            "probe_ttft_p99_ms": round(p_ttfts[-1], 1),
            "probe_mean_stream_tps": round(sum(p_tps) / len(p_tps), 1),
            "probe_itl_p99_ms": round(max(p_itls), 1),
            "probe_max_gap_ms": round(max(p_gaps), 1),
        }
        mp = out["mixed_priority"]
        print(f"  [MIXED 2x24K bg + 6xP0 probes] probe TTFT p50={mp['probe_ttft_p50_ms']}ms p99={mp['probe_ttft_p99_ms']}ms | stream={mp['probe_mean_stream_tps']} tok/s | ITL p99={mp['probe_itl_p99_ms']}ms max_gap={mp['probe_max_gap_ms']}ms | bg TTFT={mp['bg_ttft_ms']}", flush=True)

    if out_path:
        Path(out_path).write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "ppl", "compare_ppl", "speed", "concurrency"], required=True)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prefill-lens", default="2048,8192,16384,32768,65536,131072")
    ap.add_argument("--out", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--cand", default="")
    args = ap.parse_args()

    if args.mode == "verify":
        asyncio.run(run_verify(args.base_url, args.model))
    elif args.mode == "ppl":
        asyncio.run(run_ppl(args.base_url, args.model, args.out))
    elif args.mode == "compare_ppl":
        compare_ppl_files(args.ref, args.cand)
    elif args.mode == "speed":
        lens = [int(x) for x in args.prefill_lens.split(",") if x.strip()]
        asyncio.run(run_speed(args.base_url, args.model, lens, args.out))
    elif args.mode == "concurrency":
        asyncio.run(run_concurrency(args.base_url, args.model, args.out))


if __name__ == "__main__":
    main()
