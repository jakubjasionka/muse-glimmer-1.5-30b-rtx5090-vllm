#!/usr/bin/env python3
"""Lightweight SeedInfer-style OpenAI Priority Gateway (:8006 -> :8005).

Automatically injects vLLM `priority` into `/v1/chat/completions` and `/v1/completions`
requests when the client does not specify one explicitly:
  - Interactive / short / multimodal prompts (<= INTERACTIVE_CHAR_LIMIT): priority = 0 (highest)
  - Medium prompts (<= MEDIUM_CHAR_LIMIT):                                priority = 5
  - Long background context prompts (> MEDIUM_CHAR_LIMIT):                priority = 10 (lowest)

Pairs with vLLM's `--scheduling-policy priority --enable-chunked-prefill --long-prefill-token-threshold`
to guarantee low TTFT P50/P99 and uninterrupted continuous SSE streaming for interactive requests even
while multiple 24K-1M context jobs are prefilling in the background.
"""
import argparse
import json
import os

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

UPSTREAM = os.environ.get("VLLM_UPSTREAM", "http://127.0.0.1:8005")
INTERACTIVE_CHAR_LIMIT = int(os.environ.get("INTERACTIVE_CHAR_LIMIT", "24000"))   # ~6K-8K tokens
MEDIUM_CHAR_LIMIT = int(os.environ.get("MEDIUM_CHAR_LIMIT", "80000"))             # ~20K-24K tokens

app = FastAPI(title="Muse-Glimmer SeedInfer Priority Gateway")
_client: httpx.AsyncClient | None = None


def _estimate_chars(payload: dict) -> tuple[int, bool]:
    has_mm = False
    total = 0
    if "messages" in payload and isinstance(payload["messages"], list):
        for m in payload["messages"]:
            c = m.get("content", "")
            if isinstance(c, str):
                total += len(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict):
                        if part.get("type") in ("image_url", "video_url", "input_audio"):
                            has_mm = True
                        txt = part.get("text")
                        if isinstance(txt, str):
                            total += len(txt)
    elif "prompt" in payload:
        p = payload["prompt"]
        if isinstance(p, str):
            total += len(p)
        elif isinstance(p, list):
            total += sum(len(x) if isinstance(x, str) else 4 for x in p)
    return total, has_mm


def _assign_priority(payload: dict) -> int:
    if "priority" in payload and payload["priority"] is not None:
        return int(payload["priority"])
    chars, has_mm = _estimate_chars(payload)
    if chars <= INTERACTIVE_CHAR_LIMIT:
        return 0
    if chars <= MEDIUM_CHAR_LIMIT:
        return 5 if not has_mm else 2
    return 10


@app.on_event("startup")
async def _startup():
    global _client
    _client = httpx.AsyncClient(
        base_url=UPSTREAM,
        timeout=httpx.Timeout(connect=10.0, read=1800.0, write=120.0, pool=10.0),
        limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
    )


@app.on_event("shutdown")
async def _shutdown():
    if _client is not None:
        await _client.aclose()


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy(path: str, request: Request):
    assert _client is not None
    raw_body = await request.body()
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "connection")
    }
    is_stream = False
    out_body = raw_body
    if request.method == "POST" and path in ("v1/chat/completions", "v1/completions") and raw_body:
        try:
            payload = json.loads(raw_body)
            if isinstance(payload, dict):
                prio = _assign_priority(payload)
                payload["priority"] = prio
                is_stream = bool(payload.get("stream", False))
                out_body = json.dumps(payload).encode("utf-8")
        except Exception:
            pass

    url = f"/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    if is_stream:
        req = _client.build_request(request.method, url, headers=headers, content=out_body)
        resp = await _client.send(req, stream=True)

        async def _gen():
            try:
                async for chunk in resp.aiter_raw():
                    yield chunk
            finally:
                await resp.aclose()

        resp_headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in ("transfer-encoding", "connection", "content-length")
        }
        return StreamingResponse(_gen(), status_code=resp.status_code, headers=resp_headers)

    resp = await _client.request(request.method, url, headers=headers, content=out_body)
    resp_headers = {
        k: v
        for k, v in resp.headers.items()
        if k.lower() not in ("transfer-encoding", "connection", "content-length")
    }
    return Response(content=resp.content, status_code=resp.status_code, headers=resp_headers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8006)
    ap.add_argument("--upstream", default=UPSTREAM)
    args = ap.parse_args()
    os.environ["VLLM_UPSTREAM"] = args.upstream
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
