#!/usr/bin/env python3
"""Interactive terminal control panel & live log viewer for Muse-Glimmer-1.5-30B-NVFP4.

Designed to match the local NVIDIA SMI taskbar dashboard UX:
- Live status of vLLM (:8005) & SeedInfer Priority Gateway (:8006)
- Live GPU/VRAM telemetry, vLLM metrics (KV%, prefix hits, DFlash-2 AL, tok/s)
- Live Dynamic Elastic RAM Cold KV Offload telemetry (pinned GiB, slabs, MemAvailable, PCIe D2H/H2D GB/s)
- Built-in live auto-following + scrollable log viewer (vLLM / Gateway / Errors & DynamicRAM)
- Instant keyboard controls: Start / Stop / Restart / Toggle Gateway / Switch SM120 Attn & NVFP4 / API Ping Test
"""

from __future__ import annotations

import collections
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import termios
import threading
import time
import tty
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

STUDIO_DIR = Path("/home/jakub/muse_glimmer_studio")
VENV_PY = STUDIO_DIR / ".venv" / "bin" / "python"
START_SCRIPT = STUDIO_DIR / "start_muse_glimmer.sh"
GATEWAY_SCRIPT = STUDIO_DIR / "priority_gateway.py"
VLLM_LOG = STUDIO_DIR / "vllm_muse.log"
GATEWAY_LOG = STUDIO_DIR / "priority_gateway.log"
VLLM_PID_FILE = STUDIO_DIR / "vllm_muse.pid"
GATEWAY_PID_FILE = STUDIO_DIR / "priority_gateway.pid"
PANEL_ENV_FILE = STUDIO_DIR / ".panel_env"
VLLM_UNIT = "muse-glimmer-vllm.service"
GW_UNIT = "muse-glimmer-gateway.service"
RAM_STATUS_FILE = Path("/tmp/vllm_muse_dynamic_ram_status.json")

VLLM_PORT = int(os.environ.get("PORT", "8005"))
GW_PORT = int(os.environ.get("GATEWAY_PORT", "8006"))
MODEL_NAME = "muse-glimmer-1.5-30b-uncensored-nvfp4"

# ANSI styles (consistent with ~/.local/bin/nvidia-smi.sh)
RST = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
GRAY = "\033[90m"
WHITE = "\033[97m"
BG_SEL = "\033[48;5;24m"

ATTN_MODES = ("fp8", "fp16", "off")
NVFP4_MODES = ("hybrid", "w4a4", "w4a16")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def trunc(text: str, width: int) -> str:
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return text[:1]
    return text[: width - 1] + "…"


def make_bar(pct: float, width: int, color: str) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round((pct / 100.0) * width))
    return f"{color}{'█' * filled}{GRAY}{'░' * (width - filled)}{RST}"


def fmt_uptime(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--"
    s = int(seconds)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d > 0:
        return f"{d}d {h:02d}h{m:02d}m"
    if h > 0:
        return f"{h}h {m:02d}m{s:02d}s"
    return f"{m:02d}m {s:02d}s"


def pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_pid_uptime(pid: int) -> float | None:
    try:
        stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        # Field 22 (0-indexed 19 after closing ')') is starttime in clock ticks
        rest = stat_txt.rsplit(")", 1)[1].split()
        start_ticks = int(rest[19])
        clk = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        up_sec = float(Path("/proc/uptime").read_text(encoding="ascii").split()[0])
        return max(0.0, up_sec - (start_ticks / clk))
    except Exception:
        return None


def find_process_pid(pid_file: Path, pattern: str) -> int | None:
    if pid_file.exists():
        try:
            p = int(pid_file.read_text().strip())
            if pid_alive(p):
                return p
        except Exception:
            pass
    try:
        out = subprocess.check_output(["pgrep", "-f", pattern], text=True, timeout=1.5).strip()
        pids = [int(x) for x in out.splitlines() if x.strip().isdigit()]
        # Avoid matching ourselves
        me = os.getpid()
        pids = [p for p in pids if p != me]
        if pids:
            return pids[0]
    except Exception:
        pass
    return None


def find_vllm_pid() -> int | None:
    return find_process_pid(
        VLLM_PID_FILE,
        rf"vllm\.entrypoints\.openai\.api_server.*--port {VLLM_PORT}($|[[:space:]])",
    )


def find_gateway_pid() -> int | None:
    return find_process_pid(
        GATEWAY_PID_FILE,
        rf"priority_gateway\.py.*--port {GW_PORT}($|[[:space:]])",
    )


def read_proc_env(pid: int) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
        for entry in raw.split(b"\x00"):
            if b"=" in entry:
                k, v = entry.split(b"=", 1)
                ks = k.decode("utf-8", errors="ignore")
                if ks.startswith("MUSE_") or ks in ("KV_OFFLOAD_RAM_MAX_GB",):
                    out[ks] = v.decode("utf-8", errors="ignore")
    except Exception:
        pass
    return out


def http_get_text(url: str, timeout: float = 0.6) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return (resp.status == 200), resp.read().decode("utf-8", errors="replace")
    except Exception:
        return False, ""


def read_meminfo_gib() -> tuple[float, float, float]:
    """Return (total_gib, avail_gib, swap_used_gib)."""
    vals: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                    vals[k] = int(v.strip().split()[0]) * 1024
    except OSError:
        return 0.0, 0.0, 0.0
    gib = float(1 << 30)
    tot = vals.get("MemTotal", 0) / gib
    av = vals.get("MemAvailable", 0) / gib
    sw = max(0, vals.get("SwapTotal", 0) - vals.get("SwapFree", 0)) / gib
    return tot, av, sw


def read_proc_rss_gib(pid: int | None) -> float:
    if not pid:
        return 0.0
    try:
        with open(f"/proc/{pid}/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return (int(line.split()[1]) * 1024) / float(1 << 30)
    except OSError:
        pass
    return 0.0


def sample_gpu() -> dict[str, Any]:
    out = {
        "ok": False,
        "util": 0.0,
        "mem_used_gib": 0.0,
        "mem_total_gib": 32.0,
        "mem_pct": 0.0,
        "pwr": 0.0,
        "pwr_lim": 600.0,
        "temp": 0.0,
        "fan": 0.0,
        "pstate": "N/A",
        "clk_gr": 0,
        "clk_mem": 0,
    }
    try:
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu,fan.speed,pstate,clocks.gr,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if q.returncode == 0 and q.stdout.strip():
            p = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
            if len(p) >= 10:
                used = float(p[1]) / 1024.0
                tot = max(float(p[2]) / 1024.0, 1.0)
                out.update(
                    {
                        "ok": True,
                        "util": float(p[0]),
                        "mem_used_gib": used,
                        "mem_total_gib": tot,
                        "mem_pct": (used / tot) * 100.0,
                        "pwr": float(p[3]),
                        "pwr_lim": max(float(p[4]), 1.0),
                        "temp": float(p[5]),
                        "fan": float(p[6]) if p[6].replace(".", "", 1).isdigit() else 0.0,
                        "pstate": p[7],
                        "clk_gr": int(float(p[8])),
                        "clk_mem": int(float(p[9])),
                    }
                )
    except Exception:
        pass
    return out


def parse_vllm_metrics(raw: str) -> dict[str, float]:
    res: dict[str, float] = {
        "running": 0.0,
        "waiting": 0.0,
        "kv_usage_pct": 0.0,
        "prefix_hits": 0.0,
        "prefix_queries": 0.0,
        "prompt_tokens": 0.0,
        "gen_tokens": 0.0,
        "spec_drafts": 0.0,
        "spec_accepted": 0.0,
        "d2h_bytes": 0.0,
        "d2h_time": 0.0,
        "h2d_bytes": 0.0,
        "h2d_time": 0.0,
    }
    if not raw:
        return res
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        k, vs = parts
        try:
            v = float(vs)
        except ValueError:
            continue
        if k.startswith("vllm:num_requests_running"):
            res["running"] = v
        elif k.startswith("vllm:num_requests_waiting"):
            res["waiting"] = v
        elif k.startswith("vllm:kv_cache_usage_perc"):
            res["kv_usage_pct"] = v * 100.0
        elif k.startswith("vllm:prefix_cache_hits_total"):
            res["prefix_hits"] = v
        elif k.startswith("vllm:prefix_cache_queries_total"):
            res["prefix_queries"] = v
        elif k.startswith("vllm:prompt_tokens_total"):
            res["prompt_tokens"] = v
        elif k.startswith("vllm:generation_tokens_total"):
            res["gen_tokens"] = v
        elif k.startswith("vllm:spec_decode_num_drafts_total"):
            res["spec_drafts"] = v
        elif k.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            res["spec_accepted"] = v
        elif "kv_offload_total_bytes_total" in k:
            if 'transfer_type="GPU_to_CPU"' in k:
                res["d2h_bytes"] = v
            elif 'transfer_type="CPU_to_GPU"' in k:
                res["h2d_bytes"] = v
        elif "kv_offload_total_time_total" in k:
            if 'transfer_type="GPU_to_CPU"' in k:
                res["d2h_time"] = v
            elif 'transfer_type="CPU_to_GPU"' in k:
                res["h2d_time"] = v
    return res


def read_ram_status() -> dict[str, Any] | None:
    if not RAM_STATUS_FILE.exists():
        return None
    try:
        data = json.loads(RAM_STATUS_FILE.read_text(encoding="utf-8"))
        # Verify the recorded engine PID is still alive
        pid = int(data.get("pid", 0))
        if pid_alive(pid):
            return data
    except Exception:
        pass
    return None


def read_tail_lines(path: Path, max_lines: int = 300) -> list[str]:
    if not path.exists():
        return [f"(Brak pliku logu: {path})"]
    try:
        size = path.stat().st_size
        # Read at most last 192 KiB for snappy 1s refresh
        chunk = min(size, 192 * 1024)
        with open(path, "rb") as f:
            if size > chunk:
                f.seek(size - chunk)
            raw = f.read().decode("utf-8", errors="replace")
        lines = raw.splitlines()
        if size > chunk and lines:
            lines = lines[1:]
        return lines[-max_lines:]
    except Exception as e:
        return [f"(Błąd odczytu {path}: {e})"]


def colorize_log_line(line: str, width: int) -> str:
    clean = strip_ansi(line).replace("\t", "  ")
    txt = trunc(clean, width)
    upper = clean.upper()
    if any(tok in upper for tok in ("ERROR", "TRACEBACK", "CRITICAL", "EXCEPTION", "FAILED", "OOM")):
        return f"{RED}{txt}{RST}"
    if "WARNING" in upper or "WARN " in upper:
        return f"{YELLOW}{txt}{RST}"
    if "[DYNAMICRAM-KV]" in upper or "KV_OFFLOAD" in upper or "ANONYMOUS DYNAMIC RAM" in upper:
        return f"{CYAN}{txt}{RST}"
    if any(tok in clean for tok in ("Application startup complete", "Starting Muse-Glimmer", "200 OK", "HEALTHY")):
        return f"{GREEN}{txt}{RST}"
    if "Avg prompt throughput" in clean or "Avg generation throughput" in clean:
        return f"{MAGENTA}{txt}{RST}"
    return f"{WHITE}{txt}{RST}"


# ------------------------------------------------------------------
# Service management actions (safe detached starts & clean stops)
# ------------------------------------------------------------------

def _has_systemd_unit(unit: str) -> bool:
    return (Path.home() / ".config" / "systemd" / "user" / unit).exists()


def _systemctl_user(*args: str, timeout: float = 30.0) -> tuple[int, str]:
    proc = subprocess.run(
        ["systemctl", "--user", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    msg = (proc.stderr or proc.stdout or "").strip()
    return proc.returncode, msg


def stop_gateway() -> str:
    if _has_systemd_unit(GW_UNIT):
        rc, msg = _systemctl_user("stop", GW_UNIT, timeout=15.0)
        if rc == 0:
            return f"Zatrzymano Gateway :{GW_PORT} ({GW_UNIT})"
        return f"Błąd stop Gateway: {msg}"
    pids: set[int] = set()
    if GATEWAY_PID_FILE.exists():
        try:
            pids.add(int(GATEWAY_PID_FILE.read_text().strip()))
        except Exception:
            pass
        GATEWAY_PID_FILE.unlink(missing_ok=True)
    p = find_gateway_pid()
    if p:
        pids.add(p)
    alive = [x for x in pids if pid_alive(x)]
    if not alive:
        return f"Gateway :{GW_PORT} już jest zatrzymany"
    for x in alive:
        try:
            os.kill(x, signal.SIGTERM)
        except OSError:
            pass
    return f"Zatrzymano Gateway :{GW_PORT}"


def start_gateway() -> str:
    if _has_systemd_unit(GW_UNIT):
        rc, msg = _systemctl_user("start", GW_UNIT, timeout=15.0)
        if rc == 0:
            return f"Uruchomiono Gateway :{GW_PORT} ({GW_UNIT})"
        return f"Błąd startu Gateway: {msg}"
    existing = find_gateway_pid()
    if existing:
        return f"Gateway :{GW_PORT} już działa (PID {existing})"
    log_f = open(GATEWAY_LOG, "ab")
    try:
        proc = subprocess.Popen(
            [
                str(VENV_PY),
                str(GATEWAY_SCRIPT),
                "--port",
                str(GW_PORT),
                "--upstream",
                f"http://127.0.0.1:{VLLM_PORT}",
            ],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        GATEWAY_PID_FILE.write_text(f"{proc.pid}\n", encoding="ascii")
        return f"Uruchomiono Gateway :{GW_PORT} (PID {proc.pid})"
    finally:
        log_f.close()


def stop_vllm() -> str:
    if _has_systemd_unit(VLLM_UNIT):
        rc, msg = _systemctl_user("stop", VLLM_UNIT, timeout=30.0)
        if rc == 0:
            return f"Zatrzymano vLLM :{VLLM_PORT} ({VLLM_UNIT})"
        return f"Błąd stop vLLM: {msg}"
    p = find_vllm_pid()
    if not p:
        return f"vLLM :{VLLM_PORT} już jest zatrzymany"
    try:
        os.kill(p, signal.SIGTERM)
    except OSError:
        pass
    return f"Wysłano SIGTERM do vLLM :{VLLM_PORT} (PID {p})"


def start_vllm(attn_mode: str, nvfp4_mode: str, restart: bool = False) -> str:
    PANEL_ENV_FILE.write_text(
        f"MUSE_SM120_ATTN_MODE={attn_mode}\n"
        f"MUSE_NVFP4_MODE={nvfp4_mode}\n"
        f"PORT={VLLM_PORT}\n",
        encoding="ascii",
    )
    if _has_systemd_unit(VLLM_UNIT):
        verb = "restart" if restart else "start"
        rc, msg = _systemctl_user(verb, VLLM_UNIT, timeout=35.0)
        if rc != 0:
            return f"Błąd {verb} vLLM: {msg}"
        return f"{'Restart' if restart else 'Start'} vLLM :{VLLM_PORT} (nvfp4={nvfp4_mode}, attn={attn_mode})"
    env = os.environ.copy()
    env["MUSE_SM120_ATTN_MODE"] = attn_mode
    env["MUSE_NVFP4_MODE"] = nvfp4_mode
    env["FOREGROUND"] = "0"
    env["PORT"] = str(VLLM_PORT)
    proc = subprocess.run(
        ["bash", str(START_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:]
        return f"Błąd startu vLLM: {' '.join(err)}"
    return f"Start vLLM :{VLLM_PORT} (nvfp4={nvfp4_mode}, attn={attn_mode})"


class PanelState:
    def __init__(self) -> None:
        self.attn_mode = os.environ.get("MUSE_SM120_ATTN_MODE", "fp8")
        self.nvfp4_mode = os.environ.get("MUSE_NVFP4_MODE", "hybrid")
        self.log_tab = 0  # 0=vLLM, 1=Gateway, 2=DynamicRAM & Errors
        self.scroll_offset = 0  # 0 = pinned to bottom (auto-follow)
        self.toast = ""
        self.toast_until = 0.0
        self.busy_action = ""
        self.last_probe = ""
        self.prev_gen_tok: float | None = None
        self.prev_prompt_tok: float | None = None
        self.prev_ts: float | None = None
        self.live_gen_tps = 0.0
        self.live_prompt_tps = 0.0
        self.lock = threading.Lock()

    def set_toast(self, msg: str, duration: float = 6.0) -> None:
        with self.lock:
            self.toast = msg
            self.toast_until = time.monotonic() + duration


def run_api_probe(state: PanelState) -> None:
    url = f"http://127.0.0.1:{GW_PORT}/v1/chat/completions"
    ok_gw, _ = http_get_text(f"http://127.0.0.1:{GW_PORT}/health", timeout=0.5)
    target_label = f":{GW_PORT}"
    if not ok_gw:
        url = f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions"
        target_label = f":{VLLM_PORT}"
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Policz 19 * 23 i podaj sam wynik."}],
        "max_tokens": 96,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    ctok = 0
    reply_parts: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    break
                obj = json.loads(ds)
                if obj.get("usage"):
                    ctok = int(obj["usage"].get("completion_tokens", ctok))
                ch = obj.get("choices") or []
                if ch:
                    delta = ch[0].get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content")
                    if tok:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        if delta.get("content"):
                            reply_parts.append(delta["content"])
        total = time.perf_counter() - t0
        ttft = ttft if ttft is not None else total
        dec_s = max(total - ttft, 1e-4)
        tps = ctok / dec_s if ctok > 0 else 0.0
        ans = "".join(reply_parts).strip().replace("\n", " ")[:32]
        msg = f"Ping {target_label} OK │ TTFT {ttft*1e3:.0f} ms │ {tps:.0f} tok/s ({ctok} tok) │ '{ans}'"
        with state.lock:
            state.last_probe = msg
        state.set_toast(msg, duration=12.0)
    except Exception as e:
        state.set_toast(f"Ping {target_label} BŁĄD: {e}", duration=8.0)
    finally:
        with state.lock:
            state.busy_action = ""


def collect_snapshot(state: PanelState) -> dict[str, Any]:
    vllm_pid = find_vllm_pid()
    gw_pid = find_gateway_pid()
    vllm_health, _ = http_get_text(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=0.5)
    gw_health, _ = http_get_text(f"http://127.0.0.1:{GW_PORT}/health", timeout=0.5)

    metrics_raw = ""
    if vllm_health:
        _, metrics_raw = http_get_text(f"http://127.0.0.1:{VLLM_PORT}/metrics", timeout=0.7)
    metrics = parse_vllm_metrics(metrics_raw)

    now = time.monotonic()
    if vllm_health and state.prev_ts is not None and (now - state.prev_ts) >= 0.3:
        dt = now - state.prev_ts
        if state.prev_gen_tok is not None and metrics["gen_tokens"] >= state.prev_gen_tok:
            state.live_gen_tps = (metrics["gen_tokens"] - state.prev_gen_tok) / dt
        if state.prev_prompt_tok is not None and metrics["prompt_tokens"] >= state.prev_prompt_tok:
            state.live_prompt_tps = (metrics["prompt_tokens"] - state.prev_prompt_tok) / dt
    elif not vllm_health:
        state.live_gen_tps = 0.0
        state.live_prompt_tps = 0.0
    if vllm_health:
        state.prev_gen_tok = metrics["gen_tokens"]
        state.prev_prompt_tok = metrics["prompt_tokens"]
        state.prev_ts = now

    live_env = read_proc_env(vllm_pid) if vllm_pid else {}
    gpu = sample_gpu()
    ram_st = read_ram_status()
    mem_tot, mem_avail, swap_used = read_meminfo_gib()
    engine_rss = read_proc_rss_gib(int(ram_st["pid"])) if ram_st else read_proc_rss_gib(vllm_pid)

    return {
        "vllm_pid": vllm_pid,
        "vllm_up": get_pid_uptime(vllm_pid) if vllm_pid else None,
        "vllm_health": vllm_health,
        "gw_pid": gw_pid,
        "gw_up": get_pid_uptime(gw_pid) if gw_pid else None,
        "gw_health": gw_health,
        "live_env": live_env,
        "gpu": gpu,
        "metrics": metrics,
        "ram_st": ram_st,
        "mem_tot": mem_tot,
        "mem_avail": mem_avail,
        "swap_used": swap_used,
        "engine_rss": engine_rss,
    }


def render_frame(snap: dict[str, Any], state: PanelState) -> str:
    cols, rows = shutil.get_terminal_size((126, 46))
    w = max(84, min(cols, 160))
    inner = w - 2

    v_pid = snap["vllm_pid"]
    v_ok = snap["vllm_health"]
    g_pid = snap["gw_pid"]
    g_ok = snap["gw_health"]
    env = snap["live_env"]
    gpu = snap["gpu"]
    m = snap["metrics"]
    rst = snap["ram_st"]

    if v_ok:
        v_badge = f"{GREEN}{BOLD}● ONLINE{RST} {DIM}PID {v_pid or '?'} ({fmt_uptime(snap['vllm_up'])}){RST}"
    elif v_pid:
        v_badge = f"{YELLOW}{BOLD}◐ STARTING{RST} {DIM}PID {v_pid} ({fmt_uptime(snap['vllm_up'])}){RST}"
    else:
        v_badge = f"{RED}{BOLD}○ STOPPED{RST}"

    if g_ok:
        g_badge = f"{GREEN}{BOLD}● ONLINE{RST} {DIM}PID {g_pid or '?'} ({fmt_uptime(snap['gw_up'])}){RST}"
    elif g_pid:
        g_badge = f"{YELLOW}{BOLD}◐ STARTING{RST} {DIM}PID {g_pid}{RST}"
    else:
        g_badge = f"{RED}{BOLD}○ STOPPED{RST}"

    run_nvfp4 = env.get("MUSE_NVFP4_MODE", state.nvfp4_mode)
    run_attn = env.get("MUSE_SM120_ATTN_MODE", state.attn_mode)
    pending_cfg = (run_nvfp4 != state.nvfp4_mode) or (run_attn != state.attn_mode)
    cfg_str = f"NVFP4={CYAN}{run_nvfp4}{RST} │ SM120-Attn={CYAN}{run_attn}{RST} │ DFlash-2=K15 │ Vision=ON │ 1M FP8 KV"
    if pending_cfg:
        cfg_str += f"  {YELLOW}(następny restart: {state.nvfp4_mode}/{state.attn_mode}){RST}"

    lines: list[str] = []
    # Header box
    title = f" MUSE-GLIMMER 1.5 30B NVFP4 — Panel Zarządzania i Logów "
    dashes = max(0, inner - len(title) - 11)
    clock = time.strftime("%H:%M:%S")
    lines.append(f"{CYAN}┌─{BOLD}{WHITE}{title}{RST}{CYAN}{'─' * dashes} {DIM}{clock}{RST}{CYAN} ─┐{RST}")
    lines.append(
        f"  {BOLD}vLLM :{VLLM_PORT}{RST} {v_badge}    "
        f"{BOLD}Gateway :{GW_PORT}{RST} {g_badge}    "
        f"{DIM}API: http://127.0.0.1:{GW_PORT}/v1{RST}"
    )
    lines.append(f"  {DIM}Konfiguracja:{RST} {cfg_str}")

    # GPU + Inference telemetry
    lines.append(f"{GRAY}├{'─' * inner}┤{RST}")
    g_bar = make_bar(gpu["util"], 14, GREEN)
    v_bar = make_bar(gpu["mem_pct"], 14, CYAN)
    lines.append(
        f"  {GREEN}GPU {gpu['util']:5.1f}%{RST} [{g_bar}] "
        f"{CYAN}VRAM {gpu['mem_used_gib']:5.2f}/{gpu['mem_total_gib']:.1f} GiB{RST} [{v_bar}] "
        f"{YELLOW}{gpu['pwr']:5.1f}/{gpu['pwr_lim']:.0f}W{RST} "
        f"{RED}{gpu['temp']:4.1f}°C{RST} {DIM}FAN {gpu['fan']:.0f}% {gpu['pstate']} {gpu['clk_gr']}/{gpu['clk_mem']}MHz{RST}"
    )

    hit_rate = (100.0 * m["prefix_hits"] / m["prefix_queries"]) if m["prefix_queries"] > 0 else 0.0
    al = (1.0 + m["spec_accepted"] / m["spec_drafts"]) if m["spec_drafts"] > 0 else 0.0
    kv_bar = make_bar(m["kv_usage_pct"], 12, MAGENTA)
    lines.append(
        f"  {MAGENTA}KV VRAM {m['kv_usage_pct']:5.1f}%{RST} [{kv_bar}] "
        f"Req: {BOLD}{int(m['running'])}{RST} run / {int(m['waiting'])} wait │ "
        f"Prefix Hit: {GREEN}{hit_rate:4.1f}%{RST} │ "
        f"DFlash AL: {CYAN}{al:.2f}{RST} │ "
        f"Live: {GREEN}{state.live_gen_tps:5.1f}{RST} gen / {YELLOW}{state.live_prompt_tps:6.0f}{RST} prefill tok/s"
    )

    # Dynamic RAM Cold KV Offload telemetry
    if rst:
        pinned_g = rst["pinned_bytes"] / float(1 << 30)
        ceil_g = max(rst["ceiling_bytes"] / float(1 << 30), 1.0)
        res_g = rst["reserve_bytes"] / float(1 << 30)
        avail_g = snap["mem_avail"]
        ram_pct = (pinned_g / ceil_g) * 100.0
        ram_bar = make_bar(ram_pct, 14, CYAN)
        avail_col = GREEN if avail_g >= res_g + 1.5 else (YELLOW if avail_g >= res_g else RED)
        d2h_gb = m["d2h_bytes"] / 1e9
        d2h_bw = d2h_gb / m["d2h_time"] if m["d2h_time"] > 0 else 0.0
        h2d_gb = m["h2d_bytes"] / 1e9
        h2d_bw = h2d_gb / m["h2d_time"] if m["h2d_time"] > 0 else 0.0
        lines.append(
            f"  {CYAN}RAM Cold KV{RST} [{ram_bar}] {WHITE}{pinned_g:5.2f}/{ceil_g:.0f} GiB{RST} "
            f"{DIM}({rst['pinned_slabs']}/{rst['num_slabs']} sl, {rst['resident_chunks']} ch){RST} │ "
            f"OS Free: {avail_col}{avail_g:4.1f} GiB{RST} {DIM}(res {res_g:.0f}G){RST} │ "
            f"PCIe D2H {d2h_gb:.2f}G@{GREEN}{d2h_bw:.1f}{RST} H2D {h2d_gb:.2f}G@{CYAN}{h2d_bw:.1f}{RST} GB/s"
        )
    else:
        avail_g = snap["mem_avail"]
        lines.append(
            f"  {DIM}RAM Cold KV: nieaktywny (serwer wyłączony lub startuje) │ "
            f"RAM OS: wolne {avail_g:.1f}/{snap['mem_tot']:.0f} GiB │ Swap: {snap['swap_used']:.2f} GiB{RST}"
        )

    # Toast / busy status bar
    with state.lock:
        busy = state.busy_action
        toast = state.toast if time.monotonic() < state.toast_until else ""
    if busy:
        lines.append(f"  {YELLOW}{BOLD}⏳ {busy}...{RST}")
    elif toast:
        lines.append(f"  {GREEN}ℹ {trunc(toast, inner - 4)}{RST}")
    else:
        lines.append(f"  {DIM}Gotowy │ Swap: {snap['swap_used']:.2f} GiB │ EngineCore RSS: {snap['engine_rss']:.2f} GiB{RST}")

    # Log tabs header
    tabs = [
        ("1", "vLLM Log"),
        ("2", "Gateway Log"),
        ("3", "RAM-KV & Błędy"),
    ]
    tab_parts = []
    for idx, (k, name) in enumerate(tabs):
        if idx == state.log_tab:
            tab_parts.append(f"{BG_SEL}{BOLD}{WHITE} [{k}] {name} {RST}")
        else:
            tab_parts.append(f"{DIM} [{k}] {name} {RST}")
    follow_lbl = f"{GREEN}FOLLOW{RST}" if state.scroll_offset == 0 else f"{YELLOW}SCROLL +{state.scroll_offset}{RST}"
    lines.append(f"{GRAY}├{'─' * inner}┤{RST}")
    lines.append(f"  {''.join(tab_parts)}   {DIM}│{RST} {follow_lbl}   {DIM}[↑/↓ PgUp/PgDn] przewijaj  [l] less +F{RST}")

    # Reserve 2 rows at bottom for controls footer
    footer_lines = [
        f"{GRAY}└{'─' * inner}┘{RST}",
        (
            f" {BOLD}[s]{RST} Start  {BOLD}[x]{RST} Stop  {BOLD}[r]{RST} Restart  {BOLD}[g]{RST} Gateway  "
            f"{BOLD}[a]{RST} Attn({CYAN}{state.attn_mode}{RST})  {BOLD}[m]{RST} NVFP4({CYAN}{state.nvfp4_mode}{RST})  "
            f"{BOLD}[t]{RST} Test API  {BOLD}[n]{RST} nvidia-smi  {BOLD}[q]{RST} Wyjście"
        ),
    ]
    log_h = max(6, rows - len(lines) - len(footer_lines))

    # Fetch log content for selected tab
    if state.log_tab == 0:
        raw_log = read_tail_lines(VLLM_LOG, max_lines=500)
    elif state.log_tab == 1:
        raw_log = read_tail_lines(GATEWAY_LOG, max_lines=500)
    else:
        all_v = read_tail_lines(VLLM_LOG, max_lines=1000)
        raw_log = [
            ln for ln in all_v
            if any(
                kw in ln
                for kw in (
                    "DynamicRAM-KV",
                    "ERROR",
                    "WARNING",
                    "Traceback",
                    "Exception",
                    "Starting Muse-Glimmer",
                    "Application startup complete",
                    "Reserved anonymous dynamic RAM",
                    "Available KV cache memory",
                    "kv_offload",
                )
            )
        ] or ["(Brak ostrzeżeń/zdarzeń DynamicRAM-KV w logu)"]

    max_off = max(0, len(raw_log) - log_h)
    if state.scroll_offset > max_off:
        state.scroll_offset = max_off
    end_idx = len(raw_log) - state.scroll_offset
    start_idx = max(0, end_idx - log_h)
    visible = raw_log[start_idx:end_idx]

    for ln in visible:
        lines.append("  " + colorize_log_line(ln, w - 3))
    while len(lines) < rows - len(footer_lines):
        lines.append("")

    lines.extend(footer_lines)
    lines = lines[:rows]
    return "\033[H" + "\r\n".join(line + "\033[K" for line in lines) + "\033[J"


def spawn_action(state: PanelState, label: str, fn) -> None:
    with state.lock:
        if state.busy_action:
            state.toast = f"Poczekaj, trwa: {state.busy_action}"
            state.toast_until = time.monotonic() + 3.0
            return
        state.busy_action = label

    def _worker() -> None:
        try:
            msg = fn()
            state.set_toast(msg, duration=8.0)
        except Exception as e:
            state.set_toast(f"Błąd ({label}): {e}", duration=8.0)
        finally:
            with state.lock:
                state.busy_action = ""

    threading.Thread(target=_worker, daemon=True).start()


def read_key(fd: int) -> bytes:
    ch = os.read(fd, 1)
    if ch == b"\x1b":
        # Read escape sequence if immediately available (arrows / PgUp / PgDn)
        r, _, _ = select.select([fd], [], [], 0.02)
        if r:
            ch += os.read(fd, 8)
    return ch


def main() -> None:
    once = "--once" in sys.argv
    auto_action = None
    for flag in ("--start", "--restart", "--stop"):
        if flag in sys.argv:
            auto_action = flag

    state = PanelState()

    if auto_action == "--stop":
        print(stop_vllm())
        print(stop_gateway())
        return

    if once:
        snap = collect_snapshot(state)
        frame = render_frame(snap, state)
        sys.stdout.write(frame.replace("\033[H", "").replace("\033[J", "") + "\n")
        return

    if auto_action == "--restart":
        spawn_action(
            state,
            "Restart serwera Muse Glimmer",
            lambda: f"{start_vllm(state.attn_mode, state.nvfp4_mode, restart=True)} │ {start_gateway()}",
        )
    elif auto_action == "--start":
        spawn_action(
            state,
            "Start serwera Muse Glimmer",
            lambda: (
                f"{start_vllm(state.attn_mode, state.nvfp4_mode) if not find_vllm_pid() else f'vLLM :{VLLM_PORT} już działa'} │ {start_gateway()}"
            ),
        )

    fd = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd)
    resized = [False]

    def on_winch(_sig, _frame):
        resized[0] = True

    signal.signal(signal.SIGWINCH, on_winch)

    def enter_tui() -> None:
        tty.setcbreak(fd)
        sys.stdout.write("\033[?1049h\033[?25l\033[2J\033[H")
        sys.stdout.flush()

    def leave_tui() -> None:
        sys.stdout.write("\033[?25h\033[?1049l")
        sys.stdout.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)

    enter_tui()
    try:
        snap = collect_snapshot(state)
        # Sync initial desired modes to live process env if running
        if snap["live_env"]:
            state.attn_mode = snap["live_env"].get("MUSE_SM120_ATTN_MODE", state.attn_mode)
            state.nvfp4_mode = snap["live_env"].get("MUSE_NVFP4_MODE", state.nvfp4_mode)

        next_sample = 0.0
        while True:
            now = time.monotonic()
            if now >= next_sample or resized[0]:
                if now >= next_sample:
                    snap = collect_snapshot(state)
                    next_sample = time.monotonic() + 1.0
                resized[0] = False
                sys.stdout.write(render_frame(snap, state))
                sys.stdout.flush()

            wait = max(0.03, min(0.15, next_sample - time.monotonic()))
            rlist, _, _ = select.select([fd], [], [], wait)
            if not rlist:
                continue

            key = read_key(fd)
            if not key or key in (b"q", b"Q", b"\x03", b"\x04"):
                break
            elif key == b"1":
                state.log_tab = 0
                state.scroll_offset = 0
                resized[0] = True
            elif key == b"2":
                state.log_tab = 1
                state.scroll_offset = 0
                resized[0] = True
            elif key == b"3":
                state.log_tab = 2
                state.scroll_offset = 0
                resized[0] = True
            elif key in (b"\x1b[A", b"k"):  # Up
                state.scroll_offset += 2
                resized[0] = True
            elif key in (b"\x1b[B", b"j"):  # Down
                state.scroll_offset = max(0, state.scroll_offset - 2)
                resized[0] = True
            elif key == b"\x1b[5~":  # PgUp
                state.scroll_offset += 15
                resized[0] = True
            elif key == b"\x1b[6~":  # PgDn
                state.scroll_offset = max(0, state.scroll_offset - 15)
                resized[0] = True
            elif key in (b"G", b"\x1b[F"):  # End -> follow live
                state.scroll_offset = 0
                resized[0] = True
            elif key in (b"a", b"A"):
                i = (ATTN_MODES.index(state.attn_mode) + 1) % len(ATTN_MODES) if state.attn_mode in ATTN_MODES else 0
                state.attn_mode = ATTN_MODES[i]
                state.set_toast(f"Wybrano SM120 Attn = {state.attn_mode} (naciśnij [r] aby zrestartować i zastosować)")
                resized[0] = True
            elif key in (b"m", b"M"):
                i = (NVFP4_MODES.index(state.nvfp4_mode) + 1) % len(NVFP4_MODES) if state.nvfp4_mode in NVFP4_MODES else 0
                state.nvfp4_mode = NVFP4_MODES[i]
                state.set_toast(f"Wybrano NVFP4 = {state.nvfp4_mode} (naciśnij [r] aby zrestartować i zastosować)")
                resized[0] = True
            elif key in (b"s", b"S"):
                am, nm = state.attn_mode, state.nvfp4_mode
                spawn_action(
                    state,
                    f"Start vLLM ({nm}/{am}) + Gateway",
                    lambda am=am, nm=nm: (
                        f"{start_vllm(am, nm) if not find_vllm_pid() else f'vLLM :{VLLM_PORT} już działa'} │ {start_gateway()}"
                    ),
                )
                resized[0] = True
            elif key in (b"r", b"R"):
                am, nm = state.attn_mode, state.nvfp4_mode
                state.log_tab = 0
                state.scroll_offset = 0
                spawn_action(
                    state,
                    f"Restart vLLM ({nm}/{am})",
                    lambda am=am, nm=nm: f"{start_vllm(am, nm, restart=True)} │ {start_gateway()}",
                )
                resized[0] = True
            elif key in (b"x", b"X"):
                spawn_action(
                    state,
                    "Zatrzymywanie vLLM + Gateway",
                    lambda: f"{stop_vllm()} │ {stop_gateway()}",
                )
                resized[0] = True
            elif key in (b"g", b"G"):
                if key == b"g":
                    spawn_action(
                        state,
                        "Przełączanie Gateway :8006",
                        lambda: stop_gateway() if find_gateway_pid() else start_gateway(),
                    )
                    resized[0] = True
            elif key in (b"t", b"T"):
                with state.lock:
                    if not state.busy_action:
                        state.busy_action = "Test API (ping + pomiar TTFT / tok/s)"
                        threading.Thread(target=run_api_probe, args=(state,), daemon=True).start()
                resized[0] = True
            elif key in (b"l", b"L"):
                target_log = GATEWAY_LOG if state.log_tab == 1 else VLLM_LOG
                leave_tui()
                try:
                    if shutil.which("less"):
                        subprocess.call(["less", "+F", "-R", str(target_log)])
                    else:
                        subprocess.call(["tail", "-n", "120", "-f", str(target_log)])
                except KeyboardInterrupt:
                    pass
                finally:
                    enter_tui()
                    next_sample = 0.0
            elif key in (b"n", b"N"):
                smi_sh = Path.home() / ".local" / "bin" / "nvidia-smi.sh"
                if smi_sh.exists():
                    leave_tui()
                    try:
                        subprocess.call([str(smi_sh)])
                    except KeyboardInterrupt:
                        pass
                    finally:
                        enter_tui()
                        next_sample = 0.0
    except KeyboardInterrupt:
        pass
    finally:
        leave_tui()


if __name__ == "__main__":
    main()
