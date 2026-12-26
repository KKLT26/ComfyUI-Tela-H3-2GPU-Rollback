#!/usr/bin/env python3
"""Reusable ComfyUI 2-Pass SelfLift Benchmark Harness for MiniMax H3 (v0.5.1).

Fixes log bleed-in, step regex parsing (`prep`/`ref`/`eval`/`res`/`attn`),
Remote VAE proxy parsing (`server_ms`/`wall_ms`/`parallel`), tighter polling,
and supports optional same-engine `1x GPU Tela Fold` control alongside Native
and 2-GPU TP2/SP2 configurations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

_STEP_RE = re.compile(
    r"\[TelaBridge\]\s+step=(\d+)/(\d+)\s+(TP|SP)=(\d+)\(([^,)]+)(?:,([^)]+))?\)\s+"
    r"sigma=([0-9.]+)->([0-9.]+)\s+shape=([^\s]+)\s+rows=(\d+)\s+"
    r"wall=([0-9.]+)ms\s+\(prep=([0-9.?]+)ms\s+ref=([0-9.?]+)ms\s+eval=([0-9.?]+)ms\s+res=([^\s)]+)"
    r"(?:\s+attn=([^\s)]+))?\)"
)
_VAE_PROXY_RE = re.compile(
    r"\[TelaBridge\]\s+Remote VAE decode OK:.*?parallel=([^\s]+)\s+"
    r"server_ms=([0-9.?]+)\s+wall_ms=([0-9.]+)\s+dtype=([^\s]+)"
)
_PROMPT_EXEC_RE = re.compile(r"Prompt executed in ([0-9.]+) seconds")
_VAE_CPP_RE = re.compile(r"\[tela:vae\].*")
_PARK_RE = re.compile(r"\[TelaBridge\]\s+Parked tela serve VRAM")


def _safe_float(raw: str | None) -> float | None:
    if raw is None or raw == "?":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def isolate_current_prompt_log(raw_slice: str) -> str:
    """Slice ComfyUI log output strictly from the last `got prompt` boundary.

    Prevents trailing lines from a previous run (`Prompt executed in ...` or
    earlier `[TelaBridge]` steps) from contaminating the current run's metrics.
    """
    matches = list(re.finditer(r"(?:^|\n)[^\n]*\bgot prompt\b", raw_slice))
    if not matches:
        return raw_slice
    # Use the first `got prompt` in the newly appended slice if only one prompt was queued;
    # if a previous prompt's tail preceded it, this drops everything before `got prompt`.
    start = matches[-1].start()
    return raw_slice[start:].lstrip("\r\n")


def parse_logs_slice(comfy_slice: str, tela_slice: str = "") -> dict[str, Any]:
    """Parse isolated ComfyUI + optional Tela server logs into structured metrics."""
    isolated = isolate_current_prompt_log(comfy_slice)
    prompt_exec = _PROMPT_EXEC_RE.findall(isolated)

    steps: list[dict[str, Any]] = []
    for m in _STEP_RE.finditer(isolated):
        steps.append(
            {
                "step": int(m.group(1)),
                "total_steps": int(m.group(2)),
                "parallel": m.group(3).lower(),
                "world": int(m.group(4)),
                "transport": m.group(5),
                "devs": m.group(6) or "",
                "sigma": float(m.group(7)),
                "sigma_next": float(m.group(8)),
                "shape": m.group(9),
                "rows": int(m.group(10)),
                "wall_ms": float(m.group(11)),
                "prep_ms": _safe_float(m.group(12)),
                "ref_ms": _safe_float(m.group(13)),
                "eval_ms": _safe_float(m.group(14)),
                "res": m.group(15),
                "attn_mode": m.group(16) or "",
            }
        )

    vae_matches = list(_VAE_PROXY_RE.finditer(isolated))
    vae_parallel = ""
    vae_server_s: float | None = None
    vae_wall_s: float | None = None
    vae_dtype = ""
    if vae_matches:
        vm = vae_matches[-1]
        vae_parallel = vm.group(1)
        srv_ms = _safe_float(vm.group(2))
        vae_server_s = round(srv_ms / 1000.0, 2) if srv_ms is not None else None
        vae_wall_s = round(float(vm.group(3)) / 1000.0, 2)
        vae_dtype = vm.group(4)

    vae_cpp_hits = _VAE_CPP_RE.findall(tela_slice) if tela_slice else []
    park_count = len(_PARK_RE.findall(isolated))

    total_wall_ms = sum(s["wall_ms"] for s in steps)
    total_prep_ms = sum(s["prep_ms"] or 0.0 for s in steps)
    total_eval_ms = sum(s["eval_ms"] or 0.0 for s in steps)
    residency = steps[-1]["res"] if steps else ""

    # Split 2-Pass SelfLift stats when two passes exist (e.g. total_steps=8 then total_steps=4).
    pass1_steps: list[dict[str, Any]] = []
    pass2_steps: list[dict[str, Any]] = []
    in_pass2 = False
    for idx, s in enumerate(steps):
        if idx > 0 and s["step"] == 1:
            in_pass2 = True
        if in_pass2:
            pass2_steps.append(s)
        else:
            pass1_steps.append(s)

    def _sum_ms(arr: list[dict[str, Any]], key: str) -> float | None:
        if not arr:
            return None
        return round(sum(float(x.get(key) or 0.0) for x in arr) / 1000.0, 2)

    return {
        "prompt_executed_s": float(prompt_exec[-1]) if prompt_exec else None,
        "eval_steps": len(steps),
        "dit_wall_s": round(total_wall_ms / 1000.0, 2) if steps else None,
        "dit_prep_s": round(total_prep_ms / 1000.0, 2) if steps else None,
        "dit_eval_s": round(total_eval_ms / 1000.0, 2) if steps else None,
        "pass1_wall_s": _sum_ms(pass1_steps, "wall_ms"),
        "pass1_eval_s": _sum_ms(pass1_steps, "eval_ms"),
        "pass2_wall_s": _sum_ms(pass2_steps, "wall_ms"),
        "pass2_eval_s": _sum_ms(pass2_steps, "eval_ms"),
        "residency": residency,
        "park_count": park_count,
        "vae_parallel": vae_parallel,
        "vae_server_s": vae_server_s,
        "vae_wall_s": vae_wall_s,
        "vae_dtype": vae_dtype,
        "vae_cpp_log": vae_cpp_hits[-1].strip() if vae_cpp_hits else "",
        "steps": steps,
    }


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_prompt_completion(
    comfy_url: str,
    prompt_id: str,
    *,
    poll_interval_s: float = 0.25,
    timeout_s: float = 2400.0,
) -> tuple[dict[str, Any], float]:
    """Poll `/history/{prompt_id}` at low jitter (`0.25s`) until finished."""
    t0 = time.perf_counter()
    while True:
        hist = http_json(f"{comfy_url.rstrip('/')}/history/{prompt_id}", timeout=30.0)
        if prompt_id in hist:
            return hist[prompt_id], time.perf_counter() - t0
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError(f"Timeout waiting for ComfyUI prompt {prompt_id}")
        time.sleep(poll_interval_s)


def replay_directory(bench_dir: Path, out_csv: Path | None = None) -> list[dict[str, Any]]:
    """Re-parse an archived directory of `*_comfy.log` files for clean auditing."""
    rows: list[dict[str, Any]] = []
    for log_path in sorted(bench_dir.glob("*_comfy.log")):
        stem = log_path.name[: -len("_comfy.log")]
        tela_path = bench_dir / f"{stem}_tela.log"
        comfy_txt = log_path.read_text(encoding="utf-8", errors="replace")
        tela_txt = tela_path.read_text(encoding="utf-8", errors="replace") if tela_path.exists() else ""
        parsed = parse_logs_slice(comfy_txt, tela_txt)
        mp4s = sorted(bench_dir.glob(f"{stem}*.mp4"))
        sha = hashlib.sha256(mp4s[0].read_bytes()).hexdigest()[:12] if mp4s else ""
        rec = {
            "run": stem,
            "prompt_executed_s": parsed["prompt_executed_s"],
            "eval_steps": parsed["eval_steps"],
            "dit_wall_s": parsed["dit_wall_s"],
            "dit_prep_s": parsed["dit_prep_s"],
            "dit_eval_s": parsed["dit_eval_s"],
            "pass1_wall_s": parsed["pass1_wall_s"],
            "pass2_wall_s": parsed["pass2_wall_s"],
            "residency": parsed["residency"],
            "park_count": parsed["park_count"],
            "vae_parallel": parsed["vae_parallel"],
            "vae_server_s": parsed["vae_server_s"],
            "vae_wall_s": parsed["vae_wall_s"],
            "mp4_sha12": sha,
        }
        rows.append(rec)

    if out_csv and rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="ComfyUI 2-Pass Tela benchmark log replayer / parser")
    ap.add_argument("--replay-dir", type=Path, required=True, help="Directory containing *_comfy.log archives")
    ap.add_argument("--out-csv", type=Path, default=None, help="Optional output CSV path")
    args = ap.parse_args()
    rows = replay_directory(args.replay_dir, args.out_csv)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
