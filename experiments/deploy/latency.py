"""E4 latency core (PROTOCOL §5.4): batch 1, 50 warm-up + 500 timed frames.

The timed call is the deployed per-frame path, ``spectrum_live.inference.engine.InferenceEngine.infer``
with enhancement and thermal off: letterbox pre-processing, the network, post-processing (one-to-one
head or NMS), host transfer, and for segmentation models mask -> polygon extraction plus outline
simplification. Frames are decoded into memory beforehand, so disk I/O is excluded. Run one backend
per fresh process so that ``ru_maxrss`` is that backend's peak resident memory.
"""
from __future__ import annotations

import os
import platform
import resource
import subprocess
import time

import numpy as np

N_WARMUP = 50
N_TIMED = 500


def machine_state() -> dict:
    """Load and thermal state recorded with every latency measurement."""
    try:
        therm = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
        speed = next((int(l.split("=")[1]) for l in therm.splitlines() if "CPU_Speed_Limit" in l), -1)
    except Exception:
        speed = -1
    return {"load1": os.getloadavg()[0], "cpu_speed_limit": speed}


def is_idle(max_load1: float = 3.0) -> tuple[bool, str]:
    """PROTOCOL §5.4 timings require an otherwise idle machine (no training queue, low load)."""
    busy = subprocess.run(["pgrep", "-f", "experiments.train.queue"], capture_output=True).returncode == 0
    load = os.getloadavg()[0]
    if busy:
        return False, "training queue is running"
    if load > max_load1:
        return False, f"1-min load average {load:.2f} > {max_load1}"
    return True, ""


def _sync(device: str) -> None:
    if device == "mps":
        import torch
        torch.mps.synchronize()


def time_engine(engine, frames: list[np.ndarray], device: str) -> dict:
    """Time ``engine.infer`` on ``N_WARMUP`` + ``N_TIMED`` frames (cycled if fewer are given)."""
    assert frames, "no frames"
    seq = [frames[i % len(frames)] for i in range(N_WARMUP + N_TIMED)]
    mps_peak = 0
    for im in seq[:N_WARMUP]:
        engine.infer(im)
    _sync(device)
    before = machine_state()
    lat = np.empty(N_TIMED)
    n_det = np.empty(N_TIMED)
    t_start = time.perf_counter()
    for k, im in enumerate(seq[N_WARMUP:]):
        t0 = time.perf_counter()
        dets = engine.infer(im)
        _sync(device)
        lat[k] = (time.perf_counter() - t0) * 1e3
        n_det[k] = len(dets)
        if device == "mps":
            import torch
            mps_peak = max(mps_peak, torch.mps.driver_allocated_memory())
    wall = time.perf_counter() - t_start
    after = machine_state()
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    rss_mb = maxrss / 2 ** 20 if platform.system() == "Darwin" else maxrss / 2 ** 10
    return {
        "latency_ms_median": float(np.median(lat)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "latency_ms_p99": float(np.percentile(lat, 99)),
        "latency_ms_mean": float(lat.mean()),
        "throughput_fps": N_TIMED / wall,
        "peak_mem_mb": rss_mb,
        **({"mps_driver_peak_mb": mps_peak / 2 ** 20} if device == "mps" else {}),
        "detections_per_frame": float(n_det.mean()),
        "load1_before": before["load1"], "load1_after": after["load1"],
        "cpu_speed_limit_before": before["cpu_speed_limit"], "cpu_speed_limit_after": after["cpu_speed_limit"],
        "n_warmup": N_WARMUP, "n_timed": N_TIMED,
    }
