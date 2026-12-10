"""Hardware profiling with validated, cached settings."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

PROFILE_PATH = Path.home() / ".bitrag" / "hardware_profile.json"


def _detect_gpu_layers() -> tuple[int, str]:
    """Detect GPU offload support without crashing on unusual systems."""
    try:
        system = platform.system()
        machine = platform.machine().lower()

        if system == "Darwin" and ("arm" in machine or "aarch64" in machine):
            return -1, "Apple Silicon (Metal unified memory)"

        offload = False
        try:
            import llama_cpp

            if hasattr(llama_cpp, "llama_supports_gpu_offload"):
                if not llama_cpp.llama_supports_gpu_offload():
                    return 0, "CPU-only llama.cpp build"
                offload = True
        except Exception:
            return 0, "CPU fallback"

        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if output:
                parts = [part.strip() for part in output.splitlines()[0].split(",")]
                if len(parts) >= 2:
                    name = parts[0]
                    vram_gb = float(parts[1]) / 1024.0
                    if vram_gb >= 6.0:
                        return -1, f"{name} ({vram_gb:.1f} GB VRAM - full offload)"
                    if vram_gb >= 2.0:
                        return 16, f"{name} ({vram_gb:.1f} GB VRAM - partial offload)"
        except Exception:
            pass
        if offload:
            return -1, "Non-NVIDIA GPU offload available (full offload attempted)"
    except Exception:
        pass
    return 0, "Integrated/shared memory graphics (CPU mode)"


def _cached_profile() -> dict | None:
    if not PROFILE_PATH.is_file():
        return None
    try:
        data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        n_threads = int(data["n_threads"])
        n_ctx = int(data["n_ctx"])
        n_batch = int(data["n_batch"])
        n_gpu_layers = int(data["n_gpu_layers"])
        quantize_kv = data["quantize_kv"]
        use_mmap = data["use_mmap"]
    except (KeyError, TypeError, ValueError):
        return None
    if not (1 <= n_threads <= 512 and 256 <= n_ctx <= 131_072):
        return None
    if not (1 <= n_batch <= 8_192):
        return None
    if not (-1 <= n_gpu_layers <= 10_000):
        return None
    if not isinstance(quantize_kv, bool) or not isinstance(use_mmap, bool):
        return None
    data.update(
        n_threads=n_threads,
        n_ctx=n_ctx,
        n_batch=n_batch,
        n_gpu_layers=n_gpu_layers,
    )
    return data


def detect_hardware(force_refresh: bool = False) -> dict:
    """Profile the host once and cache a validated tuning profile."""
    if not force_refresh:
        cached = _cached_profile()
        if cached is not None:
            return cached

    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or max(2, (os.cpu_count() or 4) // 2)
        logical = psutil.cpu_count(logical=True) or physical
        memory = psutil.virtual_memory()
        total_ram_gb = round(memory.total / (1024 ** 3), 1)
        available_ram_gb = round(memory.available / (1024 ** 3), 1)
    except Exception:
        physical = max(2, (os.cpu_count() or 4) // 2)
        logical = os.cpu_count() or physical
        total_ram_gb = 8.0
        available_ram_gb = 4.0

    gpu_layers, accelerator = _detect_gpu_layers()

    if total_ram_gb <= 8.5:
        tier = "Constrained edge (<=8 GB RAM)"
        n_ctx, n_batch, quantize_kv = 2_048, 256, True
    elif total_ram_gb <= 16.5:
        tier = "Standard laptop (16 GB RAM)"
        n_ctx, n_batch, quantize_kv = 4_096, 512, True
    else:
        tier = "Workstation (32+ GB RAM)"
        n_ctx, n_batch, quantize_kv = 8_192, 1_024, False

    profile = {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "tier": tier,
        "physical_cores": max(1, int(physical)),
        "logical_cores": max(1, int(logical)),
        "total_ram_gb": total_ram_gb,
        "avail_ram_gb": available_ram_gb,
        "accelerator": accelerator,
        "n_threads": max(1, int(physical)),
        "n_ctx": n_ctx,
        "n_batch": n_batch,
        "n_gpu_layers": gpu_layers,
        "quantize_kv": quantize_kv,
        "use_mmap": True,
    }

    try:
        PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp = PROFILE_PATH.with_suffix(".tmp")
        temp.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        os.replace(temp, PROFILE_PATH)
    except OSError:
        pass
    return profile
