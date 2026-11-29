"""Shared utilities: logging, command execution, hardware detection, and config helpers."""

from __future__ import annotations

import copy
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "input"
WORK_DIR = PROJECT_ROOT / "work"
OUTPUT_DIR = PROJECT_ROOT / "output"
ASSETS_DIR = PROJECT_ROOT / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
PRESETS_DIR = ASSETS_DIR / "presets"


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure structured stderr logging for the video pipeline."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    return logging.getLogger("video_pipeline")


logger = logging.getLogger("video_pipeline")


def run_cmd(
    cmd: list[str],
    *,
    check: bool = True,
    capture_output: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess command with clear stderr diagnostics on failure."""
    logger.debug("Running command: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=capture_output,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if check and proc.returncode != 0:
        stderr_tail = "\n".join((proc.stderr or "").splitlines()[-25:])
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"--- stderr (last 25 lines) ---\n{stderr_tail}"
        )
    return proc


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a filesystem path for use inside an FFmpeg filter argument."""
    raw = str(Path(path).resolve())
    escaped = (
        raw.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )
    return escaped


def get_total_ram_gb() -> float:
    """Return total system RAM in GiB."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024**3), 2)
    except (ValueError, OSError, AttributeError):
        return 0.0


def detect_hardware() -> dict[str, Any]:
    """Detect OS, CPU, RAM, disk, GPU encoders, container mode, and Whisper defaults."""
    cpu_count = os.cpu_count() or 1
    ram_gb = get_total_ram_gb()
    disk = shutil.disk_usage(PROJECT_ROOT)
    disk_free_gb = round(disk.free / (1024**3), 2)
    disk_total_gb = round(disk.total / (1024**3), 2)

    # Detect NVIDIA CUDA / NVENC
    has_cuda = False
    gpu_name = None
    vram_gb = 0.0
    if shutil.which("nvidia-smi"):
        proc = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            gpu_name = parts[0]
            if len(parts) > 1 and parts[1].isdigit():
                vram_gb = round(int(parts[1]) / 1024.0, 2)
            has_cuda = True

    # Detect VAAPI / VideoToolbox
    has_vaapi = bool(list(Path("/dev/dri").glob("renderD*"))) if Path("/dev/dri").exists() else False
    has_videotoolbox = platform.system() == "Darwin"

    # Detect remote/cloud container environment
    hostname = platform.node()
    is_container = (
        Path("/.dockerenv").exists()
        or os.path.exists("/opt/antigravity")
        or "devbox" in hostname.lower()
    )

    # Select optimal faster-whisper device, compute_type, and default model
    if has_cuda:
        whisper_device = "cuda"
        whisper_compute_type = "float16"
        whisper_default_model = "medium" if vram_gb >= 5.0 else "small"
    else:
        whisper_device = "cpu"
        whisper_compute_type = "int8"
        whisper_default_model = "medium" if ram_gb >= 12.0 else "small"

    return {
        "os": platform.platform(),
        "system": platform.system(),
        "arch": platform.machine(),
        "hostname": hostname,
        "runtime_type": "remote_cloud_vm" if is_container else "local_workspace",
        "cpu_cores": cpu_count,
        "ram_total_gb": ram_gb,
        "disk_total_gb": disk_total_gb,
        "disk_free_gb": disk_free_gb,
        "gpu": {
            "cuda": has_cuda,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "vaapi": has_vaapi,
            "videotoolbox": has_videotoolbox,
        },
        "whisper": {
            "device": whisper_device,
            "compute_type": whisper_compute_type,
            "default_model": whisper_default_model,
        },
    }


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a deep copy of base."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_preset(preset_name_or_path: str) -> dict[str, Any]:
    """Load a preset JSON file by short name (from assets/presets/) or path."""
    candidate = Path(preset_name_or_path)
    if not candidate.exists():
        if not preset_name_or_path.endswith(".json"):
            candidate = PRESETS_DIR / f"{preset_name_or_path}.json"
        else:
            candidate = PRESETS_DIR / preset_name_or_path
    if not candidate.exists():
        available = sorted(p.stem for p in PRESETS_DIR.glob("*.json"))
        raise FileNotFoundError(
            f"Preset '{preset_name_or_path}' not found. Available presets: {available}"
        )
    with open(candidate, encoding="utf-8") as fh:
        return json.load(fh)
