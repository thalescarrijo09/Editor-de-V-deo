#!/usr/bin/env python3
"""Environment diagnostics for the automated video editing workspace."""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils import FONTS_DIR, PRESETS_DIR, detect_hardware, run_cmd

PT_BR_REQUIRED_CHARS = "áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ"
REQUIRED_ENCODERS = ["libx264", "aac"]
REQUIRED_FILTERS = [
    "ass",
    "subtitles",
    "silencedetect",
    "loudnorm",
    "acompressor",
    "highpass",
    "xfade",
    "acrossfade",
    "zoompan",
    "sidechaincompress",
]
REQUIRED_LIBS = ["--enable-libass", "--enable-libfreetype", "--enable-libfontconfig"]


def _check_ffmpeg() -> dict[str, Any]:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        return {"ok": False, "error": "ffmpeg or ffprobe not found in PATH"}

    v_ffmpeg = run_cmd(["ffmpeg", "-version"]).stdout
    v_ffprobe = run_cmd(["ffprobe", "-version"]).stdout
    ffmpeg_ver = v_ffmpeg.splitlines()[0].strip()
    ffprobe_ver = v_ffprobe.splitlines()[0].strip()

    libs_status = {flag: (flag in v_ffmpeg) for flag in REQUIRED_LIBS}

    encoders_out = run_cmd(["ffmpeg", "-hide_banner", "-encoders"]).stdout
    encoders_status = {
        enc: bool(re.search(rf"\b{re.escape(enc)}\b", encoders_out))
        for enc in REQUIRED_ENCODERS
    }

    filters_out = run_cmd(["ffmpeg", "-hide_banner", "-filters"]).stdout
    filters_status = {
        flt: bool(re.search(rf"\b{re.escape(flt)}\b", filters_out))
        for flt in REQUIRED_FILTERS
    }

    all_ok = (
        all(libs_status.values())
        and all(encoders_status.values())
        and all(filters_status.values())
    )
    return {
        "ok": all_ok,
        "ffmpeg_path": ffmpeg_bin,
        "ffprobe_path": ffprobe_bin,
        "ffmpeg_version": ffmpeg_ver,
        "ffprobe_version": ffprobe_ver,
        "libraries": libs_status,
        "encoders": encoders_status,
        "filters": filters_status,
    }


def _check_fonts() -> dict[str, Any]:
    from fontTools.ttLib import TTFont

    font_files = sorted(
        p for p in FONTS_DIR.glob("*") if p.suffix.lower() in (".ttf", ".otf")
    )
    ttf_count = sum(1 for p in font_files if p.suffix.lower() == ".ttf")

    results: list[dict[str, Any]] = []
    for fpath in font_files:
        try:
            font = TTFont(str(fpath))
            cmap = font.getBestCmap() or {}
            missing = [ch for ch in PT_BR_REQUIRED_CHARS if ord(ch) not in cmap]
            results.append(
                {
                    "file": fpath.name,
                    "format": fpath.suffix.lower().lstrip("."),
                    "pt_br_glyphs_ok": len(missing) == 0,
                    "missing_chars": missing,
                }
            )
            font.close()
        except Exception as exc:
            results.append(
                {
                    "file": fpath.name,
                    "pt_br_glyphs_ok": False,
                    "error": str(exc),
                }
            )

    ok = ttf_count >= 2 and all(r.get("pt_br_glyphs_ok") for r in results)
    return {
        "ok": ok,
        "fonts_dir": str(FONTS_DIR),
        "ttf_count": ttf_count,
        "total_fonts": len(results),
        "fonts": results,
    }


def _check_presets() -> dict[str, Any]:
    expected = ["vertical_reels_9x16.json", "horizontal_youtube_16x9.json"]
    found = {}
    for name in expected:
        p = PRESETS_DIR / name
        if p.exists():
            try:
                json.loads(p.read_text(encoding="utf-8"))
                found[name] = True
            except json.JSONDecodeError:
                found[name] = False
        else:
            found[name] = False
    return {"ok": all(found.values()), "presets": found}


def _check_python_and_whisper(init_model: bool, model_override: str | None) -> dict[str, Any]:
    import ctranslate2
    import faster_whisper
    import fontTools
    import onnxruntime

    hw = detect_hardware()["whisper"]
    model_name = model_override or hw["default_model"]

    result: dict[str, Any] = {
        "ok": True,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "packages": {
            "faster_whisper": getattr(faster_whisper, "__version__", "installed"),
            "ctranslate2": getattr(ctranslate2, "__version__", "installed"),
            "onnxruntime": getattr(onnxruntime, "__version__", "installed"),
            "fontTools": getattr(fontTools, "__version__", "installed"),
        },
        "whisper_config": {
            "device": hw["device"],
            "compute_type": hw["compute_type"],
            "selected_model": model_name,
            "vad_filter": True,
            "word_timestamps": True,
        },
    }

    if init_model:
        try:
            model = faster_whisper.WhisperModel(
                model_name,
                device=hw["device"],
                compute_type=hw["compute_type"],
            )
            result["whisper_model_init"] = {
                "ok": True,
                "model": model_name,
                "is_multilingual": bool(getattr(model.model, "is_multilingual", True)),
            }
        except Exception as exc:
            result["ok"] = False
            result["whisper_model_init"] = {"ok": False, "error": str(exc)}

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate video editing workspace environment.")
    parser.add_argument(
        "--init-whisper",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download/initialize faster-whisper model to verify end-to-end readiness.",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=None,
        help="Override Whisper model to validate (defaults to hardware-selected model).",
    )
    args = parser.parse_args()

    hardware = detect_hardware()
    ffmpeg_res = _check_ffmpeg()
    fonts_res = _check_fonts()
    presets_res = _check_presets()
    py_res = _check_python_and_whisper(args.init_whisper, args.whisper_model)

    overall_ok = all(
        section.get("ok", False)
        for section in (ffmpeg_res, fonts_res, presets_res, py_res)
    )

    report = {
        "overall_ok": overall_ok,
        "hardware": hardware,
        "ffmpeg": ffmpeg_res,
        "fonts": fonts_res,
        "presets": presets_res,
        "python_whisper": py_res,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
