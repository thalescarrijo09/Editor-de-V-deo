"""Broadcast-grade audio processing, EBU R128 loudnorm, and BGM sidechain ducking."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from scripts.probe import probe_media
from scripts.utils import run_cmd

logger = logging.getLogger("video_pipeline.audio")

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def _build_pre_chain(audio_config: dict[str, Any]) -> list[str]:
    """Build voice preprocessing chain before loudness normalization."""
    filters: list[str] = []

    hp_hz = audio_config.get("highpass_hz", 80)
    if hp_hz and hp_hz > 0:
        filters.append(f"highpass=f={hp_hz}")

    if audio_config.get("denoise", False):
        # Gentle FFT denoiser to tame room hiss without metallic voice artifacts
        filters.append("afftdn=nf=-25:tn=1")

    if audio_config.get("compress", True):
        # Subtle broadcast speech compression
        filters.append("acompressor=threshold=-20dB:ratio=3:attack=10:release=120:makeup=2")

    return filters


def _measure_loudnorm(
    input_path: Path,
    pre_filters: list[str],
    *,
    target_lufs: float,
    true_peak: float,
    lra: float,
) -> dict[str, str] | None:
    """Run pass 1 of EBU R128 loudnorm to measure integrated loudness statistics."""
    chain = list(pre_filters)
    chain.append(f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:print_format=json")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(input_path),
        "-vn",
        "-af",
        ",".join(chain),
        "-f",
        "null",
        "-",
    ]
    proc = run_cmd(cmd, check=False)
    if proc.returncode != 0:
        return None
    matches = _LOUDNORM_JSON_RE.findall(proc.stderr or "")
    if not matches:
        return None
    try:
        stats = json.loads(matches[-1])
        # Guard against unmeasurable/silent inputs (-inf)
        for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
            val = str(stats.get(key, ""))
            if "inf" in val.lower() or "nan" in val.lower() or not val:
                return None
        return stats
    except (json.JSONDecodeError, ValueError):
        return None


def build_voice_filter_chain(
    input_path: Path,
    audio_config: dict[str, Any],
    *,
    two_pass: bool = True,
) -> str:
    """Build complete voice processing FFmpeg audio filter string."""
    filters = _build_pre_chain(audio_config)
    ln_cfg = audio_config.get("loudnorm", {})
    if ln_cfg.get("enabled", True):
        target_lufs = float(ln_cfg.get("target_lufs", -14.0))
        true_peak = float(ln_cfg.get("true_peak", -1.0))
        lra = float(ln_cfg.get("lra", 11.0))

        stats = (
            _measure_loudnorm(
                input_path,
                filters,
                target_lufs=target_lufs,
                true_peak=true_peak,
                lra=lra,
            )
            if two_pass
            else None
        )
        if stats:
            logger.info(
                "EBU R128 pass 1 measured: I=%s LUFS, TP=%s dBTP, LRA=%s LU -> normalizing to %.1f LUFS.",
                stats["input_i"],
                stats["input_tp"],
                stats["input_lra"],
                target_lufs,
            )
            filters.append(
                f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true:print_format=summary"
            )
        else:
            logger.info(
                "Using single-pass EBU R128 loudnorm (target %.1f LUFS, TP %.1f dBTP, LRA %.1f).",
                target_lufs,
                true_peak,
                lra,
            )
            filters.append(f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}")

    sample_rate = int(audio_config.get("sample_rate", 48000))
    filters.append(f"aresample={sample_rate}")
    return ",".join(filters)


def process_audio(
    input_path: Path | str,
    output_path: Path | str,
    audio_config: dict[str, Any],
    *,
    bg_music_path: Path | str | None = None,
    bg_music_volume: float = 0.18,
    ducking: bool = True,
    replace_audio_path: Path | str | None = None,
) -> Path:
    """Process video's audio track (voice cleanup + loudnorm + optional BGM ducking or replacement).

    Video stream is stream-copied (`-c:v copy`) for zero quality loss and high speed.
    """
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    info = probe_media(src)

    sample_rate = int(audio_config.get("sample_rate", 48000))
    bitrate = str(audio_config.get("bitrate", "192k"))

    # Case 1: Complete audio track replacement
    if replace_audio_path is not None:
        rep_path = Path(replace_audio_path)
        if not rep_path.exists():
            raise FileNotFoundError(f"Replacement audio file not found: {rep_path}")
        logger.info("Replacing audio track with '%s' (duration %.2fs).", rep_path.name, info.duration)

        ln_cfg = audio_config.get("loudnorm", {})
        if ln_cfg.get("enabled", True):
            t_lufs = float(ln_cfg.get("target_lufs", -14.0))
            t_tp = float(ln_cfg.get("true_peak", -1.0))
            t_lra = float(ln_cfg.get("lra", 11.0))
            af = (
                f"atrim=0:{info.duration:.6f},asetpts=PTS-STARTPTS,"
                f"loudnorm=I={t_lufs}:TP={t_tp}:LRA={t_lra},aresample={sample_rate}"
            )
        else:
            af = f"atrim=0:{info.duration:.6f},asetpts=PTS-STARTPTS,aresample={sample_rate}"

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            str(src),
            "-stream_loop",
            "-1",
            "-i",
            str(rep_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-af",
            af,
            "-c:a",
            "aac",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-b:a",
            bitrate,
            "-shortest",
            str(dst),
        ]
        run_cmd(cmd)
        return dst

    # Case 2: Standard voice broadcast processing (+ optional background music with sidechain ducking)
    voice_chain = build_voice_filter_chain(src, audio_config, two_pass=True)

    if bg_music_path is None:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-c:v",
            "copy",
            "-af",
            voice_chain,
            "-c:a",
            "aac",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-b:a",
            bitrate,
            str(dst),
        ]
        run_cmd(cmd)
        return dst

    bgm_path = Path(bg_music_path)
    if not bgm_path.exists():
        raise FileNotFoundError(f"Background music file not found: {bgm_path}")

    logger.info(
        "Mixing background music '%s' (volume=%.2f, sidechain_ducking=%s).",
        bgm_path.name,
        bg_music_volume,
        ducking,
    )

    if ducking:
        filter_complex = (
            f"[0:a]{voice_chain},asplit=2[voice_mix][voice_sc];"
            f"[1:a]atrim=0:{info.duration:.6f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates={sample_rate}:channel_layouts=stereo,"
            f"volume={bg_music_volume:.3f}[bgm_base];"
            f"[bgm_base][voice_sc]sidechaincompress=threshold=0.03:ratio=6:attack=30:release=350[bgm_ducked];"
            f"[voice_mix][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"alimiter=limit=0.95[aout]"
        )
    else:
        filter_complex = (
            f"[0:a]{voice_chain}[voice_mix];"
            f"[1:a]atrim=0:{info.duration:.6f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates={sample_rate}:channel_layouts=stereo,"
            f"volume={bg_music_volume:.3f}[bgm_base];"
            f"[voice_mix][bgm_base]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            f"alimiter=limit=0.95[aout]"
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(src),
        "-stream_loop",
        "-1",
        "-i",
        str(bgm_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-b:a",
        bitrate,
        str(dst),
    ]
    run_cmd(cmd)
    return dst
