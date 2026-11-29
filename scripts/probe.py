"""Media inspection via ffprobe and VFR-to-CFR normalization."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from scripts.utils import run_cmd

logger = logging.getLogger("video_pipeline.probe")


@dataclass
class MediaInfo:
    """Structured metadata extracted from ffprobe."""

    path: str
    duration: float
    size_bytes: int
    width: int
    height: int
    fps: float
    avg_frame_rate: str
    r_frame_rate: str
    is_vfr: bool
    pix_fmt: str
    video_codec: str
    has_audio: bool
    audio_codec: str | None
    audio_sample_rate: int | None
    audio_channels: int | None
    bit_rate: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_fraction(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    try:
        return float(Fraction(rate_str))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _detect_vfr(video_stream: dict[str, Any]) -> bool:
    avg_fps = _parse_fraction(video_stream.get("avg_frame_rate"))
    r_fps = _parse_fraction(video_stream.get("r_frame_rate"))
    if avg_fps <= 0.0 or r_fps <= 0.0:
        return True
    # More than 1.5% divergence between nominal and average FPS indicates VFR footage
    rel_diff = abs(avg_fps - r_fps) / max(avg_fps, r_fps)
    return rel_diff > 0.015


def probe_media(path: Path | str) -> MediaInfo:
    """Inspect a media file using ffprobe and return structured MediaInfo."""
    media_path = Path(path)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(media_path),
    ]
    proc = run_cmd(cmd)
    data = json.loads(proc.stdout)

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if v_stream is None:
        raise ValueError(f"No video stream found in {media_path}")

    avg_rate_str = v_stream.get("avg_frame_rate", "0/0")
    r_rate_str = v_stream.get("r_frame_rate", "0/0")
    avg_fps = _parse_fraction(avg_rate_str)
    r_fps = _parse_fraction(r_rate_str)
    fps = round(avg_fps if avg_fps > 0 else (r_fps if r_fps > 0 else 30.0), 3)

    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    size_bytes = int(fmt.get("size") or media_path.stat().st_size)
    bit_rate = int(fmt["bit_rate"]) if fmt.get("bit_rate") else None

    return MediaInfo(
        path=str(media_path),
        duration=round(duration, 4),
        size_bytes=size_bytes,
        width=int(v_stream.get("width", 0)),
        height=int(v_stream.get("height", 0)),
        fps=fps,
        avg_frame_rate=avg_rate_str,
        r_frame_rate=r_rate_str,
        is_vfr=_detect_vfr(v_stream),
        pix_fmt=v_stream.get("pix_fmt", "unknown"),
        video_codec=v_stream.get("codec_name", "unknown"),
        has_audio=a_stream is not None,
        audio_codec=a_stream.get("codec_name") if a_stream else None,
        audio_sample_rate=int(a_stream["sample_rate"]) if a_stream and a_stream.get("sample_rate") else None,
        audio_channels=int(a_stream["channels"]) if a_stream and a_stream.get("channels") else None,
        bit_rate=bit_rate,
    )


def normalize_to_cfr(
    input_path: Path | str,
    output_path: Path | str,
    *,
    target_fps: float | None = None,
    force: bool = False,
) -> tuple[Path, MediaInfo]:
    """Normalize VFR footage (or mismatched FPS) to constant frame rate (CFR).

    Returns (normalized_path, updated_media_info). If input is already CFR and
    matches target_fps (and force=False), returns the original file untouched.
    """
    src = Path(input_path)
    dst = Path(output_path)
    info = probe_media(src)

    fps = target_fps if target_fps is not None else round(info.fps or 30.0)
    fps_mismatch = target_fps is not None and abs(info.fps - target_fps) > 0.05

    if not info.is_vfr and not fps_mismatch and not force and info.has_audio:
        logger.info(
            "Input '%s' is already CFR (%.2f fps, %dx%d); skipping CFR transcode.",
            src.name,
            info.fps,
            info.width,
            info.height,
        )
        return src, info

    dst.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Normalizing '%s' to CFR %.2f fps (is_vfr=%s, src_fps=%.2f) -> '%s'",
        src.name,
        fps,
        info.is_vfr,
        info.fps,
        dst.name,
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(src),
    ]

    if not info.has_audio:
        # Synthesize silent stereo audio so downstream audio filters always have a stream
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]

    cmd += [
        "-vf",
        f"fps={fps},format=yuv420p",
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
    ]

    if info.has_audio:
        cmd += [
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "256k",
        ]
    else:
        cmd += [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-shortest",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
        ]

    cmd.append(str(dst))
    run_cmd(cmd)
    return dst, probe_media(dst)
