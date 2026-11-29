"""Production MP4 rendering with aspect-ratio framing, ASS burn-in, and hardware encoder auto-fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from scripts.probe import MediaInfo, probe_media
from scripts.utils import FONTS_DIR, detect_hardware, escape_ffmpeg_filter_path, run_cmd

logger = logging.getLogger("video_pipeline.render")


def _probe_encoder_usable(encoder: str) -> bool:
    """Test whether an FFmpeg video encoder actually initializes on this hardware."""
    proc = run_cmd(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=128x128:d=0.1:r=30",
            "-c:v",
            encoder,
            "-f",
            "null",
            "-",
        ],
        check=False,
    )
    return proc.returncode == 0


def select_video_encoder(
    video_config: dict[str, Any],
) -> tuple[str, list[str]]:
    """Select the best working H.264 encoder with guaranteed safe fallback to libx264."""
    preferred = str(video_config.get("codec", "auto")).lower()
    crf = int(video_config.get("crf", 19))
    preset = str(video_config.get("encoder_preset", "medium"))
    pix_fmt = str(video_config.get("pix_fmt", "yuv420p"))

    hw = detect_hardware()["gpu"]

    if preferred in ("auto", "h264_nvenc", "nvenc") and hw.get("cuda"):
        if _probe_encoder_usable("h264_nvenc"):
            logger.info("Using NVIDIA NVENC hardware encoder (h264_nvenc).")
            return "h264_nvenc", [
                "-c:v",
                "h264_nvenc",
                "-rc",
                "vbr",
                "-cq",
                str(crf),
                "-preset",
                "p5",
                "-pix_fmt",
                pix_fmt,
            ]

    if preferred in ("auto", "h264_videotoolbox", "videotoolbox") and hw.get("videotoolbox"):
        if _probe_encoder_usable("h264_videotoolbox"):
            logger.info("Using Apple VideoToolbox hardware encoder (h264_videotoolbox).")
            return "h264_videotoolbox", [
                "-c:v",
                "h264_videotoolbox",
                "-q:v",
                "65",
                "-pix_fmt",
                pix_fmt,
            ]

    logger.info("Using software libx264 encoder (crf=%d, preset=%s, pix_fmt=%s).", crf, preset, pix_fmt)
    return "libx264", [
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-pix_fmt",
        pix_fmt,
    ]


def build_framing_filter(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    *,
    framing_mode: str = "center_crop",
    fps: float | None = None,
) -> tuple[str, bool]:
    """Return (filter_expression, uses_filter_complex) for aspect-ratio framing."""
    fps_part = f",fps={fps}" if fps else ""

    if src_w == dst_w and src_h == dst_h:
        return f"setsar=1{fps_part},format=yuv420p", False

    mode = framing_mode.strip().lower()
    if mode == "center_crop":
        filt = (
            f"scale={dst_w}:{dst_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={dst_w}:{dst_h},setsar=1{fps_part},format=yuv420p"
        )
        return filt, False

    if mode == "blurred_pillarbox":
        fc = (
            f"[0:v]split=2[bg_src][fg_src];"
            f"[bg_src]scale={dst_w}:{dst_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={dst_w}:{dst_h},gblur=sigma=28[bg];"
            f"[fg_src]scale={dst_w}:{dst_h}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1{fps_part},format=yuv420p[vframed]"
        )
        return fc, True

    raise ValueError(
        f"Unsupported framing_mode '{framing_mode}'. Use 'center_crop' or 'blurred_pillarbox'."
    )


def render_final_mp4(
    input_path: Path | str,
    output_path: Path | str,
    video_config: dict[str, Any],
    audio_config: dict[str, Any],
    *,
    ass_subtitle_path: Path | str | None = None,
    fonts_dir: Path | str = FONTS_DIR,
) -> tuple[Path, MediaInfo]:
    """Render production-ready MP4 with framing, burned-in ASS subtitles, and faststart."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    dst_w = int(video_config.get("width", info.width))
    dst_h = int(video_config.get("height", info.height))
    fps = float(video_config.get("fps", info.fps or 30.0))
    framing_mode = str(video_config.get("framing_mode", "center_crop"))

    sample_rate = int(audio_config.get("sample_rate", 48000))
    audio_bitrate = str(audio_config.get("bitrate", "192k"))

    framing_expr, uses_complex = build_framing_filter(
        info.width,
        info.height,
        dst_w,
        dst_h,
        framing_mode=framing_mode,
        fps=fps,
    )

    ass_filter = None
    if ass_subtitle_path is not None:
        ass_p = Path(ass_subtitle_path)
        if not ass_p.exists():
            raise FileNotFoundError(f"ASS subtitle file not found: {ass_p}")
        escaped_ass = escape_ffmpeg_filter_path(ass_p)
        escaped_fonts = escape_ffmpeg_filter_path(fonts_dir)
        ass_filter = f"ass=filename='{escaped_ass}':fontsdir='{escaped_fonts}'"

    encoder_name, encoder_args = select_video_encoder(video_config)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(src),
    ]

    if uses_complex:
        if ass_filter:
            fc = f"{framing_expr};[vframed]{ass_filter}[vout]"
            map_v = "[vout]"
        else:
            fc = framing_expr
            map_v = "[vframed]"
        cmd += ["-filter_complex", fc, "-map", map_v, "-map", "0:a:0?"]
    else:
        vf_chain = framing_expr
        if ass_filter:
            vf_chain = f"{vf_chain},{ass_filter}"
        cmd += ["-vf", vf_chain, "-map", "0:v:0", "-map", "0:a:0?"]

    cmd += encoder_args
    cmd += [
        "-c:a",
        "aac",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-b:a",
        audio_bitrate,
        "-movflags",
        "+faststart",
        str(dst),
    ]

    logger.info(
        "Rendering final MP4 '%s' (%dx%d @ %.2ffps, framing=%s, encoder=%s, subs=%s).",
        dst.name,
        dst_w,
        dst_h,
        fps,
        framing_mode,
        encoder_name,
        bool(ass_filter),
    )
    run_cmd(cmd)
    out_info = probe_media(dst)
    logger.info(
        "Export complete: '%s' (%.2fs, %.2f MB, %s/%s, %dx%d).",
        dst,
        out_info.duration,
        out_info.size_bytes / (1024 * 1024),
        out_info.video_codec,
        out_info.audio_codec,
        out_info.width,
        out_info.height,
    )
    return dst, out_info
