"""Dynamic zoom effects (jump zooms & jitter-free Ken Burns) and xfade/acrossfade transitions."""

from __future__ import annotations

import logging
from pathlib import Path

from scripts.probe import probe_media
from scripts.utils import run_cmd

logger = logging.getLogger("video_pipeline.effects")

SUPPORTED_XFADE_TRANSITIONS = {
    "fade",
    "fadeblack",
    "fadewhite",
    "wipeleft",
    "wiperight",
    "wipeup",
    "wipedown",
    "slideleft",
    "slideright",
    "slideup",
    "slidedown",
    "smoothleft",
    "smoothright",
    "smoothup",
    "smoothdown",
    "dissolve",
    "circleopen",
    "circleclose",
    "radial",
    "pixelize",
}


def _even(value: float) -> int:
    rounded = int(round(value))
    return rounded if rounded % 2 == 0 else rounded + 1


def apply_jump_zoom(
    input_path: Path | str,
    output_path: Path | str,
    *,
    scale: float = 1.10,
    interval_sec: float = 4.0,
    emphasis_intervals: list[tuple[float, float]] | None = None,
    fps: float | None = None,
) -> Path:
    """Apply punch-in/punch-out jump zooms alternating 1.0x and `scale`."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    target_fps = fps if fps is not None else (info.fps or 30.0)
    w, h = info.width, info.height
    zoom_w = _even(w * scale)
    zoom_h = _even(h * scale)
    crop_x = (zoom_w - w) // 2
    crop_y = (zoom_h - h) // 2

    # Build timeline slices: list of (start, end, is_zoomed)
    slices: list[tuple[float, float, bool]] = []
    if emphasis_intervals:
        cursor = 0.0
        for e_start, e_end in sorted(emphasis_intervals, key=lambda pair: pair[0]):
            e_start = max(cursor, min(info.duration, float(e_start)))
            e_end = max(e_start, min(info.duration, float(e_end)))
            if e_start > cursor + 0.03:
                slices.append((cursor, e_start, False))
            if e_end > e_start + 0.03:
                slices.append((e_start, e_end, True))
            cursor = e_end
        if info.duration > cursor + 0.03:
            slices.append((cursor, info.duration, False))
    else:
        step = max(0.5, float(interval_sec))
        cursor = 0.0
        zoomed = False
        while cursor < info.duration - 0.03:
            nxt = min(info.duration, cursor + step)
            slices.append((cursor, nxt, zoomed))
            cursor = nxt
            zoomed = not zoomed

    if len(slices) <= 1 and not (slices and slices[0][2]):
        logger.info("Clip too short for timed jump zoom; copying stream.")
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-i",
                str(src),
                "-c",
                "copy",
                str(dst),
            ]
        )
        return dst

    filter_parts: list[str] = []
    labels: list[str] = []
    for idx, (s_start, s_end, is_zoomed) in enumerate(slices):
        base = f"[0:v]trim=start={s_start:.6f}:end={s_end:.6f},setpts=PTS-STARTPTS,fps={target_fps}"
        if is_zoomed:
            filt = (
                f"{base},scale={zoom_w}:{zoom_h}:flags=lanczos,"
                f"crop={w}:{h}:{crop_x}:{crop_y},setsar=1[z{idx}]"
            )
        else:
            filt = f"{base},setsar=1[z{idx}]"
        filter_parts.append(filt)
        labels.append(f"[z{idx}]")

    filter_parts.append(f"{''.join(labels)}concat=n={len(slices)}:v=1:a=0[vout]")

    logger.info(
        "Applying jump zoom (scale=%.2fx, %d slice(s)) on '%s'.",
        scale,
        len(slices),
        src.name,
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(src),
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vout]",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(dst),
    ]
    run_cmd(cmd)
    return dst


def apply_ken_burns(
    input_path: Path | str,
    output_path: Path | str,
    *,
    start_scale: float = 1.0,
    end_scale: float = 1.12,
    fps: float | None = None,
) -> Path:
    """Apply smooth sub-pixel jitter-free Ken Burns zoom using supersampled zoompan."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    target_fps = fps if fps is not None else (info.fps or 30.0)
    w, h = info.width, info.height
    total_frames = max(2, int(round(info.duration * target_fps)))

    # 2x supersampling eliminates integer pixel rounding jitter in zoompan
    super_factor = 3 if max(w, h) <= 720 else 2
    sw, sh = _even(w * super_factor), _even(h * super_factor)

    delta = end_scale - start_scale
    if delta >= 0:
        z_expr = f"min({end_scale:.4f},{start_scale:.4f}+{delta:.5f}*on/{total_frames})"
    else:
        z_expr = f"max({end_scale:.4f},{start_scale:.4f}{delta:.5f}*on/{total_frames})"

    vf = (
        f"scale={sw}:{sh}:flags=lanczos,"
        f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d=1:s={w}x{h}:fps={target_fps},"
        f"setsar=1,format=yuv420p"
    )

    logger.info(
        "Applying smooth Ken Burns zoom (%.2fx -> %.2fx, %dx supersampled) on '%s'.",
        start_scale,
        end_scale,
        super_factor,
        src.name,
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(src),
        "-vf",
        vf,
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(dst),
    ]
    run_cmd(cmd)
    return dst


def apply_dynamic_zoom(
    input_path: Path | str,
    output_path: Path | str,
    *,
    mode: str = "jump",
    scale: float = 1.10,
    interval_sec: float = 4.0,
    emphasis_intervals: list[tuple[float, float]] | None = None,
    ken_burns_start: float = 1.0,
    ken_burns_end: float = 1.12,
    fps: float | None = None,
) -> Path:
    """Dispatcher for dynamic zoom modes ('jump' or 'ken_burns')."""
    normalized_mode = mode.strip().lower()
    if normalized_mode == "jump":
        return apply_jump_zoom(
            input_path,
            output_path,
            scale=scale,
            interval_sec=interval_sec,
            emphasis_intervals=emphasis_intervals,
            fps=fps,
        )
    if normalized_mode in ("ken_burns", "kenburns", "smooth"):
        return apply_ken_burns(
            input_path,
            output_path,
            start_scale=ken_burns_start,
            end_scale=ken_burns_end,
            fps=fps,
        )
    raise ValueError(f"Unsupported zoom mode '{mode}'. Use 'jump' or 'ken_burns'.")


def apply_scene_transitions(
    clip_paths: list[Path | str],
    output_path: Path | str,
    *,
    transition: str = "fade",
    duration_sec: float = 0.4,
    fps: float | None = None,
    target_width: int | None = None,
    target_height: int | None = None,
) -> Path:
    """Join multiple clips with synchronized xfade (video) and acrossfade (audio) transitions."""
    paths = [Path(p) for p in clip_paths]
    if not paths:
        raise ValueError("clip_paths must not be empty.")
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if len(paths) == 1:
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-i",
                str(paths[0]),
                "-c",
                "copy",
                str(dst),
            ]
        )
        return dst

    if transition not in SUPPORTED_XFADE_TRANSITIONS:
        logger.warning(
            "Transition '%s' not in common preset list; passing directly to FFmpeg xfade.",
            transition,
        )

    infos = [probe_media(p) for p in paths]
    out_w = target_width or infos[0].width
    out_h = target_height or infos[0].height
    out_fps = fps if fps is not None else (infos[0].fps or 30.0)

    # Clamp transition duration so it never exceeds 40% of the shortest clip
    min_clip_dur = min(info.duration for info in infos)
    xf_dur = round(min(float(duration_sec), min_clip_dur * 0.4), 4)
    if xf_dur < 0.05:
        raise ValueError(
            f"Clip duration too short ({min_clip_dur:.2f}s) for xfade transition."
        )

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning"]
    for p in paths:
        cmd += ["-i", str(p)]

    filter_parts: list[str] = []
    for idx in range(len(paths)):
        # Normalize resolution, aspect ratio, CFR, pixel format, and timebase for xfade safety
        filter_parts.append(
            f"[{idx}:v]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},setsar=1,fps={out_fps},format=yuv420p,settb=AVTB[v{idx}]"
        )
        filter_parts.append(
            f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{idx}]"
        )

    prev_v = "v0"
    prev_a = "a0"
    cumulative_dur = infos[0].duration

    for idx in range(1, len(paths)):
        offset = max(0.0, cumulative_dur - xf_dur)
        out_v = "vout" if idx == len(paths) - 1 else f"vx{idx}"
        out_a = "aout" if idx == len(paths) - 1 else f"ax{idx}"

        filter_parts.append(
            f"[{prev_v}][v{idx}]xfade=transition={transition}:duration={xf_dur:.4f}:offset={offset:.4f}[{out_v}]"
        )
        filter_parts.append(
            f"[{prev_a}][a{idx}]acrossfade=d={xf_dur:.4f}:c1=tri:c2=tri[{out_a}]"
        )

        cumulative_dur = offset + infos[idx].duration
        prev_v = out_v
        prev_a = out_a

    logger.info(
        "Applying '%s' xfade + acrossfade (%.2fs) across %d clip(s).",
        transition,
        xf_dur,
        len(paths),
    )

    cmd += [
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "256k",
        str(dst),
    ]
    run_cmd(cmd)
    return dst


def apply_split_scene_transition(
    input_path: Path | str,
    split_at_sec: float,
    output_path: Path | str,
    *,
    transition: str = "fade",
    duration_sec: float = 0.4,
    fps: float | None = None,
    work_dir: Path | None = None,
) -> Path:
    """Split a single video at `split_at_sec` and rejoin with xfade + acrossfade."""
    src = Path(input_path)
    dst = Path(output_path)
    info = probe_media(src)
    tmp_dir = work_dir or dst.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)

    split_pt = max(duration_sec + 0.2, min(info.duration - duration_sec - 0.2, split_at_sec))
    part_a = tmp_dir / f"{src.stem}_sceneA.mp4"
    part_b = tmp_dir / f"{src.stem}_sceneB.mp4"

    for out_part, start, end in ((part_a, 0.0, split_pt), (part_b, split_pt, info.duration)):
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-i",
                str(src),
                "-ss",
                f"{start:.6f}",
                "-to",
                f"{end:.6f}",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "256k",
                str(out_part),
            ]
        )

    return apply_scene_transitions(
        [part_a, part_b],
        dst,
        transition=transition,
        duration_sec=duration_sec,
        fps=fps,
    )
