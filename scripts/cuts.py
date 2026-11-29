"""Frame-accurate cuts, segment concatenation, and automated silence removal."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.probe import probe_media
from scripts.utils import run_cmd

logger = logging.getLogger("video_pipeline.cuts")

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


@dataclass
class Segment:
    """Inclusive-start, exclusive-end time interval in seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def detect_silences(
    input_path: Path | str,
    *,
    noise_db: float = -35.0,
    min_silence_duration: float = 0.45,
) -> list[tuple[float, float]]:
    """Run FFmpeg silencedetect and return a list of (start, end) silent spans."""
    src = Path(input_path)
    info = probe_media(src)
    if not info.has_audio:
        logger.warning("No audio stream in '%s'; skipping silence detection.", src.name)
        return []

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(src),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence_duration}",
        "-f",
        "null",
        "-",
    ]
    proc = run_cmd(cmd)

    silences: list[tuple[float, float]] = []
    current_start: float | None = None

    for line in (proc.stderr or "").splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            current_start = float(m_start.group(1))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end and current_start is not None:
            end_val = float(m_end.group(1))
            if end_val > current_start:
                silences.append((current_start, end_val))
            current_start = None

    # Handle silence extending to the end of the file
    if current_start is not None and info.duration > current_start:
        silences.append((current_start, info.duration))

    logger.info(
        "Detected %d silent span(s) in '%s' (noise=%.1fdB, min_dur=%.2fs).",
        len(silences),
        src.name,
        noise_db,
        min_silence_duration,
    )
    return silences


def compute_keep_segments(
    duration: float,
    silences: list[tuple[float, float]],
    *,
    speech_pad_sec: float = 0.12,
    min_segment_sec: float = 0.15,
) -> list[Segment]:
    """Invert silent intervals into padded, merged speech segments to keep."""
    if not silences:
        return [Segment(0.0, duration)]

    sorted_silences = sorted(silences, key=lambda pair: pair[0])
    raw_keep: list[Segment] = []
    cursor = 0.0

    for s_start, s_end in sorted_silences:
        s_start = max(0.0, min(duration, s_start))
        s_end = max(0.0, min(duration, s_end))
        if s_start > cursor:
            seg_start = max(0.0, cursor - speech_pad_sec)
            seg_end = min(duration, s_start + speech_pad_sec)
            if seg_end - seg_start >= min_segment_sec:
                raw_keep.append(Segment(seg_start, seg_end))
        cursor = max(cursor, s_end)

    if cursor < duration:
        seg_start = max(0.0, cursor - speech_pad_sec)
        seg_end = duration
        if seg_end - seg_start >= min_segment_sec:
            raw_keep.append(Segment(seg_start, seg_end))

    if not raw_keep:
        logger.warning("Silence detection flagged entire clip; keeping full duration.")
        return [Segment(0.0, duration)]

    # Merge overlapping or touching segments
    merged: list[Segment] = [raw_keep[0]]
    for seg in raw_keep[1:]:
        prev = merged[-1]
        if seg.start <= prev.end + 0.02:
            prev.end = max(prev.end, seg.end)
        else:
            merged.append(seg)

    return merged


def parse_explicit_segments(
    cut_specs: list[Any],
    duration: float,
    *,
    mode: str = "keep",
) -> list[Segment]:
    """Parse explicit timestamp ranges (dict or 'start-end' strings).

    mode='keep' keeps the listed intervals; mode='remove' removes them.
    """
    parsed: list[Segment] = []
    for item in cut_specs:
        if isinstance(item, Segment):
            start, end = item.start, item.end
        elif isinstance(item, dict):
            start = float(item["start"])
            end = float(item.get("end", duration))
        elif isinstance(item, str) and "-" in item:
            left, right = item.split("-", 1)
            start = float(left.strip())
            end = float(right.strip()) if right.strip() else duration
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start, end = float(item[0]), float(item[1])
        else:
            raise ValueError(f"Unsupported cut specification: {item!r}")

        start = max(0.0, min(duration, start))
        end = max(0.0, min(duration, end))
        if end > start:
            parsed.append(Segment(start, end))

    parsed.sort(key=lambda s: s.start)

    if mode == "keep":
        return parsed if parsed else [Segment(0.0, duration)]
    if mode == "remove":
        return compute_keep_segments(
            duration,
            [(s.start, s.end) for s in parsed],
            speech_pad_sec=0.0,
            min_segment_sec=0.05,
        )
    raise ValueError(f"Invalid cut mode '{mode}'. Use 'keep' or 'remove'.")


def _render_segment_batch(
    input_path: Path,
    segments: list[Segment],
    output_path: Path,
    *,
    crossfade_ms: float = 20.0,
    fps: float = 30.0,
) -> Path:
    """Cut and splice a batch of segments with drift-compensated audio micro-crossfades."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xfade_target = max(0.0, crossfade_ms / 1000.0)

    if len(segments) == 1:
        seg = segments[0]
        filter_complex = (
            f"[0:v]trim=start={seg.start:.6f}:end={seg.end:.6f},setpts=PTS-STARTPTS,fps={fps}[vout];"
            f"[0:a]atrim=start={seg.start:.6f}:end={seg.end:.6f},asetpts=PTS-STARTPTS[aout]"
        )
    else:
        # Compute per-boundary safe crossfade durations (never exceed 35% of either neighbor)
        boundary_xfades: list[float] = []
        for idx in range(len(segments) - 1):
            max_safe = min(segments[idx].duration, segments[idx + 1].duration) * 0.35
            boundary_xfades.append(round(min(xfade_target, max_safe), 4))

        filter_parts: list[str] = []
        v_labels: list[str] = []

        for idx, seg in enumerate(segments):
            # Shorten non-final video segments by the boundary crossfade duration so total
            # video length matches acrossfade audio output exactly (zero cumulative A/V drift).
            v_trim_end = seg.end - boundary_xfades[idx] if idx < len(segments) - 1 else seg.end
            if v_trim_end <= seg.start + 0.02:
                v_trim_end = seg.end
                if idx < len(segments) - 1:
                    boundary_xfades[idx] = 0.0

            filter_parts.append(
                f"[0:v]trim=start={seg.start:.6f}:end={v_trim_end:.6f},setpts=PTS-STARTPTS,fps={fps}[v{idx}]"
            )
            filter_parts.append(
                f"[0:a]atrim=start={seg.start:.6f}:end={seg.end:.6f},asetpts=PTS-STARTPTS[a{idx}]"
            )
            v_labels.append(f"[v{idx}]")

        # Concatenate video segments
        filter_parts.append(f"{''.join(v_labels)}concat=n={len(segments)}:v=1:a=0[vout]")

        # Chain audio segments using micro acrossfade
        prev_a = "a0"
        for idx in range(1, len(segments)):
            out_a = "aout" if idx == len(segments) - 1 else f"ax{idx}"
            xf = boundary_xfades[idx - 1]
            if xf >= 0.004:
                filter_parts.append(
                    f"[{prev_a}][a{idx}]acrossfade=d={xf:.4f}:c1=tri:c2=tri[{out_a}]"
                )
            else:
                filter_parts.append(f"[{prev_a}][a{idx}]concat=n=2:v=0:a=1[{out_a}]")
            prev_a = out_a

        filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(input_path),
        "-filter_complex",
        filter_complex,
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
        str(output_path),
    ]
    run_cmd(cmd)
    return output_path


def cut_and_concat_segments(
    input_path: Path | str,
    segments: list[Segment],
    output_path: Path | str,
    *,
    crossfade_ms: float = 20.0,
    fps: float | None = None,
    work_dir: Path | None = None,
) -> Path:
    """Cut and splice segments, automatically batching if segment count is large."""
    src = Path(input_path)
    dst = Path(output_path)
    info = probe_media(src)
    target_fps = fps if fps is not None else (info.fps or 30.0)

    if not segments:
        raise ValueError("No segments provided to cut_and_concat_segments.")

    # Fast check: if keeping essentially the entire file in 1 segment, copy/trim cleanly
    if len(segments) == 1 and segments[0].start <= 0.01 and abs(segments[0].end - info.duration) <= 0.05:
        logger.info("Single full-duration segment detected; copying stream without re-cut.")
        dst.parent.mkdir(parents=True, exist_ok=True)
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

    batch_size = 25
    if len(segments) <= batch_size:
        return _render_segment_batch(
            src,
            segments,
            dst,
            crossfade_ms=crossfade_ms,
            fps=target_fps,
        )

    # Multi-batch processing for long recordings with many cuts
    tmp_dir = work_dir or dst.parent
    batch_files: list[Path] = []
    for batch_idx in range(0, len(segments), batch_size):
        chunk = segments[batch_idx : batch_idx + batch_size]
        batch_out = tmp_dir / f"{dst.stem}_batch_{batch_idx // batch_size:03d}.mp4"
        _render_segment_batch(
            src,
            chunk,
            batch_out,
            crossfade_ms=crossfade_ms,
            fps=target_fps,
        )
        batch_files.append(batch_out)

    # Concatenate batch outputs with crossfade
    concat_list = tmp_dir / f"{dst.stem}_batches.txt"
    with open(concat_list, "w", encoding="utf-8") as fh:
        for bf in batch_files:
            fh.write(f"file '{bf.resolve()}'\n")

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(dst),
        ]
    )
    return dst


def remove_silences(
    input_path: Path | str,
    output_path: Path | str,
    *,
    noise_db: float = -35.0,
    min_silence_duration: float = 0.45,
    speech_pad_sec: float = 0.12,
    crossfade_ms: float = 20.0,
    fps: float | None = None,
) -> tuple[Path, list[Segment], float]:
    """Detect and remove silences from a video, returning (output_path, segments, removed_sec)."""
    src = Path(input_path)
    dst = Path(output_path)
    info = probe_media(src)

    silences = detect_silences(
        src,
        noise_db=noise_db,
        min_silence_duration=min_silence_duration,
    )
    keep_segments = compute_keep_segments(
        info.duration,
        silences,
        speech_pad_sec=speech_pad_sec,
    )
    kept_total = sum(s.duration for s in keep_segments)
    removed_sec = max(0.0, info.duration - kept_total)

    logger.info(
        "Silence removal: keeping %d segment(s) totaling %.2fs (removing ~%.2fs from %.2fs).",
        len(keep_segments),
        kept_total,
        removed_sec,
        info.duration,
    )
    out = cut_and_concat_segments(
        src,
        keep_segments,
        dst,
        crossfade_ms=crossfade_ms,
        fps=fps,
    )
    return out, keep_segments, round(removed_sec, 3)
