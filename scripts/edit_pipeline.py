#!/usr/bin/env python3
"""Composable automated video editing pipeline CLI.

Supports either CLI flags or a declarative JSON edit plan (`--plan edit_plan.json`).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

# Ensure project root is importable when run as `python scripts/edit_pipeline.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audio import process_audio
from scripts.cuts import cut_and_concat_segments, parse_explicit_segments, remove_silences
from scripts.effects import (
    apply_dynamic_zoom,
    apply_scene_transitions,
    apply_split_scene_transition,
)
from scripts.probe import normalize_to_cfr, probe_media
from scripts.render import render_final_mp4
from scripts.subtitles import (
    generate_ass_subtitles,
    load_words_from_json,
    transcribe_pt_br,
    words_from_script,
)
from scripts.utils import (
    FONTS_DIR,
    OUTPUT_DIR,
    WORK_DIR,
    deep_merge,
    load_preset,
    setup_logging,
)

logger = logging.getLogger("video_pipeline.cli")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Modular automated video editing pipeline (FFmpeg + faster-whisper PT-BR).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--plan",
        type=str,
        default=None,
        help="Path to declarative edit_plan.json (CLI flags override plan values).",
    )
    parser.add_argument(
        "-i",
        "--input",
        action="append",
        dest="inputs",
        help="Input video path (pass multiple times to chain clips with xfade transitions).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Final output MP4 path (defaults to output/<stem>_edited.mp4).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Preset name or JSON path (e.g. vertical_reels_9x16, horizontal_youtube_16x9).",
    )

    # Framing & video
    parser.add_argument(
        "--framing",
        choices=["center_crop", "blurred_pillarbox"],
        default=None,
        help="Aspect-ratio framing strategy.",
    )
    parser.add_argument("--width", type=int, default=None, help="Override output width.")
    parser.add_argument("--height", type=int, default=None, help="Override output height.")
    parser.add_argument("--fps", type=float, default=None, help="Override target CFR FPS.")
    parser.add_argument("--crf", type=int, default=None, help="Override H.264 CRF quality.")

    # Cuts & silence removal
    parser.add_argument(
        "--remove-silence",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable automated silence removal.",
    )
    parser.add_argument("--noise-db", type=float, default=None, help="Silence threshold in dB.")
    parser.add_argument(
        "--min-silence",
        type=float,
        default=None,
        help="Minimum silence duration in seconds.",
    )
    parser.add_argument(
        "--speech-pad",
        type=float,
        default=None,
        help="Pre/post speech padding margin in seconds.",
    )
    parser.add_argument(
        "--crossfade-ms",
        type=float,
        default=None,
        help="Micro audio crossfade duration at splice boundaries in ms.",
    )
    parser.add_argument(
        "--cut",
        action="append",
        dest="cuts",
        help="Explicit timestamp range 'start-end' in seconds (repeatable).",
    )
    parser.add_argument(
        "--cut-mode",
        choices=["keep", "remove"],
        default="keep",
        help="Whether --cut intervals should be kept or removed.",
    )

    # Audio
    parser.add_argument(
        "--audio-process",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable broadcast audio chain (highpass + compressor + loudnorm).",
    )
    parser.add_argument("--denoise", action="store_true", default=None, help="Enable gentle FFT denoise.")
    parser.add_argument("--bg-music", type=str, default=None, help="Background music audio path.")
    parser.add_argument("--bg-volume", type=float, default=None, help="Background music linear volume (0.0-1.0).")
    parser.add_argument(
        "--ducking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable sidechain ducking for background music.",
    )
    parser.add_argument("--replace-audio", type=str, default=None, help="Replace entire audio track with file.")

    # Effects & transitions
    parser.add_argument(
        "--zoom-mode",
        choices=["none", "jump", "ken_burns"],
        default=None,
        help="Dynamic zoom effect mode.",
    )
    parser.add_argument("--zoom-scale", type=float, default=None, help="Target zoom factor (e.g. 1.10).")
    parser.add_argument("--zoom-interval", type=float, default=None, help="Jump zoom interval in seconds.")
    parser.add_argument("--transition", type=str, default=None, help="FFmpeg xfade transition name.")
    parser.add_argument(
        "--transition-duration",
        type=float,
        default=None,
        help="Transition duration in seconds.",
    )
    parser.add_argument(
        "--split-transition-at",
        type=float,
        default=None,
        help="Split single edited clip at this timestamp (sec) and rejoin with xfade+acrossfade.",
    )

    # Subtitles & Whisper
    parser.add_argument(
        "--subtitles",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable animated PT-BR ASS subtitles.",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=None,
        help="Override faster-whisper model (tiny, base, small, medium, large-v3).",
    )
    parser.add_argument(
        "--subtitle-text",
        type=str,
        default=None,
        help="Explicit subtitle script text (bypasses Whisper ASR and aligns words across clip).",
    )
    parser.add_argument(
        "--transcript-json",
        type=str,
        default=None,
        help="Reuse an existing word-timestamped transcript JSON file.",
    )

    # Housekeeping
    parser.add_argument(
        "--cleanup-work",
        action="store_true",
        default=False,
        help="Delete temporary intermediate files in work/ after successful export.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", default=False, help="Enable debug logging.")
    return parser.parse_args(argv)


def _build_effective_config(args: argparse.Namespace) -> dict[str, Any]:
    plan: dict[str, Any] = {}
    if args.plan:
        plan_path = Path(args.plan)
        if not plan_path.exists():
            raise FileNotFoundError(f"Edit plan not found: {plan_path}")
        with open(plan_path, encoding="utf-8") as fh:
            plan = json.load(fh)

    preset_name = args.preset or plan.get("preset") or "vertical_reels_9x16"
    config = load_preset(preset_name)
    config = deep_merge(config, plan)

    # Inputs & output
    if args.inputs:
        config["inputs"] = args.inputs
    elif "input" in config and "inputs" not in config:
        config["inputs"] = [config["input"]]

    if not config.get("inputs"):
        raise ValueError("No input video supplied. Pass --input <video> or define 'inputs' in edit_plan.json.")

    if args.output:
        config["output"] = args.output
    elif not config.get("output"):
        first_stem = Path(config["inputs"][0]).stem
        config["output"] = str(OUTPUT_DIR / f"{first_stem}_edited.mp4")

    # Apply CLI overrides
    video = config.setdefault("video", {})
    if args.framing is not None:
        video["framing_mode"] = args.framing
    if args.width is not None:
        video["width"] = args.width
    if args.height is not None:
        video["height"] = args.height
    if args.fps is not None:
        video["fps"] = args.fps
    if args.crf is not None:
        video["crf"] = args.crf

    sr = config.setdefault("silence_removal", {})
    if args.remove_silence is not None:
        sr["enabled"] = args.remove_silence
    if args.noise_db is not None:
        sr["noise_db"] = args.noise_db
    if args.min_silence is not None:
        sr["min_silence_duration"] = args.min_silence
    if args.speech_pad is not None:
        sr["speech_pad_sec"] = args.speech_pad
    if args.crossfade_ms is not None:
        sr["crossfade_ms"] = args.crossfade_ms

    if args.cuts:
        config["cuts"] = {"mode": args.cut_mode, "ranges": args.cuts}

    audio = config.setdefault("audio", {})
    audio["enabled"] = args.audio_process if args.audio_process is not None else audio.get("enabled", True)
    if args.denoise is not None:
        audio["denoise"] = args.denoise
    if args.bg_music is not None:
        audio["bg_music_path"] = args.bg_music
    if args.bg_volume is not None:
        audio["bg_music_volume"] = args.bg_volume
    if args.ducking is not None:
        audio["ducking"] = args.ducking
    if args.replace_audio is not None:
        audio["replace_audio_path"] = args.replace_audio

    effects = config.setdefault("effects", {})
    zoom = effects.setdefault("zoom", {})
    if args.zoom_mode is not None:
        if args.zoom_mode == "none":
            zoom["enabled"] = False
        else:
            zoom["enabled"] = True
            zoom["mode"] = args.zoom_mode
    if args.zoom_scale is not None:
        zoom["scale"] = args.zoom_scale
    if args.zoom_interval is not None:
        zoom["interval_sec"] = args.zoom_interval

    trans = effects.setdefault("transition", {})
    if args.transition is not None:
        trans["type"] = args.transition
    if args.transition_duration is not None:
        trans["duration_sec"] = args.transition_duration
    if args.split_transition_at is not None:
        trans["split_at_sec"] = args.split_transition_at

    subs = config.setdefault("subtitles", {})
    if args.subtitles is not None:
        subs["enabled"] = args.subtitles
    if args.whisper_model is not None:
        subs["whisper_model"] = args.whisper_model
    if args.subtitle_text is not None:
        subs["script_text"] = args.subtitle_text
    if args.transcript_json is not None:
        subs["transcript_json"] = args.transcript_json

    config["cleanup_work"] = bool(args.cleanup_work or config.get("cleanup_work", False))
    return config


def run_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    """Execute the complete modular editing pipeline and return a structured summary."""
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    run_dir = WORK_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    video_cfg = config.get("video", {})
    audio_cfg = config.get("audio", {})
    sr_cfg = config.get("silence_removal", {})
    effects_cfg = config.get("effects", {})
    subs_cfg = config.get("subtitles", {})

    target_fps = float(video_cfg.get("fps", 30.0))
    input_paths = [Path(p) for p in config["inputs"]]
    output_path = Path(config["output"])

    # Stage 1: Probe & CFR normalize all inputs
    logger.info("=== Stage 1: Media Inspection & CFR Normalization ===")
    normalized_clips: list[Path] = []
    initial_duration = 0.0
    for idx, raw_path in enumerate(input_paths):
        raw_info = probe_media(raw_path)
        initial_duration += raw_info.duration
        cfr_path, cfr_info = normalize_to_cfr(
            raw_path,
            run_dir / f"01_cfr_{idx:02d}.mp4",
            target_fps=target_fps,
        )
        normalized_clips.append(cfr_path)
        logger.info(
            "Clip %d: %s | %dx%d | %.2ffps | %.2fs | vfr=%s",
            idx,
            raw_path.name,
            cfr_info.width,
            cfr_info.height,
            cfr_info.fps,
            cfr_info.duration,
            raw_info.is_vfr,
        )

    # Stage 2: Multi-clip scene transitions (if multiple clips supplied)
    if len(normalized_clips) > 1:
        logger.info("=== Stage 2: Multi-Clip Scene Transitions (xfade + acrossfade) ===")
        trans_cfg = effects_cfg.get("transition", {})
        current = apply_scene_transitions(
            normalized_clips,
            run_dir / "02_transitioned.mp4",
            transition=str(trans_cfg.get("type", "fade")),
            duration_sec=float(trans_cfg.get("duration_sec", 0.4)),
            fps=target_fps,
        )
    else:
        current = normalized_clips[0]

    # Stage 3: Explicit cuts and/or automated silence removal
    removed_silence_sec = 0.0
    cuts_cfg = config.get("cuts")
    if cuts_cfg and cuts_cfg.get("ranges"):
        logger.info("=== Stage 3a: Explicit Timestamp Cuts ===")
        cur_info = probe_media(current)
        segments = parse_explicit_segments(
            cuts_cfg["ranges"],
            cur_info.duration,
            mode=str(cuts_cfg.get("mode", "keep")),
        )
        current = cut_and_concat_segments(
            current,
            segments,
            run_dir / "03a_explicit_cuts.mp4",
            crossfade_ms=float(sr_cfg.get("crossfade_ms", 20.0)),
            fps=target_fps,
            work_dir=run_dir,
        )

    if sr_cfg.get("enabled", False):
        logger.info("=== Stage 3b: Automated Silence Removal ===")
        current, kept_segs, removed_silence_sec = remove_silences(
            current,
            run_dir / "03b_silence_removed.mp4",
            noise_db=float(sr_cfg.get("noise_db", -35.0)),
            min_silence_duration=float(sr_cfg.get("min_silence_duration", 0.45)),
            speech_pad_sec=float(sr_cfg.get("speech_pad_sec", 0.12)),
            crossfade_ms=float(sr_cfg.get("crossfade_ms", 20.0)),
            fps=target_fps,
        )
        logger.info("Kept %d speech segment(s), removed %.2fs of silence.", len(kept_segs), removed_silence_sec)

    # Optional single-clip split scene transition (after cuts/silence removal)
    trans_cfg = effects_cfg.get("transition", {})
    split_at = trans_cfg.get("split_at_sec")
    if split_at is not None and len(normalized_clips) == 1:
        logger.info("=== Stage 3c: Scene Split xfade Transition ===")
        cur_info = probe_media(current)
        split_sec = cur_info.duration * 0.5 if str(split_at) == "midpoint" else float(split_at)
        current = apply_split_scene_transition(
            current,
            split_sec,
            run_dir / "03c_scene_xfade.mp4",
            transition=str(trans_cfg.get("type", "fade")),
            duration_sec=float(trans_cfg.get("duration_sec", 0.4)),
            fps=target_fps,
            work_dir=run_dir,
        )

    # Stage 4: Broadcast-grade audio processing + optional BGM ducking / replacement
    if audio_cfg.get("enabled", True) or audio_cfg.get("bg_music_path") or audio_cfg.get("replace_audio_path"):
        logger.info("=== Stage 4: Broadcast Audio Processing ===")
        current = process_audio(
            current,
            run_dir / "04_audio_processed.mp4",
            audio_cfg,
            bg_music_path=audio_cfg.get("bg_music_path"),
            bg_music_volume=float(audio_cfg.get("bg_music_volume", 0.18)),
            ducking=bool(audio_cfg.get("ducking", True)),
            replace_audio_path=audio_cfg.get("replace_audio_path"),
        )

    # Stage 5: Dynamic zoom effects
    zoom_cfg = effects_cfg.get("zoom", {})
    if zoom_cfg.get("enabled", False):
        logger.info("=== Stage 5: Dynamic Zoom Effects ===")
        emphasis = zoom_cfg.get("emphasis_intervals")
        emphasis_tuples = [(float(a), float(b)) for a, b in emphasis] if emphasis else None
        current = apply_dynamic_zoom(
            current,
            run_dir / "05_zoomed.mp4",
            mode=str(zoom_cfg.get("mode", "jump")),
            scale=float(zoom_cfg.get("scale", 1.10)),
            interval_sec=float(zoom_cfg.get("interval_sec", 4.0)),
            emphasis_intervals=emphasis_tuples,
            ken_burns_start=float(zoom_cfg.get("ken_burns_start", 1.0)),
            ken_burns_end=float(zoom_cfg.get("ken_burns_end", 1.12)),
            fps=target_fps,
        )

    # Stage 6: PT-BR transcription & animated active-word ASS subtitles
    ass_path: Path | None = None
    transcript_json_out: Path | None = None
    if subs_cfg.get("enabled", False):
        logger.info("=== Stage 6: PT-BR Transcription & Animated ASS Subtitles ===")
        cur_info = probe_media(current)
        transcript_json_out = WORK_DIR / f"{output_path.stem}_transcript.json"
        ass_path = WORK_DIR / f"{output_path.stem}_subtitles.ass"

        if subs_cfg.get("transcript_json"):
            words = load_words_from_json(subs_cfg["transcript_json"])
        elif subs_cfg.get("script_text"):
            pad_start = min(0.25, cur_info.duration * 0.05)
            pad_end = max(pad_start + 0.5, cur_info.duration - 0.25)
            words = words_from_script(
                str(subs_cfg["script_text"]),
                pad_start,
                pad_end,
                export_json_path=transcript_json_out,
            )
        else:
            words = transcribe_pt_br(
                current,
                transcript_json_out,
                model_size=subs_cfg.get("whisper_model"),
                language=str(subs_cfg.get("language", "pt")),
                vad_filter=bool(subs_cfg.get("vad_filter", True)),
                initial_prompt=subs_cfg.get("initial_prompt"),
            )

        if words:
            dst_w = int(video_cfg.get("width", cur_info.width))
            dst_h = int(video_cfg.get("height", cur_info.height))
            generate_ass_subtitles(
                words,
                ass_path,
                subs_cfg,
                video_width=dst_w,
                video_height=dst_h,
            )
        else:
            logger.warning("No speech words detected; skipping subtitle burn-in.")
            ass_path = None

    # Stage 7: Aspect-ratio framing, ASS burn-in & final MP4 export
    logger.info("=== Stage 7: Production MP4 Export ===")
    final_path, final_info = render_final_mp4(
        current,
        output_path,
        video_cfg,
        audio_cfg,
        ass_subtitle_path=ass_path,
        fonts_dir=FONTS_DIR,
    )

    # Cleanup temporary run directory if requested
    if config.get("cleanup_work", False):
        logger.info("Cleaning up temporary workspace directory '%s'.", run_dir)
        shutil.rmtree(run_dir, ignore_errors=True)

    summary = {
        "status": "ok",
        "output": str(final_path),
        "initial_duration_sec": round(initial_duration, 3),
        "final_duration_sec": round(final_info.duration, 3),
        "duration_delta_sec": round(final_info.duration - initial_duration, 3),
        "removed_silence_sec": removed_silence_sec,
        "transcript_json": str(transcript_json_out) if transcript_json_out and transcript_json_out.exists() else None,
        "subtitles_ass": str(ass_path) if ass_path and ass_path.exists() else None,
        "probe": final_info.to_dict(),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    setup_logging(verbose=args.verbose)
    try:
        config = _build_effective_config(args)
        summary = run_pipeline(config)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        logger.error("Pipeline failed: %s", exc, exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
