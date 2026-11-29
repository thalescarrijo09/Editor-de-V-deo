"""Brazilian Portuguese transcription (faster-whisper) and animated ASS subtitle generation."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scripts.utils import detect_hardware, run_cmd

logger = logging.getLogger("video_pipeline.subtitles")

_SENTENCE_END_CHARS = (".", "!", "?", ";", ":")


@dataclass
class WordTiming:
    """Single word with start/end timestamps in seconds."""

    word: str
    start: float
    end: float
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cc (centiseconds)."""
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_sec = total_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


def _format_ass_inline_color(style_color: str) -> str:
    """Convert style color (&HAABBGGRR or &HBBGGRR) to inline override format (&HBBGGRR&)."""
    cleaned = style_color.strip().upper().rstrip("&")
    if cleaned.startswith("&H"):
        hex_part = cleaned[2:]
    elif cleaned.startswith("#"):
        # Allow #RRGGBB convenience input and convert to BGR
        rgb = cleaned[1:]
        if len(rgb) == 6:
            hex_part = rgb[4:6] + rgb[2:4] + rgb[0:2]
        else:
            hex_part = "00D7FF"
    else:
        hex_part = cleaned

    if len(hex_part) == 8:
        hex_part = hex_part[2:]  # strip alpha byte for \c tag
    return f"&H{hex_part.zfill(6)}&"


def _escape_ass_text(text: str) -> str:
    """Escape curly braces and backslashes in literal subtitle text."""
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def transcribe_pt_br(
    input_path: Path | str,
    output_json_path: Path | str,
    *,
    model_size: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    language: str = "pt",
    vad_filter: bool = True,
    initial_prompt: str | None = None,
) -> list[WordTiming]:
    """Transcribe speech using faster-whisper with PT-BR tuning and word-level timestamps."""
    from faster_whisper import WhisperModel

    src = Path(input_path)
    out_json = Path(output_json_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    hw = detect_hardware()["whisper"]
    resolved_device = device or hw["device"]
    resolved_compute = compute_type or hw["compute_type"]
    resolved_model = model_size or hw["default_model"]

    # Extract 16 kHz mono WAV for fastest, cleanest Whisper decoding
    wav_path = out_json.parent / f"{src.stem}_whisper_16k.wav"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
    )

    logger.info(
        "Loading faster-whisper model='%s' (device=%s, compute_type=%s, lang=%s, vad=%s).",
        resolved_model,
        resolved_device,
        resolved_compute,
        language,
        vad_filter,
    )
    model = WhisperModel(
        resolved_model,
        device=resolved_device,
        compute_type=resolved_compute,
    )

    segments_gen, info = model.transcribe(
        str(wav_path),
        language=language,
        word_timestamps=True,
        vad_filter=vad_filter,
        vad_parameters={"min_silence_duration_ms": 400},
        beam_size=5,
        initial_prompt=initial_prompt,
    )

    all_words: list[WordTiming] = []
    serialized_segments: list[dict[str, Any]] = []

    for seg in segments_gen:
        seg_words: list[dict[str, Any]] = []
        if seg.words:
            for w in seg.words:
                token = (w.word or "").strip()
                if not token:
                    continue
                wt = WordTiming(
                    word=token,
                    start=round(float(w.start), 3),
                    end=round(max(float(w.end), float(w.start) + 0.05), 3),
                    probability=round(float(getattr(w, "probability", 1.0)), 4),
                )
                all_words.append(wt)
                seg_words.append(wt.to_dict())
        serialized_segments.append(
            {
                "id": seg.id,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": (seg.text or "").strip(),
                "words": seg_words,
            }
        )

    payload = {
        "source": str(src),
        "language": getattr(info, "language", language),
        "language_probability": round(float(getattr(info, "language_probability", 1.0)), 4),
        "model": resolved_model,
        "device": resolved_device,
        "compute_type": resolved_compute,
        "text": " ".join(w.word for w in all_words),
        "segments": serialized_segments,
        "words": [w.to_dict() for w in all_words],
    }

    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    # Clean up temporary 16k WAV
    try:
        wav_path.unlink(missing_ok=True)
    except OSError:
        pass

    logger.info(
        "Transcription complete: %d word(s) exported to '%s'.",
        len(all_words),
        out_json,
    )
    return all_words


def load_words_from_json(json_path: Path | str) -> list[WordTiming]:
    """Load WordTiming list from a previously exported transcript JSON file."""
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)
    return [
        WordTiming(
            word=str(w["word"]).strip(),
            start=float(w["start"]),
            end=float(w["end"]),
            probability=float(w.get("probability", 1.0)),
        )
        for w in data.get("words", [])
        if str(w.get("word", "")).strip()
    ]


def words_from_script(
    text: str,
    start_sec: float,
    end_sec: float,
    *,
    export_json_path: Path | str | None = None,
) -> list[WordTiming]:
    """Distribute word-level timestamps proportionally across [start_sec, end_sec] for a script."""
    tokens = [tok for tok in text.strip().split() if tok]
    if not tokens:
        return []

    total_dur = max(0.2, end_sec - start_sec)
    # Weight each word by character count (+ slight pause weight on punctuation)
    weights = [
        max(2.0, len(tok) + (2.0 if tok.endswith(_SENTENCE_END_CHARS) else 0.0))
        for tok in tokens
    ]
    total_weight = sum(weights)

    words: list[WordTiming] = []
    cursor = start_sec
    for tok, weight in zip(tokens, weights):
        dur = total_dur * (weight / total_weight)
        w_end = min(end_sec, cursor + dur)
        words.append(WordTiming(word=tok, start=round(cursor, 3), end=round(w_end, 3)))
        cursor = w_end

    if export_json_path is not None:
        out = Path(export_json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": "script_override",
            "language": "pt",
            "text": text.strip(),
            "words": [w.to_dict() for w in words],
        }
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

    return words


def chunk_words(
    words: list[WordTiming],
    *,
    min_words: int = 2,
    max_words: int = 4,
    max_chars: int = 24,
    max_gap_sec: float = 0.6,
) -> list[list[WordTiming]]:
    """Group words into rhythmically balanced subtitle phrase chunks."""
    if not words:
        return []

    chunks: list[list[WordTiming]] = []
    current: list[WordTiming] = []
    current_chars = 0

    for idx, wt in enumerate(words):
        gap = (wt.start - current[-1].end) if current else 0.0
        next_chars = current_chars + (1 if current else 0) + len(wt.word)

        should_split = False
        if current:
            if gap > max_gap_sec:
                should_split = True
            elif len(current) >= max_words:
                should_split = True
            elif next_chars > max_chars and len(current) >= min_words:
                should_split = True
            elif current[-1].word.endswith(_SENTENCE_END_CHARS) and len(current) >= min_words:
                should_split = True

        if should_split:
            chunks.append(current)
            current = [wt]
            current_chars = len(wt.word)
        else:
            current.append(wt)
            current_chars = next_chars

        # Handle trailing chunk
        if idx == len(words) - 1 and current:
            chunks.append(current)

    # Rebalance a trailing 1-word orphan if the previous chunk has room
    if len(chunks) >= 2 and len(chunks[-1]) == 1 and len(chunks[-2]) >= min_words + 1:
        moved = chunks[-2].pop()
        chunks[-1].insert(0, moved)

    return chunks


def generate_ass_subtitles(
    words: list[WordTiming],
    output_ass_path: Path | str,
    style_config: dict[str, Any],
    *,
    video_width: int = 1080,
    video_height: int = 1920,
) -> Path:
    """Generate an ASS file with active-word karaoke/pop highlighting and safe-zone margins."""
    out_path = Path(output_ass_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    is_vertical = video_height > video_width
    font_name = str(style_config.get("font_name", "Montserrat"))
    font_size = int(style_config.get("font_size", 74 if is_vertical else 56))
    bold_flag = -1 if style_config.get("bold", True) else 0
    uppercase = bool(style_config.get("uppercase", False))

    primary_color = str(style_config.get("primary_color", "&H00FFFFFF"))
    highlight_color = str(style_config.get("highlight_color", "&H0000D7FF"))
    outline_color = str(style_config.get("outline_color", "&H00000000"))
    shadow_color = str(style_config.get("shadow_color", "&H90000000"))
    outline = float(style_config.get("outline", 5.5 if is_vertical else 4.0))
    shadow = float(style_config.get("shadow", 3.0 if is_vertical else 2.5))
    alignment = int(style_config.get("alignment", 2))

    margin_l = int(style_config.get("margin_l", 80 if is_vertical else 120))
    margin_r = int(style_config.get("margin_r", 140 if is_vertical else 120))
    margin_v = int(style_config.get("margin_v", 420 if is_vertical else 90))

    min_words = int(style_config.get("min_words_per_chunk", 2 if is_vertical else 5))
    max_words = int(style_config.get("max_words_per_chunk", 4 if is_vertical else 7))
    max_chars = int(style_config.get("max_chars_per_line", 22 if is_vertical else 44))

    active_scale = int(style_config.get("active_word_scale_pct", 112 if is_vertical else 108))
    pop_ms = int(style_config.get("pop_duration_ms", 90))
    inline_hl_color = _format_ass_inline_color(highlight_color)

    chunks = chunk_words(
        words,
        min_words=min_words,
        max_words=max_words,
        max_chars=max_chars,
    )

    header = f"""[Script Info]
Title: Automated PT-BR Active-Word Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {video_width}
PlayResY: {video_height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{primary_color},{highlight_color},{outline_color},{shadow_color},{bold_flag},0,0,0,100,100,0,0,1,{outline:.1f},{shadow:.1f},{alignment},{margin_l},{margin_r},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    for chunk in chunks:
        for active_idx, active_word in enumerate(chunk):
            ev_start = active_word.start
            # Hold line smoothly until next word in chunk starts (eliminating flicker)
            if active_idx < len(chunk) - 1:
                ev_end = max(active_word.end, chunk[active_idx + 1].start)
            else:
                ev_end = max(active_word.end, ev_start + 0.12)

            rendered_tokens: list[str] = []
            for idx, wt in enumerate(chunk):
                display = wt.word.upper() if uppercase else wt.word
                safe_txt = _escape_ass_text(display)
                if idx == active_idx:
                    tag = (
                        f"{{\\c{inline_hl_color}\\fscx100\\fscy100"
                        f"\\t(0,{pop_ms},\\fscx{active_scale}\\fscy{active_scale})}}"
                        f"{safe_txt}{{\\r}}"
                    )
                    rendered_tokens.append(tag)
                else:
                    rendered_tokens.append(safe_txt)

            line_text = " ".join(rendered_tokens)
            events.append(
                f"Dialogue: 0,{_format_ass_time(ev_start)},{_format_ass_time(ev_end)},"
                f"Default,,0,0,0,,{line_text}"
            )

    # Write UTF-8 with BOM so libass consistently detects UTF-8 on every platform
    with open(out_path, "w", encoding="utf-8-sig") as fh:
        fh.write(header)
        fh.write("\n".join(events))
        fh.write("\n")

    logger.info(
        "Generated ASS subtitles at '%s' (%d phrase chunk(s), %d active-word event(s)).",
        out_path,
        len(chunks),
        len(events),
    )
    return out_path
