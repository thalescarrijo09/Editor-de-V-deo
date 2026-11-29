---
name: video-editor
description: Automated modular video editing pipeline for Brazilian Portuguese (PT-BR) and general video production using FFmpeg and faster-whisper. Activate whenever the user asks to edit a video, remove silences, cut clips, normalize audio, duck background music, add dynamic zooms or transitions, reframe 9:16 Reels/Shorts or 16:9 YouTube, transcribe PT-BR speech, or burn in animated active-word subtitles.
---

# Video Editor Automation Skill (`video-editor`)

## Activation Triggers
Use this skill whenever the user supplies raw footage (in `input/`, `/home/antigravity/upload/`, or any workspace path) or asks to:
- Cut/trim footage or automatically remove silences/pauses
- Clean up voice audio, apply EBU R128 loudness normalization (`-14 LUFS`), mix/duck background music, or replace audio
- Transcribe Brazilian Portuguese (`pt`) speech with word-level timestamps and burn in animated karaoke/pop-highlighted `.ass` subtitles
- Reframe footage to `1080x1920` (vertical 9:16 Reels/TikTok/Shorts) or `1920x1080` (horizontal 16:9 YouTube) with `center_crop` or `blurred_pillarbox`
- Apply punch-in jump zooms, smooth Ken Burns motion, or `xfade`/`acrossfade` scene transitions
- Render a production web/mobile MP4 (`libx264`, `yuv420p`, `aac 48kHz/192k`, `+faststart`)

## Workspace Paths & Virtual Environment
- **Repository Root:** `/home/antigravity/thalescarrijo09/Editor-de-V-deo`
- **Virtual Environment:** `.venv/bin/python` (activate with `source .venv/bin/activate` or invoke `.venv/bin/python` directly)
- **Folders:**
  - `input/` — Raw videos, background music tracks, overlays
  - `work/` — Intermediates, CFR clips, Whisper JSON transcripts, `.ass` files
  - `output/` — Final rendered MP4 deliverables
  - `assets/fonts/` — Verified PT-BR fonts (`Montserrat-Bold.ttf`, `Montserrat-ExtraBold.ttf`, `LiberationSans-Bold.ttf`, `DejaVuSans-Bold.ttf`, `Inter-Bold.otf`)
  - `assets/presets/` — `vertical_reels_9x16.json`, `horizontal_youtube_16x9.json`
  - `scripts/` — Modular engine (`probe.py`, `cuts.py`, `audio.py`, `subtitles.py`, `effects.py`, `render.py`, `edit_pipeline.py`, `check_env.py`)

## Pre-Flight Check
Before a complex session (or if an environment issue occurs), verify dependencies:
```bash
.venv/bin/python scripts/check_env.py --no-init-whisper
```
To also verify Whisper model loading:
```bash
.venv/bin/python scripts/check_env.py --init-whisper
```

## CLI Invocation Patterns

### 1. Standard Vertical Reels / Shorts / TikTok Edit (CLI Flags)
```bash
.venv/bin/python scripts/edit_pipeline.py \
  --input input/raw_clip.mp4 \
  --output output/reel_final.mp4 \
  --preset vertical_reels_9x16 \
  --remove-silence \
  --zoom-mode jump --zoom-scale 1.10 --zoom-interval 4.0 \
  --subtitles \
  --cleanup-work
```

### 2. Multi-Clip YouTube 16:9 Edit with Transitions & Ducked BGM
```bash
.venv/bin/python scripts/edit_pipeline.py \
  --input input/scene1.mp4 --input input/scene2.mp4 \
  --output output/youtube_final.mp4 \
  --preset horizontal_youtube_16x9 \
  --transition smoothleft --transition-duration 0.4 \
  --bg-music input/music.mp3 --bg-volume 0.16 --ducking \
  --whisper-model small \
  --cleanup-work
```

### 3. Declarative JSON Edit Plan (`--plan edit_plan.json`)
Prefer generating a declarative `work/edit_plan.json` for complex multi-step natural-language requests:
```json
{
  "preset": "vertical_reels_9x16",
  "inputs": ["input/clip1.mp4", "input/clip2.mp4"],
  "output": "output/final_video.mp4",
  "video": {
    "framing_mode": "center_crop",
    "crf": 19,
    "fps": 30
  },
  "silence_removal": {
    "enabled": true,
    "noise_db": -35.0,
    "min_silence_duration": 0.45,
    "speech_pad_sec": 0.12,
    "crossfade_ms": 20
  },
  "cuts": {
    "mode": "keep",
    "ranges": [{"start": 0.0, "end": 45.0}]
  },
  "audio": {
    "enabled": true,
    "highpass_hz": 80,
    "denoise": false,
    "compress": true,
    "loudnorm": {"enabled": true, "target_lufs": -14.0, "true_peak": -1.0, "lra": 11.0},
    "bg_music_path": null,
    "bg_music_volume": 0.18,
    "ducking": true,
    "replace_audio_path": null
  },
  "effects": {
    "zoom": {
      "enabled": true,
      "mode": "jump",
      "scale": 1.10,
      "interval_sec": 4.0,
      "emphasis_intervals": null
    },
    "transition": {
      "type": "fade",
      "duration_sec": 0.35,
      "split_at_sec": null
    }
  },
  "subtitles": {
    "enabled": true,
    "language": "pt",
    "whisper_model": "small",
    "vad_filter": true,
    "font_name": "Montserrat",
    "uppercase": false,
    "script_text": null,
    "transcript_json": null
  },
  "cleanup_work": true
}
```
Execute with:
```bash
.venv/bin/python scripts/edit_pipeline.py --plan work/edit_plan.json
```

## Preset Schema Summary
- **`vertical_reels_9x16.json`**: `1080x1920`, `30fps`, `Montserrat` Bold (`74px`), `2–4` words/chunk, safe-zone margins `MarginL=80`, `MarginR=140`, `MarginV=420` (avoids Reels/TikTok/Shorts UI overlays), gold active-word pop (`112%` over `90ms`).
- **`horizontal_youtube_16x9.json`**: `1920x1080`, `30fps`, `Inter` Bold (`56px`), `5–7` words/chunk, safe-zone margins `MarginL=120`, `MarginR=120`, `MarginV=90`, gold active-word pop (`108%` over `90ms`).

## FFmpeg Filter Conventions
1. **CFR First:** Always probe with `scripts/probe.py` and normalize VFR mobile footage (`-fps_mode cfr -vf fps=30`) before cutting or applying effects.
2. **Zero-Drift Silence Splices:** When joining speech segments with `acrossfade=d=0.020:c1=tri:c2=tri`, trim `0.020s` from non-final video segment ends so video length matches audio length with zero cumulative A/V drift.
3. **Broadcast Audio:** Chain `highpass=f=80`, optional `afftdn=nf=-25:tn=1`, `acompressor`, and two-pass EBU R128 `loudnorm=I=-14:TP=-1.0:LRA=11` (auto-falling back to single-pass on silent clips).
4. **BGM Ducking:** Split processed voice with `asplit=2` and key `sidechaincompress=threshold=0.03:ratio=6:attack=30:release=350` on the background track before `amix=...:normalize=0,alimiter=limit=0.95`.
5. **Jitter-Free Zooms:** Use segment-based `scale` + center `crop` for punch-in jump zooms, and 2x–3x supersampled `zoompan` (`d=1`) for smooth Ken Burns motion.
6. **Subtitle Rendering:** Always write `.ass` files in UTF-8 (`utf-8-sig`) and pass escaped `ass=filename='...':fontsdir='.../assets/fonts'` so `libass` loads bundled fonts with full PT-BR diacritics (`á à â ã é ê í ó ô õ ú ç`).

## Troubleshooting Rules
- **VFR A/V Desync:** Never bypass Stage 1 CFR normalization on phone recordings (iOS/Android screen or camera captures).
- **Missing Accents / Boxes in Subtitles:** Confirm `fontsdir` points to `assets/fonts/` and `font_name` matches `Montserrat`, `Inter`, `Liberation Sans`, or `DejaVu Sans`.
- **Whisper OOM or Slow CPU Transcription:** On CPU-only VMs with <= 8 GiB RAM, keep `compute_type="int8"` and `whisper_model="small"`. Only use `medium` or `large-v3` when explicitly requested or when CUDA GPU is detected.
- **No Speech Detected in Short/Noisy Clips:** Lower `--noise-db` (e.g., `-40`) for quiet voices, or pass `--no-remove-silence` if background music is baked into the source audio.
- **Uploaded User Files:** Check `/home/antigravity/upload/` if the user uploaded a file via chat and copy/symlink it into `input/` before running the pipeline.
