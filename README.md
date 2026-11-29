# Editor de Vídeo Automatizado (FFmpeg + faster-whisper PT-BR)

Workspace modular e reutilizável para edição de vídeo de ponta a ponta via CLI ou plano declarativo (`edit_plan.json`), otimizado para Português Brasileiro (`pt`).

## Estrutura do Workspace

```text
Editor-de-V-deo/
├── .agents/skills/video-editor/SKILL.md  # Skill persistente do Google Antigravity
├── .venv/                                # Ambiente Python isolado (faster-whisper, fontTools)
├── assets/
│   ├── fonts/                            # Fontes Bold com cobertura completa PT-BR (Montserrat, Inter, Liberation Sans, DejaVu Sans)
│   └── presets/                          # vertical_reels_9x16.json & horizontal_youtube_16x9.json
├── input/                                # Vídeos brutos, trilhas musicais, overlays
├── work/                                 # Intermediários CFR, transcrições JSON, arquivos .ass
├── output/                               # MP4s finais prontos para publicação
├── scripts/
│   ├── check_env.py                      # Diagnóstico de hardware, FFmpeg, fontes e Whisper
│   ├── probe.py                          # Inspeção ffprobe e normalização VFR -> CFR
│   ├── cuts.py                           # Cortes exatos e remoção de silêncio com micro-crossfade
│   ├── audio.py                          # High-pass 80Hz, compressor, loudnorm -14 LUFS e ducking
│   ├── subtitles.py                      # Transcrição faster-whisper PT-BR e legendas .ass animadas
│   ├── effects.py                        # Jump zoom, Ken Burns sem jitter e transições xfade/acrossfade
│   ├── render.py                         # Exportação MP4 (H.264 crf 19, yuv420p, AAC 48kHz/192k, faststart)
│   └── edit_pipeline.py                  # Orquestrador CLI (flags ou --plan edit_plan.json)
└── requirements.txt                      # Dependências Python pinadas
```

## Quick Start

### 1. Verificar o Ambiente
```bash
.venv/bin/python scripts/check_env.py
```

### 2. Editar Vídeo Vertical (Reels / TikTok / Shorts — 9:16)
```bash
.venv/bin/python scripts/edit_pipeline.py \
  --input input/meu_video.mp4 \
  --output output/reel_pronto.mp4 \
  --preset vertical_reels_9x16 \
  --remove-silence \
  --zoom-mode jump --zoom-scale 1.10 --zoom-interval 4.0 \
  --subtitles \
  --cleanup-work
```

### 3. Editar Vídeo Horizontal (YouTube — 16:9) com Múltiplos Clipes e Música
```bash
.venv/bin/python scripts/edit_pipeline.py \
  --input input/cena1.mp4 --input input/cena2.mp4 \
  --output output/youtube_pronto.mp4 \
  --preset horizontal_youtube_16x9 \
  --transition dissolve --transition-duration 0.4 \
  --bg-music input/trilha.mp3 --bg-volume 0.16 --ducking \
  --subtitles \
  --cleanup-work
```

### 4. Executar via Plano Declarativo (`edit_plan.json`)
```bash
.venv/bin/python scripts/edit_pipeline.py --plan work/edit_plan.json
```
