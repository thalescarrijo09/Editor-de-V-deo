#!/usr/bin/env python3
"""Studio-grade audio mixing, tactile UI SFX synthesis, subtle marimba pulse bed,
and two-pass EBU R128 -14.0 LUFS / -1.0 dBTP mastering for Sinal e Prazo — Móveis Planejados (9:16).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

SR = 48000
WORK_DIR = Path("work")


def _bp(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, [lo / (0.5 * SR), hi / (0.5 * SR)], btype="band")
    return filtfilt(b, a, sig, axis=0)


def _lp(sig: np.ndarray, cut: float, order: int = 3) -> np.ndarray:
    b, a = butter(order, cut / (0.5 * SR), btype="low")
    return filtfilt(b, a, sig, axis=0)


def generate_subtle_saas_bed(out_wav: Path, duration_sec: float) -> Path:
    """Warm, clean minimalist SaaS marimba/pluck pulse bed."""
    n = int(round(duration_sec * SR))
    st = np.zeros((n, 2), dtype=np.float64)
    bpm = 108.0
    beat = 60.0 / bpm
    bar_dur = beat * 4.0

    chords = [
        [261.63, 329.63, 392.00, 493.88],
        [196.00, 293.66, 329.63, 392.00],
        [220.00, 261.63, 329.63, 392.00],
        [174.61, 220.00, 261.63, 329.63],
    ]
    plucks = [
        [523.25, 659.25, 783.99, 659.25],
        [587.33, 493.88, 392.00, 587.33],
        [523.25, 440.00, 659.25, 523.25],
        [440.00, 523.25, 659.25, 523.25],
    ]

    n_bars = int(math.ceil(duration_sec / bar_dur))
    for bar in range(n_bars):
        t0 = bar * bar_dur
        if t0 >= duration_sec - 1.1:
            break
        chord = chords[bar % 4]
        mel = plucks[bar % 4]

        s0 = int(round(t0 * SR))
        s1 = min(n, s0 + int(round((bar_dur + 0.1) * SR)))
        tt = np.arange(s1 - s0, dtype=np.float64) / SR
        env = np.minimum(1.0, tt / 0.14) * np.exp(-tt / 2.2)
        pl, pr = np.zeros_like(tt), np.zeros_like(tt)
        for i, fr in enumerate(chord):
            det = 1.0 + (i - 1.5) * 0.001
            pl += np.sin(2 * math.pi * fr * det * tt)
            pr += np.sin(2 * math.pi * fr / det * tt + 0.2)
        st[s0:s1, 0] += pl * env * 0.040
        st[s0:s1, 1] += pr * env * 0.040

        for b_i, fr in enumerate(mel):
            bt = t0 + b_i * beat
            if bt >= duration_sec - 1.3:
                break
            bs0 = int(round(bt * SR))
            bs1 = min(n, bs0 + int(round(0.32 * SR)))
            btt = np.arange(bs1 - bs0, dtype=np.float64) / SR
            m_env = (1.0 - np.exp(-btt / 0.004)) * np.exp(-btt / 0.095)
            tone = (
                np.sin(2 * math.pi * fr * btt)
                + 0.15 * np.sin(4 * math.pi * fr * btt) * np.exp(-btt * 22.0)
            ) * m_env * 0.055
            pan = 0.42 if b_i % 2 == 0 else 0.58
            st[bs0:bs1, 0] += tone * (1.0 - pan * 0.3)
            st[bs0:bs1, 1] += tone * (0.7 + pan * 0.3)

    st = _lp(st, 6800.0)
    fi = int(0.35 * SR)
    fo = int(1.0 * SR)
    st[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    st[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
    peak = np.max(np.abs(st)) + 1e-9
    st = (st / peak) * 0.72
    wavfile.write(str(out_wav), SR, (st * 32767.0).astype(np.int16))
    return out_wav


def generate_ui_sfx(out_wav: Path, duration_sec: float) -> Path:
    """Tactile UI SFX frame-synced to the 9:16 Móveis Planejados animation."""
    n = int(round(duration_sec * SR))
    st = np.zeros((n, 2), dtype=np.float64)
    rng = np.random.default_rng(2028)

    events = [
        # Scene 1 (0.00 - 10.25s)
        (0.10, "chime_soft"),
        (2.28, "pop"),          # Orçamento no WhatsApp
        (4.12, "pop"),          # Sinal no Pix
        (5.20, "pop"),          # Medição no caderno
        (7.18, "pop_accent"),   # Restante enorme na entrega?
        (9.95, "whoosh"),       # Radial zoom-whip into Scene 2
        # Scene 2 (10.25 - 20.65s)
        (10.55, "pop"),         # Caption 1
        (11.15, "tick"),        # 1 pedido vencido
        (12.02, "tick"),        # 1 prazo vencendo
        (12.84, "tick"),        # 4 pagamentos pendentes
        (13.68, "click"),       # Grab Clínica Sorriso card
        (15.18, "tick"),        # Etapa 1: Orçamento
        (16.22, "tick"),        # Etapa 2: Medição
        (17.20, "tick"),        # Etapa 3: Projeto aprovado
        (18.50, "tick"),        # Etapa 4: Produção
        (19.35, "pop"),         # Etapa 5: Instalação
        (20.42, "whoosh"),      # Rack-zoom into Scene 3
        # Scene 3 (20.65 - 27.90s)
        (20.80, "pop"),         # Medição vencida em VERMELHO!
        (21.55, "alert_tick"),  # Vencido há 1 dia + micro-shake
        (23.95, "pop"),         # Descubra pelo sistema...
        (24.30, "click"),       # Restante R$ 4.800,00
        (24.50, "swoosh_light"),# Coral underline swoosh
        (25.58, "pop_accent"),  # ...não pela cobrança do cliente!
        (27.68, "whoosh"),      # Slide into Scene 4
        # Scene 4 (27.90 - 35.75s)
        (28.15, "pop"),         # Entrou de sinal e saiu de material
        (29.45, "tick"),        # Entrou hoje count-up
        (31.25, "tick"),        # Saiu hoje count-up
        (32.32, "tick"),        # Saldo de hoje
        (32.92, "pop"),         # Quanto falta receber na hora!
        (34.10, "click"),       # Click A receber dos pedidos
        (34.14, "triad"),       # Warm chime on KPI completion
        (35.52, "whoosh"),      # Slide into Scene 5
        # Scene 5 (35.75 - 43.25s)
        (35.92, "pop"),         # Clientes pill
        (36.85, "pop"),         # Compras de MDF pill
        (38.22, "pop"),         # Estoque de ferragens pill
        (39.55, "whoosh"),      # Vertical slide Clientes -> Minha loja
        (40.70, "tick"),        # Logo da loja orbit
        (41.80, "tick"),        # Paleta de cores
        (42.26, "click"),       # Salvar paleta click
        (42.98, "whoosh"),      # 3D flip + radial wipe into Scene 6
        # Scene 6 (43.25 - 53.75s)
        (43.65, "pop_accent"),  # 3 VAGAS DE LOJA FUNDADORA
        (45.92, "pop"),         # Implantação R$ 197
        (48.95, "pop"),         # Mensalidade R$ 67/mês
        (50.32, "swoosh_light"),# Diagonal strikethrough on old price
        (51.55, "pop_accent"),  # CTA button sinaleprazo.com.br
        (52.80, "click"),       # Final CTA click
        (52.83, "triad"),       # Celebratory chime triad
    ]

    for t_sec, kind in events:
        s0 = int(round(t_sec * SR))
        if s0 < 0 or s0 >= n:
            continue

        def put(sl: np.ndarray, sr_arr: np.ndarray | None = None) -> None:
            s1 = min(n, s0 + len(sl))
            ln = s1 - s0
            st[s0:s1, 0] += sl[:ln]
            st[s0:s1, 1] += sl[:ln] if sr_arr is None else sr_arr[:ln]

        if kind == "click":
            tt = np.arange(int(0.038 * SR), dtype=np.float64) / SR
            sig = (
                np.sin(2 * math.pi * (1700.0 - 700.0 * tt / 0.038) * tt) * 0.45
                + _bp(rng.standard_normal(len(tt)), 1800.0, 7200.0) * 0.25
            ) * np.exp(-tt / 0.006)
            put(sig)
        elif kind == "tick":
            tt = np.arange(int(0.028 * SR), dtype=np.float64) / SR
            sig = np.sin(2 * math.pi * 1280.0 * tt) * np.exp(-tt / 0.005) * 0.24
            put(sig)
        elif kind == "alert_tick":
            tt = np.arange(int(0.11 * SR), dtype=np.float64) / SR
            a1 = np.sin(2 * math.pi * 880.0 * tt) * np.exp(-tt / 0.015) * 0.28
            dt = np.maximum(0.0, tt - 0.045)
            a2 = (tt >= 0.045) * np.sin(2 * math.pi * 660.0 * dt) * np.exp(-dt / 0.018) * 0.26
            put(a1 + a2)
        elif kind == "pop":
            tt = np.arange(int(0.070 * SR), dtype=np.float64) / SR
            f = 320.0 + 420.0 * (1.0 - np.exp(-tt / 0.016))
            sig = np.sin(2 * math.pi * np.cumsum(f) / SR) * (1.0 - np.exp(-tt / 0.004)) * np.exp(-tt / 0.018) * 0.30
            put(sig)
        elif kind == "pop_accent":
            tt = np.arange(int(0.085 * SR), dtype=np.float64) / SR
            f = 380.0 + 520.0 * (1.0 - np.exp(-tt / 0.016))
            sig = np.sin(2 * math.pi * np.cumsum(f) / SR) * (1.0 - np.exp(-tt / 0.004)) * np.exp(-tt / 0.022) * 0.38
            put(sig)
        elif kind == "whoosh":
            tt = np.arange(int(0.26 * SR), dtype=np.float64) / SR
            nz = _bp(rng.standard_normal(len(tt)), 260.0, 2200.0)
            env = np.sin(math.pi * tt / 0.26) ** 1.6
            pan = np.linspace(0.3, 0.7, len(tt))
            put(nz * env * 0.34 * (1.0 - pan), nz * env * 0.34 * pan)
        elif kind == "swoosh_light":
            tt = np.arange(int(0.18 * SR), dtype=np.float64) / SR
            nz = _bp(rng.standard_normal(len(tt)), 600.0, 3600.0)
            env = np.sin(math.pi * tt / 0.18) ** 1.4
            put(nz * env * 0.22)
        elif kind == "chime_soft":
            tt = np.arange(int(0.45 * SR), dtype=np.float64) / SR
            sig = (
                np.sin(2 * math.pi * 659.25 * tt) * 0.20 + np.sin(2 * math.pi * 987.77 * tt) * 0.14
            ) * (1.0 - np.exp(-tt / 0.006)) * np.exp(-tt / 0.16)
            put(sig)
        elif kind == "triad":
            tt = np.arange(int(0.85 * SR), dtype=np.float64) / SR
            al, ar = np.zeros_like(tt), np.zeros_like(tt)
            for idx, (fr, dl) in enumerate([(523.25, 0.0), (659.25, 0.055), (783.99, 0.11)]):
                dt = np.maximum(0.0, tt - dl)
                env = (tt >= dl) * (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.28)
                w = (
                    np.sin(2 * math.pi * fr * dt)
                    + 0.16 * np.sin(4 * math.pi * fr * dt) * np.exp(-dt * 12.0)
                ) * env * 0.24
                al += w * (0.62 if idx % 2 == 0 else 0.38)
                ar += w * (0.38 if idx % 2 == 0 else 0.62)
            put(al, ar)

    st = np.clip(st, -0.95, 0.95)
    wavfile.write(str(out_wav), SR, (st * 32767.0).astype(np.int16))
    return out_wav


def main() -> int:
    vo_raw = WORK_DIR / "narration_raw.wav"
    target_dur = 53.750  # Exact match to 3225 frames @ 60fps

    bed_wav = generate_subtle_saas_bed(WORK_DIR / "bgm_marimba.wav", target_dur)
    sfx_wav = generate_ui_sfx(WORK_DIR / "sfx_ui.wav", target_dur)

    vo_clean = WORK_DIR / "narration_clean.wav"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(vo_raw),
        "-af", f"highpass=f=80,equalizer=f=3000:t=q:w=1.4:g=1.6,acompressor=threshold=-20dB:ratio=2.6:attack=10:release=110:makeup=1.5,apad=whole_dur={target_dur:.6f},atrim=0:{target_dur:.6f},aresample=48000",
        "-c:a", "pcm_s16le", str(vo_clean),
    ], check=True)

    mix_pre = WORK_DIR / "audio_mix_pre.wav"
    fc = (
        f"[0:a]asplit=2[vo_m][vo_sc];"
        f"[1:a]atrim=0:{target_dur:.6f},asetpts=PTS-STARTPTS,volume=-21dB[bed];"
        f"[bed][vo_sc]sidechaincompress=threshold=0.025:ratio=5:attack=25:release=320[bed_d];"
        f"[2:a]atrim=0:{target_dur:.6f},asetpts=PTS-STARTPTS,volume=-14dB[sfx];"
        f"[vo_m][bed_d][sfx]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,afade=t=out:st={target_dur-0.25:.3f}:d=0.25,aresample=48000[out]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(vo_clean), "-i", str(bed_wav), "-i", str(sfx_wav),
        "-filter_complex", fc, "-map", "[out]",
        "-c:a", "pcm_s16le", str(mix_pre),
    ], check=True)

    p1 = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(mix_pre),
        "-af", "loudnorm=I=-14.0:TP=-1.0:LRA=11.0:print_format=json",
        "-f", "null", "-"
    ], capture_output=True, text=True, check=True)
    stats = json.loads(re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.DOTALL)[-1])
    af2 = (
        f"loudnorm=I=-14.0:TP=-1.0:LRA=11.0:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true:print_format=summary,aresample=48000"
    )
    master_wav = WORK_DIR / "audio_master_14lufs.wav"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(mix_pre), "-af", af2, "-c:a", "pcm_s16le", str(master_wav),
    ], check=True)

    p_chk = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(master_wav),
        "-af", "loudnorm=I=-14.0:TP=-1.0:LRA=11.0:print_format=json",
        "-f", "null", "-"
    ], capture_output=True, text=True, check=True)
    st2 = json.loads(re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", p_chk.stderr, re.DOTALL)[-1])
    dur_out = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(master_wav)
    ], text=True).strip())
    print("AUDIO MASTER VERIFIED:", json.dumps({
        "file": str(master_wav),
        "duration_s": round(dur_out, 3),
        "integrated_lufs": st2["input_i"],
        "true_peak_dbtp": st2["input_tp"],
        "lra_lu": st2["input_lra"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
