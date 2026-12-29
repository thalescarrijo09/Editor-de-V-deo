#!/usr/bin/env python3
"""Batch studio-grade audio mixing, tactile UI SFX synthesis, subtle marimba pulse bed,
and two-pass EBU R128 -14.0 LUFS / -1.0 dBTP mastering for Sinal e Prazo "Na Prática" 2/6..6/6.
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

EP_AUDIO = {
    "ep2": {
        "frames": 472,
        "seed": 2032,
        "events": [
            (0.06, "chime_soft"), (0.38, "pop"),
            (0.90, "click"), (0.98, "key"), (1.07, "key"), (1.16, "key"), (1.25, "key"), (1.35, "key"),
            (1.64, "click"), (1.72, "key"), (1.82, "key"), (1.92, "key"), (2.02, "key"),
            (2.26, "click"), (2.34, "key"), (2.44, "key"), (2.54, "key"), (2.64, "key"),
            (2.85, "whoosh"),
            (3.01, "pop"), (3.25, "tick"), (3.95, "tick"), (4.58, "click"), (4.60, "triad"),
            (5.64, "whoosh"),
            (5.90, "pop_accent"), (6.30, "swoosh_light"), (6.85, "click"), (6.88, "triad"),
        ],
    },
    "ep3": {
        "frames": 488,
        "seed": 2033,
        "events": [
            (0.06, "chime_soft"), (0.38, "pop"),
            (1.12, "click"), (1.55, "swoosh_light"), (2.52, "tick"),
            (2.85, "whoosh"),
            (3.01, "pop"), (3.15, "tick"), (3.80, "tick"), (4.45, "tick"), (5.05, "pop_accent"),
            (5.64, "whoosh"),
            (5.95, "pop_accent"), (6.30, "swoosh_light"), (6.45, "tick"), (7.35, "tick"), (7.40, "triad"),
        ],
    },
    "ep4": {
        "frames": 492,
        "seed": 2034,
        "events": [
            (0.06, "chime_soft"), (0.38, "pop"),
            (1.48, "click"), (1.52, "pop_accent"),
            (2.38, "click"), (2.40, "triad"),
            (2.85, "whoosh"),
            (3.12, "pop_accent"), (3.35, "tick"), (3.75, "tick"), (4.45, "click"), (4.48, "triad"),
            (5.64, "whoosh"),
            (5.95, "pop_accent"), (6.30, "swoosh_light"), (6.95, "click"), (6.98, "triad"),
        ],
    },
    "ep5": {
        "frames": 396,
        "seed": 2035,
        "events": [
            (0.06, "chime_soft"), (0.38, "pop"),
            (0.95, "alert_tick"), (2.02, "tick"),
            (2.74, "whoosh"),
            (2.91, "pop"), (3.38, "alert_tick"), (4.65, "click"),
            (5.34, "whoosh"),
            (5.58, "pop_accent"), (5.92, "swoosh_light"), (5.98, "triad"),
        ],
    },
    "ep6": {
        "frames": 464,
        "seed": 2036,
        "events": [
            (0.06, "chime_soft"), (0.38, "pop"),
            (0.88, "tick"), (1.65, "tick"), (2.40, "tick"),
            (2.89, "whoosh"),
            (3.25, "pop_accent"), (3.85, "tick"), (4.82, "click"),
            (5.59, "whoosh"),
            (5.95, "tick"), (6.15, "pop_accent"), (6.45, "tick"), (7.05, "click"), (7.08, "triad"),
        ],
    },
}


def _bp(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, [lo / (0.5 * SR), hi / (0.5 * SR)], btype="band")
    return filtfilt(b, a, sig, axis=0)


def _lp(sig: np.ndarray, cut: float, order: int = 3) -> np.ndarray:
    b, a = butter(order, cut / (0.5 * SR), btype="low")
    return filtfilt(b, a, sig, axis=0)


def generate_bed(out_wav: Path, dur: float) -> Path:
    n = int(round(dur * SR))
    st = np.zeros((n, 2), dtype=np.float64)
    bpm = 112.0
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
        [440.00, 523.25, 659.25, 783.99],
    ]
    for bar in range(int(math.ceil(dur / bar_dur))):
        t0 = bar * bar_dur
        if t0 >= dur - 0.45:
            break
        s0 = int(round(t0 * SR))
        s1 = min(n, s0 + int(round((bar_dur + 0.1) * SR)))
        tt = np.arange(s1 - s0, dtype=np.float64) / SR
        env = np.minimum(1.0, tt / 0.10) * np.exp(-tt / 2.0)
        pl, pr = np.zeros_like(tt), np.zeros_like(tt)
        for i, fr in enumerate(chords[bar % 4]):
            det = 1.0 + (i - 1.5) * 0.001
            pl += np.sin(2 * math.pi * fr * det * tt)
            pr += np.sin(2 * math.pi * fr / det * tt + 0.2)
        st[s0:s1, 0] += pl * env * 0.042
        st[s0:s1, 1] += pr * env * 0.042
        for b_i, fr in enumerate(plucks[bar % 4]):
            bt = t0 + b_i * beat
            if bt >= dur - 0.35:
                break
            bs0 = int(round(bt * SR))
            bs1 = min(n, bs0 + int(round(0.30 * SR)))
            btt = np.arange(bs1 - bs0, dtype=np.float64) / SR
            m_env = (1.0 - np.exp(-btt / 0.004)) * np.exp(-btt / 0.095)
            tone = (np.sin(2 * math.pi * fr * btt) + 0.15 * np.sin(4 * math.pi * fr * btt) * np.exp(-btt * 22.0)) * m_env * 0.056
            pan = 0.42 if b_i % 2 == 0 else 0.58
            st[bs0:bs1, 0] += tone * (1.0 - pan * 0.3)
            st[bs0:bs1, 1] += tone * (0.7 + pan * 0.3)
    st = _lp(st, 6800.0)
    fi, fo = int(0.18 * SR), int(0.40 * SR)
    st[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    st[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
    st = (st / (np.max(np.abs(st)) + 1e-9)) * 0.72
    wavfile.write(str(out_wav), SR, (st * 32767.0).astype(np.int16))
    return out_wav


def generate_sfx(out_wav: Path, dur: float, events: list[tuple[float, str]], seed: int) -> Path:
    n = int(round(dur * SR))
    st = np.zeros((n, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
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
            put((np.sin(2 * math.pi * (1700.0 - 700.0 * tt / 0.038) * tt) * 0.46 + _bp(rng.standard_normal(len(tt)), 1800.0, 7200.0) * 0.25) * np.exp(-tt / 0.006))
        elif kind == "key":
            tt = np.arange(int(0.020 * SR), dtype=np.float64) / SR
            f0 = 1400.0 + rng.uniform(-160.0, 180.0)
            put((np.sin(2 * math.pi * f0 * tt) * 0.16 + _bp(rng.standard_normal(len(tt)), 2200.0, 6800.0) * 0.14) * np.exp(-tt / 0.0035))
        elif kind == "tick":
            tt = np.arange(int(0.028 * SR), dtype=np.float64) / SR
            put(np.sin(2 * math.pi * 1280.0 * tt) * np.exp(-tt / 0.005) * 0.24)
        elif kind == "alert_tick":
            tt = np.arange(int(0.11 * SR), dtype=np.float64) / SR
            a1 = np.sin(2 * math.pi * 880.0 * tt) * np.exp(-tt / 0.015) * 0.28
            dt = np.maximum(0.0, tt - 0.045)
            a2 = (tt >= 0.045) * np.sin(2 * math.pi * 660.0 * dt) * np.exp(-dt / 0.018) * 0.26
            put(a1 + a2)
        elif kind == "pop":
            tt = np.arange(int(0.070 * SR), dtype=np.float64) / SR
            f = 320.0 + 420.0 * (1.0 - np.exp(-tt / 0.016))
            put(np.sin(2 * math.pi * np.cumsum(f) / SR) * (1.0 - np.exp(-tt / 0.004)) * np.exp(-tt / 0.018) * 0.30)
        elif kind == "pop_accent":
            tt = np.arange(int(0.085 * SR), dtype=np.float64) / SR
            f = 380.0 + 520.0 * (1.0 - np.exp(-tt / 0.016))
            put(np.sin(2 * math.pi * np.cumsum(f) / SR) * (1.0 - np.exp(-tt / 0.004)) * np.exp(-tt / 0.022) * 0.38)
        elif kind == "whoosh":
            tt = np.arange(int(0.24 * SR), dtype=np.float64) / SR
            nz = _bp(rng.standard_normal(len(tt)), 260.0, 2200.0)
            env = np.sin(math.pi * tt / 0.24) ** 1.6
            pan = np.linspace(0.3, 0.7, len(tt))
            put(nz * env * 0.34 * (1.0 - pan), nz * env * 0.34 * pan)
        elif kind == "swoosh_light":
            tt = np.arange(int(0.18 * SR), dtype=np.float64) / SR
            nz = _bp(rng.standard_normal(len(tt)), 600.0, 3600.0)
            put(nz * (np.sin(math.pi * tt / 0.18) ** 1.4) * 0.22)
        elif kind == "chime_soft":
            tt = np.arange(int(0.42 * SR), dtype=np.float64) / SR
            put((np.sin(2 * math.pi * 659.25 * tt) * 0.20 + np.sin(2 * math.pi * 987.77 * tt) * 0.14) * (1.0 - np.exp(-tt / 0.006)) * np.exp(-tt / 0.15))
        elif kind == "triad":
            tt = np.arange(int(0.75 * SR), dtype=np.float64) / SR
            al, ar = np.zeros_like(tt), np.zeros_like(tt)
            for idx, (fr, dl) in enumerate([(523.25, 0.0), (659.25, 0.055), (783.99, 0.11)]):
                dt = np.maximum(0.0, tt - dl)
                env = (tt >= dl) * (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.24)
                w = (np.sin(2 * math.pi * fr * dt) + 0.16 * np.sin(4 * math.pi * fr * dt) * np.exp(-dt * 12.0)) * env * 0.24
                al += w * (0.62 if idx % 2 == 0 else 0.38)
                ar += w * (0.38 if idx % 2 == 0 else 0.62)
            put(al, ar)

    wavfile.write(str(out_wav), SR, (np.clip(st, -0.95, 0.95) * 32767.0).astype(np.int16))
    return out_wav


def master_episode(ep: str, cfg: dict) -> None:
    wd = Path(f"work/{ep}")
    dur = cfg["frames"] / 60.0
    vo_raw = wd / "narration_raw.wav"
    bed = generate_bed(wd / "bgm.wav", dur)
    sfx = generate_sfx(wd / "sfx.wav", dur, cfg["events"], cfg["seed"])

    vo_clean = wd / "vo_clean.wav"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(vo_raw),
        "-af", f"highpass=f=80,equalizer=f=3000:t=q:w=1.4:g=1.6,acompressor=threshold=-20dB:ratio=2.6:attack=10:release=110:makeup=1.5,apad=whole_dur={dur:.6f},atrim=0:{dur:.6f},aresample=48000",
        "-c:a", "pcm_s16le", str(vo_clean),
    ], check=True)

    mix_pre = wd / "mix_pre.wav"
    fc = (
        f"[0:a]asplit=2[vo_m][vo_sc];"
        f"[1:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS,volume=-21dB[bed];"
        f"[bed][vo_sc]sidechaincompress=threshold=0.025:ratio=5:attack=25:release=320[bed_d];"
        f"[2:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS,volume=-14dB[sfx];"
        f"[vo_m][bed_d][sfx]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,afade=t=out:st={dur-0.20:.3f}:d=0.20,aresample=48000[out]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(vo_clean), "-i", str(bed), "-i", str(sfx),
        "-filter_complex", fc, "-map", "[out]", "-c:a", "pcm_s16le", str(mix_pre),
    ], check=True)

    p1 = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(mix_pre),
        "-af", "loudnorm=I=-14.0:TP=-1.0:LRA=11.0:print_format=json", "-f", "null", "-"
    ], capture_output=True, text=True, check=True)
    st1 = json.loads(re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.DOTALL)[-1])
    af2 = (
        f"loudnorm=I=-14.0:TP=-1.0:LRA=11.0:"
        f"measured_I={st1['input_i']}:measured_TP={st1['input_tp']}:"
        f"measured_LRA={st1['input_lra']}:measured_thresh={st1['input_thresh']}:"
        f"offset={st1['target_offset']}:linear=true:print_format=summary,aresample=48000"
    )
    master = wd / "audio_master_14lufs.wav"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(mix_pre), "-af", af2, "-c:a", "pcm_s16le", str(master),
    ], check=True)

    p2 = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(master),
        "-af", "loudnorm=I=-14.0:TP=-1.0:LRA=11.0:print_format=json", "-f", "null", "-"
    ], capture_output=True, text=True, check=True)
    st2 = json.loads(re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", p2.stderr, re.DOTALL)[-1])
    print(f"[{ep}] Audio mastered: dur={dur:.3f}s | LUFS={st2['input_i']} | TP={st2['input_tp']}")


def main() -> int:
    for ep, cfg in EP_AUDIO.items():
        master_episode(ep, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
