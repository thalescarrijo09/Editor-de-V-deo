#!/usr/bin/env python3
"""Broadcast-grade 105.00s (01:45) Full HD 1920x1080 SaaS Commercial Engine.

Executes the exact 9-scene frame-accurate Edit Decision List (EDL) for the
Google Sheets SaaS management platform with:
  - Calibrated clean-frame masking (eliminating Windows taskbar, browser chrome,
    and floating screen-share overlay in Scenes 1-6 & 9; intentionally revealing
    the official Google Apps Script/Sheets browser bar in Scenes 7 & 8)
  - 2.5D perspective tilt, smooth cubic-Bezier camera zooms/pans, 450%-500%
    frame-blended speed ramps, whip-cuts, directional wipes, and modal blur
  - 2x-supersampled crisp vector motion graphics (pulsing emerald outlines,
    sequential KPI highlights, animated padlock snap, sheen-pulsing CTA button)
  - Verbatim Brazilian Portuguese (pt-BR) typography & 9-scene neural VO mix
  - Dynamic corporate-tech electronic soundtrack (120 BPM) with exact scene
    energy automation + frame-locked SFX mastered to -14 LUFS / -1.0 dBTP.
"""

from __future__ import annotations

import glob
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "input"
WORK_DIR = PROJECT_ROOT / "work"
OUTPUT_DIR = PROJECT_ROOT / "output"
FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"

FONT_EXTRABOLD = FONTS_DIR / "Montserrat-ExtraBold.ttf"
FONT_BOLD = FONTS_DIR / "Montserrat-Bold.ttf"

OUT_W = 1920
OUT_H = 1080
OUT_FPS = 30.0
TOTAL_DUR = 105.0
TOTAL_FRAMES = int(round(TOTAL_DUR * OUT_FPS))  # 3150 frames exact
SR = 48000

# Native source dimensions calibrated via ffprobe
SRC_W = 854
SRC_H = 480


def resolve_source_video() -> Path:
    """Resolve source video defensively ('desgne sem nome*' or 'Design sem nome*')."""
    for pattern in ("input/desgne sem nome*", "input/Design sem nome*", "input/*sem nome*"):
        matches = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
        if matches:
            return Path(matches[0])
    raise FileNotFoundError("Could not locate source screen recording in input/.")


# ---------------------------------------------------------------------------
# Easing & Motion Curves (Physical Cubic-Bezier / Smooth Curves)
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease_out(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def ease_out_quint(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 5


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# ---------------------------------------------------------------------------
# Fast Random-Access Frame Reader with Caching & Speed-Ramp Blending
# ---------------------------------------------------------------------------
class SourceVideoReader:
    """Fast sequential/seeking source frame reader with clean frame-blending on speed ramps."""

    def __init__(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open source video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 60.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.dur = self.total / self.fps
        self._cur_idx = -1
        self._cache: dict[int, np.ndarray] = {}

    def get_frame_at_idx(self, idx: int) -> np.ndarray:
        idx = max(0, min(self.total - 1, idx))
        if idx in self._cache:
            return self._cache[idx]
        if idx != self._cur_idx + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frm = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx - 1))
            ok, frm = self.cap.read()
            if not ok:
                frm = np.zeros((SRC_H, SRC_W, 3), dtype=np.uint8)
        self._cur_idx = idx
        if len(self._cache) > 90:
            self._cache.clear()
        self._cache[idx] = frm
        return frm

    def sample(self, sec: float, *, speed_blur: float = 1.0) -> np.ndarray:
        """Sample source at `sec`; blend 3 micro-samples cleanly during fast 450-500% speed ramps."""
        sec = max(0.0, min(self.dur - 0.02, sec))
        base_idx = int(round(sec * self.fps))
        if speed_blur <= 1.8:
            return self.get_frame_at_idx(base_idx)
        # Clean 3-tap temporal motion blend during rapid speed ramps
        step = max(1, int(round(speed_blur * 0.45)))
        f0 = self.get_frame_at_idx(base_idx - step).astype(np.float32)
        f1 = self.get_frame_at_idx(base_idx).astype(np.float32)
        f2 = self.get_frame_at_idx(base_idx + step).astype(np.float32)
        return np.clip(0.25 * f0 + 0.50 * f1 + 0.25 * f2, 0, 255).astype(np.uint8)

    def close(self) -> None:
        self.cap.release()


# ---------------------------------------------------------------------------
# Precision Clean-Frame Viewport & 2.5D Perspective Engine
# ---------------------------------------------------------------------------
def crop_and_scale_viewport(
    src_bgr: np.ndarray,
    *,
    zoom: float = 1.0,
    focus_x: float = 427.0,
    focus_y: float = 246.0,
    y_min: int = 48,
    y_max: int = 454,
    x_min: int = 0,
    x_max: int = SRC_W,
    sharpen: float = 0.32,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Crop clean safe-bounded 16:9 viewport centered around (focus_x, focus_y) and scale to 1920x1080.

    Returns `(frame_1080p, (vx0, vy0, vw, vh))` in native source coordinates so vector overlays
    can map source UI bounding boxes directly into exact 1920x1080 canvas coordinates!
    """
    avail_w = float(x_max - x_min)
    avail_h = float(y_max - y_min)
    # Maximum 16:9 viewport fitting inside [x_min..x_max, y_min..y_max]
    if avail_w / avail_h >= 16.0 / 9.0:
        base_h = avail_h
        base_w = avail_h * (16.0 / 9.0)
    else:
        base_w = avail_w
        base_h = avail_w * (9.0 / 16.0)

    z = max(1.0, float(zoom))
    vw = base_w / z
    vh = base_h / z

    vx0 = focus_x - vw / 2.0
    vy0 = focus_y - vh / 2.0
    vx0 = max(float(x_min), min(float(x_max) - vw, vx0))
    vy0 = max(float(y_min), min(float(y_max) - vh, vy0))

    # Light sharpening at native 854x480 source resolution (5x faster than 1080p unsharp, crisp UI edges!)
    if sharpen > 0.0:
        blur_s = cv2.GaussianBlur(src_bgr, (0, 0), 0.85)
        src_sharp = cv2.addWeighted(src_bgr, 1.0 + sharpen, blur_s, -sharpen, 0)
    else:
        src_sharp = src_bgr

    # Sub-pixel accurate affine warp directly into 1920x1080 (zero integer crop jitter!)
    sx = OUT_W / vw
    sy = OUT_H / vh
    M = np.array([[sx, 0.0, -vx0 * sx], [0.0, sy, -vy0 * sy]], dtype=np.float32)
    out = cv2.warpAffine(src_sharp, M, (OUT_W, OUT_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, (vx0, vy0, vw, vh)


def map_src_rect_to_1080(
    rect: tuple[float, float, float, float],
    vp: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Map native source rect (x0, y0, x1, y1) through viewport `vp` into 1920x1080 pixels."""
    rx0, ry0, rx1, ry1 = rect
    vx0, vy0, vw, vh = vp
    sx, sy = OUT_W / vw, OUT_H / vh
    return (
        int(round((rx0 - vx0) * sx)),
        int(round((ry0 - vy0) * sy)),
        int(round((rx1 - vx0) * sx)),
        int(round((ry1 - vy0) * sy)),
    )


def apply_25d_tilt(frame_1080: np.ndarray, backdrop: np.ndarray, *, angle_deg: float = 4.0, drift_x: float = 0.0, drift_y: float = 0.0, scale: float = 0.90) -> np.ndarray:
    """Render subtle 2.5D perspective tilt card floating over dark studio backdrop."""
    h, w = OUT_H, OUT_W
    rad = math.radians(angle_deg)
    dx_p = int(round(w * 0.032 * (angle_deg / 4.0)))
    dy_p = int(round(h * 0.038 * abs(math.sin(rad)) * 10.0))
    margin_x = int(round(w * (1.0 - scale) * 0.5))
    margin_y = int(round(h * (1.0 - scale) * 0.5))

    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([
        [margin_x + drift_x, margin_y - dy_p * 0.5 + drift_y],
        [w - margin_x - dx_p + drift_x, margin_y + dy_p + drift_y],
        [w - margin_x - dx_p + drift_x, h - margin_y - dy_p + drift_y],
        [margin_x + drift_x, h - margin_y + dy_p * 0.5 + drift_y],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(frame_1080, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((h, w), 255, dtype=np.uint8), M, (w, h), flags=cv2.INTER_LINEAR)

    # Fast 1/4-res studio shadow blur (16x faster, identical soft falloff!)
    m_small = cv2.resize(mask, (480, 270), interpolation=cv2.INTER_AREA)
    sh_small = cv2.GaussianBlur(m_small, (19, 19), 0)
    sh_mask = cv2.resize(sh_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    out = backdrop.astype(np.float32) * (1.0 - 0.55 * sh_mask[:, :, None])
    m_f = (mask.astype(np.float32) / 255.0)[:, :, None]
    out = out * (1.0 - m_f) + warped.astype(np.float32) * m_f

    pts_i = dst_pts.astype(np.int32).reshape((-1, 1, 2))
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    cv2.polylines(out_u8, [pts_i], True, (240, 170, 90), 2, cv2.LINE_AA)
    return out_u8


def build_navy_backdrop() -> np.ndarray:
    """Create deep executive navy-blue radial gradient backdrop with subtle ambient lighting."""
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    cx, cy = OUT_W * 0.62, OUT_H * 0.44
    dist = np.sqrt(((xx - cx) / (OUT_W * 0.68)) ** 2 + ((yy - cy) / (OUT_H * 0.68)) ** 2)
    glow = np.exp(-dist * dist * 1.9)
    b = 24.0 + 96.0 * glow + 18.0 * (1.0 - yy / OUT_H)
    g = 11.0 + 48.0 * glow + 8.0 * (1.0 - yy / OUT_H)
    r = 6.0 + 20.0 * glow
    d2 = np.sqrt(((xx - OUT_W * 0.14) / (OUT_W * 0.42)) ** 2 + ((yy - OUT_H * 0.85) / (OUT_H * 0.42)) ** 2)
    g2 = np.exp(-d2 * d2 * 2.4)
    b += 45.0 * g2
    g += 28.0 * g2
    return np.clip(np.stack([b, g, r], axis=2), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Vector VFX & Kinetic Typography Compositing (2x Supersampled PIL RGBA)
# ---------------------------------------------------------------------------
def composite_bgra(frame_bgr: np.ndarray, spr_bgra: np.ndarray, cx: float, cy: float, *, scale: float = 1.0, alpha: float = 1.0) -> None:
    if alpha <= 0.005 or scale <= 0.04:
        return
    oh, ow = spr_bgra.shape[:2]
    nw = max(2, int(round(ow * scale)))
    nh = max(2, int(round(oh * scale)))
    if nw != ow or nh != oh:
        spr = cv2.resize(spr_bgra, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    else:
        spr = spr_bgra

    x0 = int(round(cx - nw / 2.0))
    y0 = int(round(cy - nh / 2.0))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(OUT_W, x0 + nw), min(OUT_H, y0 + nh)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    crop = spr[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    a = (crop[:, :, 3:4].astype(np.float32) / 255.0) * float(alpha)
    roi = frame_bgr[dy0:dy1, dx0:dx1].astype(np.float32)
    frame_bgr[dy0:dy1, dx0:dx1] = np.clip(roi * (1.0 - a) + crop[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)


def draw_glow_rect(
    frame: np.ndarray,
    rect_1080: tuple[int, int, int, int],
    *,
    color_bgr: tuple[int, int, int] = (120, 245, 70),
    pulse_phase: float = 0.0,
    thickness: int = 4,
    alpha: float = 1.0,
) -> None:
    """Draw pulsing luminous vector rectangle around a UI target (ROI-scoped for high speed)."""
    if alpha <= 0.01:
        return
    x0, y0, x1, y1 = rect_1080
    x0, y0 = max(2, x0), max(2, y0)
    x1, y1 = min(OUT_W - 3, x1), min(OUT_H - 3, y1)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return
    pad = 24
    bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
    bx1, by1 = min(OUT_W, x1 + pad), min(OUT_H, y1 + pad)
    pulse = 0.72 + 0.28 * math.sin(pulse_phase)

    sub = np.zeros((by1 - by0, bx1 - bx0, 3), dtype=np.uint8)
    cv2.rectangle(sub, (x0 - bx0, y0 - by0), (x1 - bx0, y1 - by0), color_bgr, thickness + 6, cv2.LINE_AA)
    glow = cv2.GaussianBlur(sub, (21, 21), 0)
    a_g = 0.65 * pulse * alpha
    roi = frame[by0:by1, bx0:bx1]
    roi[:] = np.clip(roi.astype(np.float32) + glow.astype(np.float32) * a_g, 0, 255).astype(np.uint8)
    core = roi.copy()
    cv2.rectangle(core, (x0 - bx0, y0 - by0), (x1 - bx0, y1 - by0), color_bgr, thickness, cv2.LINE_AA)
    cv2.addWeighted(core, alpha * pulse, roi, 1.0 - alpha * pulse, 0, roi)


def draw_click_pulse(frame: np.ndarray, pt_1080: tuple[int, int], progress: float, *, color_bgr: tuple[int, int, int] = (255, 210, 80)) -> None:
    """Animated circular light pulse beneath cursor click."""
    if progress < 0.0 or progress > 1.0:
        return
    cx, cy = pt_1080
    r = int(round(12 + 46 * ease_out(progress)))
    a = (1.0 - progress) ** 1.4
    pad = r + 10
    bx0, by0 = max(0, cx - pad), max(0, cy - pad)
    bx1, by1 = min(OUT_W, cx + pad), min(OUT_H, cy + pad)
    if bx1 <= bx0 or by1 <= by0:
        return
    roi = frame[by0:by1, bx0:bx1]
    overlay = roi.copy()
    cv2.circle(overlay, (cx - bx0, cy - by0), r, color_bgr, 4, cv2.LINE_AA)
    cv2.circle(overlay, (cx - bx0, cy - by0), max(4, r // 2), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.75 * a, roi, 1.0 - 0.75 * a, 0, roi)


def apply_focus_vignette(frame: np.ndarray, keep_rect: tuple[int, int, int, int], *, darken: float = 0.25, blur_outside: int = 0) -> np.ndarray:
    """Softly darken (and optionally blur) outside `keep_rect` using fast 1/4-res blur."""
    x0, y0, x1, y1 = keep_rect
    m_small = np.zeros((270, 480), dtype=np.float32)
    cv2.rectangle(m_small, (max(0, x0 // 4), max(0, y0 // 4)), (min(480, x1 // 4), min(270, y1 // 4)), 1.0, -1)
    m_small = cv2.GaussianBlur(m_small, (19, 19), 0)
    mask = cv2.resize(m_small, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)[:, :, None]
    if blur_outside > 0:
        f_small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
        k = max(3, (blur_outside // 2) * 2 + 1)
        f_blur = cv2.resize(cv2.GaussianBlur(f_small, (k, k), 0), (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        bg_dark = f_blur.astype(np.float32) * (1.0 - darken)
    else:
        bg_dark = frame.astype(np.float32) * (1.0 - darken)
    return np.clip(frame.astype(np.float32) * mask + bg_dark * (1.0 - mask), 0, 255).astype(np.uint8)


def make_text_banner(
    text: str,
    *,
    font_size: int = 44,
    bg_rgba: tuple[int, int, int, int] = (10, 18, 36, 224),
    text_rgba: tuple[int, int, int, int] = (255, 255, 255, 255),
    accent_rgba: tuple[int, int, int, int] = (56, 189, 248, 255),
    pad_x: int = 38,
    pad_y: int = 20,
    radius: int = 18,
    left_bar: bool = True,
    padlock_closed: float | None = None,
    width_override: int | None = None,
) -> np.ndarray:
    """Render 2x-supersampled WCAG-AAA high-contrast Portuguese kinetic title/badge as BGRA."""
    ss = 2
    font = ImageFont.truetype(str(FONT_EXTRABOLD), font_size * ss)
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    bb = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    icon_w = int(font_size * 1.15 * ss) if padlock_closed is not None else 0
    bar_w = int(10 * ss) if left_bar else 0
    box_w = max(width_override * ss if width_override else 0, tw + pad_x * 2 * ss + icon_w + bar_w)
    box_h = th + pad_y * 2 * ss
    m = 28 * ss
    cw, ch = box_w + m * 2, box_h + m * 2

    # Drop shadow
    sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((m, m + 8 * ss, m + box_w, m + box_h + 8 * ss), radius=radius * ss, fill=(0, 0, 0, 145))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=12 * ss))

    fg = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(fg)
    d.rounded_rectangle((m, m, m + box_w, m + box_h), radius=radius * ss, fill=bg_rgba, outline=(accent_rgba[0], accent_rgba[1], accent_rgba[2], 190), width=2 * ss)

    if left_bar:
        d.rounded_rectangle((m + 8 * ss, m + 12 * ss, m + 16 * ss, m + box_h - 12 * ss), radius=4 * ss, fill=accent_rgba)

    tx_start = m + pad_x * ss + bar_w
    if padlock_closed is not None:
        # Animated minimalist vector padlock (shackle descends smoothly as padlock_closed 0 -> 1!)
        cx_l = tx_start + int(icon_w * 0.36)
        cy_l = m + box_h // 2 + int(6 * ss)
        bw_l = int(font_size * 0.36 * ss)
        bh_l = int(font_size * 0.30 * ss)
        lift = int((1.0 - clamp01(padlock_closed)) * 12 * ss)
        sh_r = int(bw_l * 0.65)
        d.arc(
            (cx_l - sh_r, cy_l - bh_l - sh_r - lift, cx_l + sh_r, cy_l - bh_l + sh_r - lift),
            start=180, end=360, fill=accent_rgba, width=max(4, int(5 * ss)),
        )
        # Shackle stems
        d.line([(cx_l - sh_r, cy_l - bh_l - lift), (cx_l - sh_r, cy_l - bh_l + 4 * ss)], fill=accent_rgba, width=max(4, int(5 * ss)))
        if padlock_closed > 0.25:
            d.line([(cx_l + sh_r, cy_l - bh_l - lift), (cx_l + sh_r, cy_l - bh_l + 4 * ss)], fill=accent_rgba, width=max(4, int(5 * ss)))
        # Lock body
        d.rounded_rectangle((cx_l - bw_l, cy_l - bh_l + 2 * ss, cx_l + bw_l, cy_l + bh_l), radius=6 * ss, fill=accent_rgba)
        # Keyhole dot
        d.ellipse((cx_l - 4 * ss, cy_l - 2 * ss, cx_l + 4 * ss, cy_l + 6 * ss), fill=bg_rgba)
        tx_start += icon_w

    if width_override is not None:
        tx = m + (box_w - tw) // 2 - bb[0]
    else:
        tx = tx_start - bb[0]
    ty = m + (box_h - th) // 2 - bb[1]
    d.text((tx, ty), text, font=font, fill=text_rgba)

    comb = Image.alpha_composite(sh, fg).resize((cw // ss, ch // ss), Image.LANCZOS)
    return cv2.cvtColor(np.array(comb, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)


def make_cta_button(text: str, sheen_pos: float) -> np.ndarray:
    """Render elevated glowing CTA pill button with smooth animated sheen highlight."""
    ss = 2
    font = ImageFont.truetype(str(FONT_EXTRABOLD), 38 * ss)
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    bb = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    bw, bh = tw + 116 * ss, th + 54 * ss
    m = 36 * ss
    cw, ch = bw + m * 2, bh + m * 2

    # Luminous cobalt-cyan glow shadow
    sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((m, m + 10 * ss, m + bw, m + bh + 10 * ss), radius=bh // 2, fill=(37, 130, 255, 165))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=18 * ss))

    fg = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(fg)
    d.rounded_rectangle((m, m, m + bw, m + bh), radius=bh // 2, fill=(37, 99, 235, 255), outline=(147, 197, 253, 255), width=3 * ss)

    # Subtle diagonal sheen sweep across pill
    sx = m + int(sheen_pos * bw)
    sheen = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    sd.polygon([(sx - 40 * ss, m), (sx + 25 * ss, m), (sx - 15 * ss, m + bh), (sx - 80 * ss, m + bh)], fill=(255, 255, 255, 65))
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((m, m, m + bw, m + bh), radius=bh // 2, fill=255)
    sheen.putalpha(Image.composite(sheen.split()[3], Image.new("L", (cw, ch), 0), mask))
    fg = Image.alpha_composite(fg, sheen)

    d2 = ImageDraw.Draw(fg)
    tx = m + (bw - tw) // 2 - bb[0]
    ty = m + (bh - th) // 2 - bb[1]
    d2.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))

    comb = Image.alpha_composite(sh, fg).resize((cw // ss, ch // ss), Image.LANCZOS)
    return cv2.cvtColor(np.array(comb, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)


def make_floating_card(img_1080: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Create rounded-corner floating UI showcase card with studio drop shadow (BGRA)."""
    resized = cv2.resize(img_1080, (target_w, target_h), interpolation=cv2.INTER_AREA)
    rgba = cv2.cvtColor(resized, cv2.COLOR_BGR2RGBA)
    pil_card = Image.fromarray(rgba)
    pad = 44
    cw, ch = target_w + pad * 2, target_h + pad * 2
    radius = 26

    # Rounded mask
    mask = Image.new("L", (target_w, target_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, target_w, target_h), radius=radius, fill=255)
    pil_card.putalpha(mask)

    # Soft shadow
    sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((pad, pad + 18, pad + target_w, pad + target_h + 18), radius=radius, fill=(0, 4, 16, 180))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=24))

    sh.alpha_composite(pil_card, (pad, pad))
    # Subtle glass border
    ImageDraw.Draw(sh).rounded_rectangle((pad, pad, pad + target_w, pad + target_h), radius=radius, outline=(120, 185, 255, 160), width=3)
    return cv2.cvtColor(np.array(sh, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)


# ---------------------------------------------------------------------------
# Audio Synthesis: Corporate-Tech Electronic Soundtrack + Precision UI SFX
# ---------------------------------------------------------------------------
def _lp(sig: np.ndarray, cutoff: float, order: int = 3) -> np.ndarray:
    b, a = butter(order, cutoff / (0.5 * SR), btype="low")
    return filtfilt(b, a, sig, axis=0)


def _bp(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, [lo / (0.5 * SR), hi / (0.5 * SR)], btype="band")
    return filtfilt(b, a, sig, axis=0)


def generate_corporate_tech_music(out_wav: Path, duration_sec: float = TOTAL_DUR) -> Path:
    """Synthesize modern 120 BPM corporate-tech electronic soundtrack with dynamic scene energy curve."""
    n = int(round(duration_sec * SR))
    st = np.zeros((n, 2), dtype=np.float64)
    rng = np.random.default_rng(1080)

    bpm = 120.0
    beat = 60.0 / bpm   # 0.50s per beat, 2.00s per bar -> aligns crisply to whole-second EDL cuts!
    bar_dur = beat * 4.0

    # Uplifting corporate-tech progression: Am9 -> Fmaj7 -> Cmaj9 -> G6
    roots = [110.00, 87.31, 130.81, 98.00]
    pads = [
        [220.00, 261.63, 329.63, 392.00, 493.88],
        [174.61, 220.00, 261.63, 329.63, 392.00],
        [261.63, 329.63, 392.00, 493.88, 587.33],
        [196.00, 246.94, 293.66, 329.63, 392.00],
    ]
    arps = [
        [440.00, 523.25, 659.25, 493.88, 659.25, 523.25, 440.00, 392.00],
        [349.23, 440.00, 523.25, 659.25, 523.25, 440.00, 349.23, 329.63],
        [523.25, 659.25, 783.99, 659.25, 587.33, 523.25, 493.88, 392.00],
        [392.00, 493.88, 587.33, 659.25, 587.33, 493.88, 392.00, 329.63],
    ]

    n_bars = int(math.ceil(duration_sec / bar_dur))
    for bar in range(n_bars):
        t_bar = bar * bar_dur
        if t_bar >= duration_sec - 1.5:
            break
        c_idx = bar % 4
        root = roots[c_idx]
        chord = pads[c_idx]
        arp = arps[c_idx]

        # 1. Warm shimmering synth pad across bar
        s0 = int(round(t_bar * SR))
        s1 = min(n, s0 + int(round((bar_dur + 0.15) * SR)))
        tt = np.arange(s1 - s0, dtype=np.float64) / SR
        env_p = np.minimum(1.0, tt / 0.12) * np.exp(-np.maximum(0.0, tt - bar_dur * 0.85) / 0.25)
        pl, pr = np.zeros_like(tt), np.zeros_like(tt)
        for i, fr in enumerate(chord):
            det = 1.0 + (i - 2) * 0.0016
            pl += np.sin(2 * math.pi * fr * det * tt) + 0.18 * np.sin(4 * math.pi * fr * tt)
            pr += np.sin(2 * math.pi * fr / det * tt + 0.3) + 0.18 * np.sin(4 * math.pi * fr * tt)
        st[s0:s1, 0] += pl * env_p * 0.036
        st[s0:s1, 1] += pr * env_p * 0.036

        # 2. Clean pulsing 8th-note synth bass (driving corporate-tech groove)
        for eighth in range(8):
            bt0 = t_bar + eighth * 0.5 * beat
            if bt0 >= duration_sec - 2.0:
                break
            bs0 = int(round(bt0 * SR))
            bs1 = min(n, bs0 + int(round(0.24 * SR)))
            btt = np.arange(bs1 - bs0, dtype=np.float64) / SR
            b_env = (1.0 - np.exp(-btt / 0.008)) * np.exp(-btt / 0.11)
            vel = 1.0 if eighth % 2 == 0 else 0.65
            # Slight sub-punch + warm saw-like harmonic blend
            bass = (np.sin(2 * math.pi * root * btt) + 0.45 * np.sin(4 * math.pi * root * btt) + 0.18 * np.sin(6 * math.pi * root * btt)) * b_env * 0.115 * vel
            st[bs0:bs1, 0] += bass
            st[bs0:bs1, 1] += bass

        # 3. Crisp minimal electronic percussion (four-on-floor soft tech kick + crisp clap/hat)
        for b_i in range(4):
            kt0 = t_bar + b_i * beat
            if kt0 >= duration_sec - 2.2:
                break
            ks0 = int(round(kt0 * SR))
            ks1 = min(n, ks0 + int(round(0.18 * SR)))
            ktt = np.arange(ks1 - ks0, dtype=np.float64) / SR
            f_sw = 46.0 + 110.0 * np.exp(-ktt / 0.024)
            kick = np.sin(2 * math.pi * np.cumsum(f_sw) / SR) * np.exp(-ktt / 0.075) * 0.21
            st[ks0:ks1, 0] += kick
            st[ks0:ks1, 1] += kick

            # Minimal snare/clap on beats 2 & 4
            if b_i in (1, 3) and t_bar >= 4.0:
                cs1 = min(n, ks0 + int(round(0.095 * SR)))
                ctt = np.arange(cs1 - ks0, dtype=np.float64) / SR
                clap = _bp(rng.standard_normal(len(ctt)), 1200.0, 6200.0) * np.exp(-ctt / 0.022) * 0.085
                st[ks0:cs1, 0] += clap * 0.92
                st[ks0:cs1, 1] += clap * 1.08

        # 4. Crisp 16th-note tech hi-hat shimmer + subtle melodic arpeggio
        for step in range(8):
            at0 = t_bar + step * 0.5 * beat
            if at0 >= duration_sec - 2.2:
                break
            as0 = int(round(at0 * SR))
            # Hi-hat
            hs1 = min(n, as0 + int(round(0.045 * SR)))
            htt = np.arange(hs1 - as0, dtype=np.float64) / SR
            hat = _bp(rng.standard_normal(len(htt)), 6500.0, 13500.0) * np.exp(-htt / 0.011) * (0.028 if step % 2 else 0.016)
            st[as0:hs1, 0] += hat * 0.85
            st[as0:hs1, 1] += hat * 1.15
            # Pluck arp (active during driving groove & finale)
            if t_bar >= 2.0:
                ps1 = min(n, as0 + int(round(0.28 * SR)))
                ptt = np.arange(ps1 - as0, dtype=np.float64) / SR
                fr = arp[step]
                p_env = (1.0 - np.exp(-ptt / 0.004)) * np.exp(-ptt / 0.095)
                plk = (np.sin(2 * math.pi * fr * ptt) + 0.24 * np.sin(4 * math.pi * fr * ptt) * np.exp(-ptt * 12.0)) * p_env * 0.036
                pan = 0.35 if step % 2 == 0 else 0.65
                st[as0:ps1, 0] += plk * (1.0 - pan * 0.35)
                st[as0:ps1, 1] += plk * (0.65 + pan * 0.35)

    # Clean resolving final tonic chord at 01:42.0 -> smooth tail fade ending at exact 01:45.00
    f0 = int(round(102.0 * SR))
    f_len = n - f0
    ftt = np.arange(f_len, dtype=np.float64) / SR
    f_env = (1.0 - np.exp(-ftt / 0.04)) * np.exp(-ftt / 1.15) * np.clip((3.0 - ftt) / 0.45, 0.0, 1.0)
    for idx, fr in enumerate([130.81, 261.63, 329.63, 392.00, 523.25, 659.25]):
        w_f = np.sin(2 * math.pi * fr * ftt) * f_env * 0.068
        st[f0:n, 0] += w_f * (0.95 if idx % 2 == 0 else 1.05)
        st[f0:n, 1] += w_f * (1.05 if idx % 2 == 0 else 0.95)

    # Apply exact EDL dynamic energy automation curve!
    t_axis = np.arange(n, dtype=np.float64) / SR
    gain = np.ones(n, dtype=np.float64)
    # 00:00-00:10: Rising energy entry
    m_rise = t_axis < 10.0
    gain[m_rise] = 0.72 + 0.28 * (t_axis[m_rise] / 10.0)
    # 01:14-01:28 (74..88s): Controlled -7 dB ducking (0.44x) for maximum vocal authority during Google Sheets proof
    m_duck = (t_axis >= 74.0) & (t_axis < 88.0)
    gain[m_duck] = 0.44
    # Smooth transitions around 74s and 88s (0.5s ramp)
    for edge, g_lo, g_hi in [(74.0, 1.0, 0.44), (88.0, 0.44, 1.05)]:
        m_e = (t_axis >= edge - 0.35) & (t_axis <= edge + 0.35)
        p = (t_axis[m_e] - (edge - 0.35)) / 0.70
        gain[m_e] = g_lo + (g_hi - g_lo) * (0.5 * (1.0 - np.cos(math.pi * p)))
    # 01:28-01:37: Full body swell (1.05)
    m_sw = (t_axis >= 88.35) & (t_axis < 97.0)
    gain[m_sw] = 1.05
    # 01:37-01:45: Emotional crescendo (1.05 -> 1.25) into smooth fade-out to silence at exact 105.00s
    m_fin = (t_axis >= 97.0) & (t_axis < 102.5)
    gain[m_fin] = 1.05 + 0.22 * ((t_axis[m_fin] - 97.0) / 5.5)
    m_out = t_axis >= 102.5
    gain[m_out] = 1.27 * np.clip((105.0 - t_axis[m_out]) / 2.5, 0.0, 1.0) ** 1.4

    st = _lp(st, 11500.0) * gain[:, None]
    peak = np.max(np.abs(st)) + 1e-9
    st = (st / peak) * 0.80
    wavfile.write(str(out_wav), SR, np.clip(st * 32767.0, -32767, 32767).astype(np.int16))
    return out_wav


def generate_sfx_stem(out_wav: Path, duration_sec: float, events: list[tuple[float, str]]) -> Path:
    """Synthesize frame-accurate broadcast UI & cinematic SFX stem."""
    n = int(round(duration_sec * SR))
    st = np.zeros((n, 2), dtype=np.float64)
    rng = np.random.default_rng(2026)

    for t_sec, kind in events:
        s0 = int(round(t_sec * SR))
        if s0 < 0 or s0 >= n:
            continue

        def add_sig(sig_l: np.ndarray, sig_r: np.ndarray | None = None) -> None:
            s1 = min(n, s0 + len(sig_l))
            ln = s1 - s0
            st[s0:s1, 0] += sig_l[:ln]
            st[s0:s1, 1] += (sig_l[:ln] if sig_r is None else sig_r[:ln])

        if kind == "bass_impact":
            tt = np.arange(int(0.65 * SR), dtype=np.float64) / SR
            f = 36.0 + 145.0 * np.exp(-tt / 0.045)
            sub = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.22) * 0.72
            hit = _bp(rng.standard_normal(len(tt)), 200.0, 2800.0) * np.exp(-tt / 0.04) * 0.28
            add_sig(sub + hit)
        elif kind == "click":
            tt = np.arange(int(0.045 * SR), dtype=np.float64) / SR
            sig = np.sin(2 * math.pi * (1450.0 - 500.0 * tt / 0.045) * tt) * np.exp(-tt / 0.008) * 0.42
            add_sig(sig)
        elif kind == "musical_click":
            tt = np.arange(int(0.12 * SR), dtype=np.float64) / SR
            sig = (np.sin(2 * math.pi * 1760.0 * tt) + 0.35 * np.sin(2 * math.pi * 2637.0 * tt)) * np.exp(-tt / 0.032) * 0.34
            add_sig(sig)
        elif kind == "whoosh":
            tt = np.arange(int(0.28 * SR), dtype=np.float64) / SR
            nz = _bp(rng.standard_normal(len(tt)), 320.0, 2600.0)
            env = np.sin(math.pi * tt / 0.28) ** 1.5
            pan = np.linspace(0.25, 0.75, len(tt))
            add_sig(nz * env * 0.38 * (1.0 - pan), nz * env * 0.38 * pan)
        elif kind == "metallic_whoosh":
            tt = np.arange(int(0.32 * SR), dtype=np.float64) / SR
            nz = _bp(rng.standard_normal(len(tt)), 500.0, 4800.0)
            tone = np.sin(2 * math.pi * np.linspace(480.0, 1400.0, len(tt)) * tt) * 0.14
            env = np.sin(math.pi * tt / 0.32) ** 1.4
            pan = np.linspace(0.8, 0.2, len(tt))
            add_sig((nz * 0.42 + tone) * env * (1.0 - pan * 0.4), (nz * 0.42 + tone) * env * (0.6 + pan * 0.4))
        elif kind == "whatsapp_chime":
            tt = np.arange(int(0.36 * SR), dtype=np.float64) / SR
            n1 = np.sin(2 * math.pi * 987.77 * tt) * np.exp(-tt / 0.08) * 0.32
            dt = np.maximum(0.0, tt - 0.085)
            n2 = (tt >= 0.085) * np.sin(2 * math.pi * 1318.51 * dt) * np.exp(-dt / 0.12) * 0.36
            add_sig(n1 + n2)
        elif kind == "confirm_bell":
            tt = np.arange(int(0.55 * SR), dtype=np.float64) / SR
            s = (np.sin(2 * math.pi * 1046.5 * tt) * 0.30 + np.sin(2 * math.pi * 1567.98 * tt) * 0.22) * (1.0 - np.exp(-tt / 0.005)) * np.exp(-tt / 0.18)
            add_sig(s)
        elif kind == "airy_flip":
            tt = np.arange(int(0.24 * SR), dtype=np.float64) / SR
            nz = _bp(rng.standard_normal(len(tt)), 1200.0, 6800.0) * np.sin(math.pi * tt / 0.24) * 0.24
            sw = np.sin(2 * math.pi * np.linspace(600.0, 1200.0, len(tt)) * tt) * np.exp(-tt / 0.09) * 0.15
            add_sig(nz + sw)
        elif kind == "harmonic_chord":
            tt = np.arange(int(1.20 * SR), dtype=np.float64) / SR
            acc_l, acc_r = np.zeros_like(tt), np.zeros_like(tt)
            for idx, (fr, dl) in enumerate([(523.25, 0.0), (659.25, 0.04), (783.99, 0.08), (1046.50, 0.12)]):
                dt = np.maximum(0.0, tt - dl)
                env = (tt >= dl) * (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 0.45)
                w = (np.sin(2 * math.pi * fr * dt) + 0.18 * np.sin(4 * math.pi * fr * dt) * np.exp(-dt * 6.0)) * env * 0.22
                acc_l += w * (0.65 if idx % 2 == 0 else 0.35)
                acc_r += w * (0.35 if idx % 2 == 0 else 0.65)
            add_sig(acc_l, acc_r)
        elif kind == "padlock_snap":
            tt = np.arange(int(0.14 * SR), dtype=np.float64) / SR
            # Crisp double-click mechanical padlock bolt snap
            c1 = _bp(rng.standard_normal(len(tt)), 1600.0, 6200.0) * np.exp(-tt / 0.010) * 0.45
            dt = np.maximum(0.0, tt - 0.042)
            c2 = (tt >= 0.042) * (_bp(rng.standard_normal(len(tt)), 2200.0, 8200.0) + 0.5 * np.sin(2 * math.pi * 2400.0 * dt)) * np.exp(-dt / 0.012) * 0.52
            add_sig(c1 + c2)
        elif kind == "badge_pop":
            tt = np.arange(int(0.08 * SR), dtype=np.float64) / SR
            f = 340.0 + 480.0 * (1.0 - np.exp(-tt / 0.016))
            sig = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.022) * 0.32
            add_sig(sig)

    st = np.clip(st, -0.95, 0.95)
    wavfile.write(str(out_wav), SR, (st * 32767.0).astype(np.int16))
    return out_wav


# ---------------------------------------------------------------------------
# Main 9-Scene Timeline Compositor (Exact 105.00s / 3150 Frames)
# ---------------------------------------------------------------------------
def main() -> int:
    t_run = time.time()
    src_path = resolve_source_video()
    vo_manifest_path = WORK_DIR / "vo_scenes" / "manifest.json"
    if not vo_manifest_path.exists():
        raise FileNotFoundError("Voiceover manifest missing at work/vo_scenes/manifest.json")

    reader = SourceVideoReader(src_path)
    backdrop_navy = build_navy_backdrop()

    # Pre-render static high-contrast PT-BR kinetic titles & badges (100% verbatim EDL!)
    b_chega = make_text_banner("CHEGA DE MENSALIDADES", font_size=52, accent_rgba=(56, 189, 248, 255))
    b_sis_sheets = make_text_banner("SISTEMA PRÓPRIO NO GOOGLE SHEETS", font_size=44, accent_rgba=(52, 211, 153, 255))
    b_exec = make_text_banner("CONTROLE EXECUTIVO EM TEMPO REAL", font_size=36, accent_rgba=(99, 102, 241, 255))
    b_kanban = make_text_banner("KANBAN + WHATSAPP EM 1 CLIQUE", font_size=36, accent_rgba=(34, 197, 94, 255))
    b_baixa = make_text_banner("BAIXA AUTOMÁTICA DE ESTOQUE E CAIXA", font_size=40, accent_rgba=(52, 211, 153, 255))
    b_360 = make_text_banner("MODO ESCURO E CLARO • GESTÃO 360°", font_size=38, accent_rgba=(96, 165, 250, 255))
    b_audit = make_text_banner("LOG DE AUDITORIA INTEGRADO", font_size=32, accent_rgba=(250, 204, 21, 255))
    b_whitelabel = make_text_banner("100% WHITE-LABEL • A CARA DA SUA MARCA", font_size=42, accent_rgba=(59, 130, 246, 255))
    b_db_sheets = make_text_banner("BANCO DE DADOS NO GOOGLE SHEETS", font_size=40, bg_rgba=(8, 15, 30, 238), accent_rgba=(34, 197, 94, 255), width_override=1240, left_bar=False)
    b_sync_rt = make_text_banner("SINCRONIZAÇÃO EM TEMPO REAL", font_size=40, bg_rgba=(8, 15, 30, 238), accent_rgba=(16, 185, 129, 255), width_override=1240, left_bar=False)
    b_no_domain = make_text_banner("SEM COMPRA DE DOMÍNIO OU HOSPEDAGEM", font_size=38, bg_rgba=(8, 15, 30, 238), accent_rgba=(56, 189, 248, 255))

    # Scene 9 cascading left-side value stack badges
    b_v1 = make_text_banner("ZERO MENSALIDADE", font_size=34, accent_rgba=(52, 211, 153, 255), width_override=540)
    b_v2 = make_text_banner("SEM DOMÍNIO OU HOSPEDAGEM", font_size=30, accent_rgba=(56, 189, 248, 255), width_override=540)
    b_v3 = make_text_banner("100% SEU NO GOOGLE", font_size=34, accent_rgba=(99, 102, 241, 255), width_override=540)

    # Scene 9 End-Card Headline
    b_end_head = make_text_banner(
        "TENHA SEU SISTEMA PRÓPRIO HOJE",
        font_size=64,
        bg_rgba=(0, 0, 0, 0),
        accent_rgba=(0, 0, 0, 0),
        left_bar=False,
        pad_x=20,
        pad_y=12,
    )

    # Pre-render Scene 9 floating blue dashboard card once (source 02:46.2 clean cropped)
    blue_dash_raw = reader.sample(166.2)
    blue_dash_1080, _ = crop_and_scale_viewport(blue_dash_raw, zoom=1.0, focus_x=427.0, focus_y=251.0, y_min=48, y_max=454)
    blue_card_72 = make_floating_card(blue_dash_1080, int(OUT_W * 0.72), int(OUT_H * 0.72))

    # Helper for animated Scene 08 padlock badge frames
    padlock_cache: dict[int, np.ndarray] = {}

    def get_padlock_badge(closed_val: float) -> np.ndarray:
        q = int(round(clamp01(closed_val) * 10))
        if q not in padlock_cache:
            padlock_cache[q] = make_text_banner(
                "SEUS DADOS 100% SEGUROS",
                font_size=38,
                bg_rgba=(8, 15, 30, 238),
                accent_rgba=(52, 211, 153, 255),
                left_bar=False,
                padlock_closed=q / 10.0,
            )
        return padlock_cache[q]

    # QA target timestamps required by <quality_assurance_and_delivery>
    qa_times = [0.5, 2.5, 12.0, 16.5, 31.0, 34.0, 41.0, 46.5, 52.0, 66.5, 72.5, 85.5, 91.0, 100.5, 103.5]
    qa_frame_map = {int(round(sec * OUT_FPS)): sec for sec in qa_times}
    qa_captures: dict[float, np.ndarray] = {}

    # Stream raw BGR frames straight into H.264 High Profile CRF 17 (bt709)
    video_only = WORK_DIR / "commercial_visual_1080p.mp4"
    ff_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{OUT_FPS:.0f}",
        "-i", "pipe:0",
        "-c:v", "libx264", "-profile:v", "high",
        "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        str(video_only),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    prev_frame_for_trans: np.ndarray | None = None

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / OUT_FPS
        frame = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)

        # ===================================================================
        # SCENE 01 | 00:00.00 – 00:10.00 | OPENING HOOK & VALUE PROPOSITION
        # ===================================================================
        if t < 10.0:
            if t < 1.0:
                # Shot 1A: Dark Mode General Dashboard rapid punch-in 100% -> 125% (ease-out)
                p = ease_out(t / 1.0)
                src_f = reader.sample(0.4 + t * 0.9)
                frame, _ = crop_and_scale_viewport(src_f, zoom=lerp(1.00, 1.25, p), focus_x=427.0, focus_y=237.0, y_min=48, y_max=426)
            elif t < 2.0:
                # Shot 1B: Horizontal whip cut -> White-Label color switch (orange -> green -> blue)
                lt = t - 1.0
                if lt < 0.34:
                    src_f = reader.sample(158.7 + lt * 0.4)   # orange
                elif lt < 0.67:
                    src_f = reader.sample(161.6 + (lt - 0.34) * 0.4)  # green
                else:
                    src_f = reader.sample(163.1 + (lt - 0.67) * 0.4)  # blue
                frame, _ = crop_and_scale_viewport(src_f, zoom=1.10, focus_x=427.0, focus_y=251.0, y_min=48, y_max=454)
                # Horizontal whip blur on first 4 frames of transition
                if lt < 0.14:
                    k_whip = max(3, int(round((1.0 - lt / 0.14) * 28)) * 2 + 1)
                    kern = np.zeros((1, k_whip), dtype=np.float32)
                    kern[0, :] = 1.0 / k_whip
                    frame = cv2.filter2D(frame, -1, kern)
            elif t < 3.0:
                # Shot 1C: Hard cut to Row 12 Google Sheets + pulsing luminous vector outline
                lt = t - 2.0
                src_f = reader.sample(222.5 + lt * 1.2)
                frame, vp = crop_and_scale_viewport(src_f, zoom=lerp(1.15, 1.32, ease_out(lt)), focus_x=310.0, focus_y=348.0, y_min=48, y_max=454)
                r12 = map_src_rect_to_1080((6, 350, 846, 367), vp)
                draw_glow_rect(frame, r12, color_bgr=(130, 255, 80), pulse_phase=lt * 16.0, thickness=5)
            else:
                # Shot 1D (03.00 - 10.00): 4-degree 2.5D perspective tilt Dark Mode Dashboard + floating drift
                lt = (t - 3.0) / 7.0
                src_f = reader.sample(74.2 + lt * 2.5)
                flat_dash, _ = crop_and_scale_viewport(src_f, zoom=1.02, focus_x=427.0, focus_y=251.0, y_min=48, y_max=454)
                drift_x = math.sin(lt * math.pi) * 18.0
                drift_y = math.cos(lt * math.pi * 1.5) * 10.0
                frame = apply_25d_tilt(flat_dash, backdrop_navy, angle_deg=4.0, drift_x=drift_x, drift_y=drift_y, scale=0.89)

            # Scene 01 Kinetic Typography
            if 1.0 <= t <= 4.0:
                a_in = ease_out(min(1.0, (t - 1.0) / 0.25))
                if t > 3.72:
                    p_ex = (t - 3.72) / 0.28
                    a_out = 1.0 - ease_in_out(p_ex)
                    dy = -65.0 * ease_in_out(p_ex)
                else:
                    a_out = 1.0
                    dy = (1.0 - a_in) * 28.0
                composite_bgra(frame, b_chega, OUT_W / 2.0, 128 + dy, alpha=a_in * a_out)
            if 5.0 <= t <= 9.0:
                a_in = ease_out(min(1.0, (t - 5.0) / 0.30))
                a_out = 1.0 - ease_in_out(max(0.0, (t - 8.65) / 0.35))
                composite_bgra(frame, b_sis_sheets, OUT_W / 2.0, 968 + (1.0 - a_in) * 22.0, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 02 | 00:10.00 – 00:22.00 | EXECUTIVE DASHBOARD & REAL-TIME KPIS
        # ===================================================================
        elif t < 22.0:
            if t < 14.0:
                # Shot 2A: Stabilize flat frontal 0° + smooth zoom 100% -> 138% on Meta Mensal + 25% depth vignette
                p = ease_in_out((t - 10.0) / 4.0)
                src_f = reader.sample(74.2 + p * 2.2)
                z = lerp(1.00, 1.38, p)
                fx = lerp(427.0, 488.0, p)
                fy = lerp(251.0, 185.0, p)
                frame, vp = crop_and_scale_viewport(src_f, zoom=z, focus_x=fx, focus_y=fy, y_min=48, y_max=454)
                meta_rect = map_src_rect_to_1080((132, 160, 845, 208), vp)
                frame = apply_focus_vignette(frame, meta_rect, darken=0.25 * ease_out(min(1.0, (t - 10.0) / 0.8)))
            elif t < 19.0:
                # Shot 2B: 'Tudo' filter (R$ 154.284, R$ 68.715, R$ 85.569, 55,5%) + smooth pan across 4 KPI cards + sequential luminous glow!
                lt = t - 14.0
                p = ease_in_out(lt / 5.0)
                src_f = reader.sample(86.4 + (lt / 5.0) * 4.4)
                fx = lerp(285.0, 685.0, p)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.42, focus_x=fx, focus_y=267.0, y_min=48, y_max=454)
                kpi_boxes = [
                    (138, 224, 304, 311, (255, 190, 90)),
                    (314, 224, 480, 311, (110, 130, 255)),
                    (490, 224, 656, 311, (120, 245, 90)),
                    (666, 224, 832, 311, (245, 180, 70)),
                ]
                active_k = min(3, int(lt / 1.25))
                k_local = (lt - active_k * 1.25) / 1.25
                k_alpha = math.sin(math.pi * clamp01(k_local)) ** 0.55
                kr = map_src_rect_to_1080(kpi_boxes[active_k][:4], vp)
                draw_glow_rect(frame, kr, color_bgr=kpi_boxes[active_k][4], pulse_phase=lt * 10.0, thickness=5, alpha=k_alpha)
            else:
                # Shot 2C (19.00 - 22.00): Lower charts ('Fluxo de Caixa no Período' & 'Formas de Pagamento') zoomed to 130%
                lt = (t - 19.0) / 3.0
                src_f = reader.sample(76.9 + lt * 0.8)  # Clean dark dashboard scrolled down with ZERO recorder banner!
                frame, _ = crop_and_scale_viewport(src_f, zoom=lerp(1.26, 1.34, ease_in_out(lt)), focus_x=500.0, focus_y=392.0, y_min=48, y_max=454)

            # Title: 00:11.00 - 00:21.00 top-right safe corner
            if 11.0 <= t <= 21.0:
                a_in = ease_out(min(1.0, (t - 11.0) / 0.25))
                if t > 20.72:
                    pe = (t - 20.72) / 0.28
                    sc = lerp(1.0, 0.80, ease_in_out(pe))
                    a_out = 1.0 - ease_in_out(pe)
                else:
                    sc, a_out = 1.0, 1.0
                composite_bgra(frame, b_exec, OUT_W - 430, 88, scale=sc, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 03 | 00:22.00 – 00:36.00 | KANBAN OPERATIONS + 1-CLICK WHATSAPP
        # ===================================================================
        elif t < 36.0:
            if t < 29.0:
                # Shot 3A: Kanban -> Novo Pedido modal -> 500% speed ramp across phone typing -> 100% click 'Salvar Pedido'
                lt = t - 22.0
                if lt < 1.2:
                    # Establish Kanban board cleanly (y_max=426 removes recorder banner!)
                    src_t = 6.2 + lt * 1.4
                    blur_sp = 1.0
                elif lt < 2.2:
                    # Modal opens with Cadeira Ergonômica Presidente Mesh NR-17
                    src_t = 11.2 + (lt - 1.2) * 1.6
                    blur_sp = 1.5
                elif lt < 5.6:
                    # 500% Bezier speed ramp across customer phone typing (source 12.8 -> 29.1 = 16.3s in 3.4s!)
                    p = ease_in_out((lt - 2.2) / 3.4)
                    src_t = lerp(12.8, 29.1, p)
                    blur_sp = 4.8
                else:
                    # Decelerate sharply back to 100% real-time on exact click of 'Salvar Pedido' (source 29.1 -> 30.5)
                    src_t = 29.1 + (lt - 5.6) * 1.0
                    blur_sp = 1.0
                src_f = reader.sample(src_t, speed_blur=blur_sp)
                z = 1.12 if lt < 5.4 else lerp(1.12, 1.24, ease_out(min(1.0, (lt - 5.4) / 0.6)))
                fy = 235.0 if lt < 5.4 else lerp(235.0, 290.0, ease_out(min(1.0, (lt - 5.4) / 0.6)))
                frame, vp = crop_and_scale_viewport(src_f, zoom=z, focus_x=430.0, focus_y=fy, y_min=48, y_max=426)
                # Animated circular light pulse beneath cursor on 'Salvar Pedido' click (~28.0s)
                if 27.9 <= t <= 28.55:
                    pt = map_src_rect_to_1080((612, 417, 612, 417), vp)[:2]
                    draw_click_pulse(frame, pt, (t - 27.9) / 0.65, color_bgr=(255, 195, 70))
                # Directional left-wipe entrance over previous frame (22.00 - 22.35)
                if t < 22.35 and prev_frame_for_trans is not None:
                    wp = ease_out((t - 22.0) / 0.35)
                    split_x = int(round((1.0 - wp) * OUT_W))
                    if split_x > 0:
                        frame[:, :split_x] = prev_frame_for_trans[:, :split_x]
                        cv2.line(frame, (split_x, 0), (split_x, OUT_H), (245, 195, 90), 5)
            elif t < 32.0:
                # Shot 3B: Hard cut directly to #PED-001 card -> rapid punch-in 100% -> 155% on green WhatsApp button!
                lt = t - 29.0
                p = ease_out(min(1.0, lt / 1.4))
                src_f = reader.sample(46.2 + lt * 0.72)
                frame, vp = crop_and_scale_viewport(
                    src_f,
                    zoom=lerp(1.00, 1.55, p),
                    focus_x=lerp(427.0, 302.0, p),
                    focus_y=lerp(251.0, 276.0, p),
                    y_min=48, y_max=454,
                )
                if lt > 1.2:
                    wr = map_src_rect_to_1080((212, 240, 356, 296), vp)
                    draw_glow_rect(frame, wr, color_bgr=(100, 235, 90), pulse_phase=lt * 12.0, thickness=4, alpha=min(1.0, (lt - 1.2) * 2.5))
            else:
                # Shot 3C (32.00 - 36.00): COMPLETELY EXCISE white loading screen (00:49-00:50)!
                # Direct cut to loaded WhatsApp page zoomed 140% centered on pre-filled message!
                lt = (t - 32.0) / 4.0
                src_f = reader.sample(51.3 + lt * 2.0)
                frame, vp = crop_and_scale_viewport(
                    src_f,
                    zoom=lerp(1.36, 1.44, ease_in_out(lt)),
                    focus_x=427.0, focus_y=215.0,
                    y_min=48, y_max=454,
                )
                mr = map_src_rect_to_1080((282, 185, 572, 232), vp)
                draw_glow_rect(frame, mr, color_bgr=(90, 225, 110), pulse_phase=lt * 10.0, thickness=4, alpha=0.85)

            # Floating Badge: 00:24.00 - 00:35.00 top-left safe margin
            if 24.0 <= t <= 35.0:
                a_in = ease_out(min(1.0, (t - 24.0) / 0.25))
                if t > 34.70:
                    pe = (t - 34.70) / 0.30
                    dx = -160.0 * ease_in_out(pe)
                    a_out = 1.0 - ease_in_out(pe)
                else:
                    dx = -(1.0 - a_in) * 60.0
                    a_out = 1.0
                composite_bgra(frame, b_kanban, 415 + dx, 88, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 04 | 00:36.00 – 00:48.00 | AUTOMATED STOCK & FINANCIAL SETTLEMENT
        # ===================================================================
        elif t < 48.0:
            if t < 39.0:
                # Shot 4A: Fluid cursor-tracking pan following drag-and-drop #PED-001 -> EM PREPARAÇÃO + click Encerrar Pedido
                lt = t - 36.0
                p = ease_in_out(lt / 3.0)
                src_f = reader.sample(54.8 + lt * 1.15)
                fx = lerp(310.0, 495.0, p)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.32, focus_x=fx, focus_y=265.0, y_min=48, y_max=454)
                if lt >= 2.0:
                    ep_pt = map_src_rect_to_1080((508, 288, 508, 288), vp)[:2]
                    draw_click_pulse(frame, ep_pt, (lt - 2.0) / 0.85, color_bgr=(110, 245, 120))
            elif t < 43.0:
                # Shot 4B: Central modal 'Encerrar Pedido #PED-001?' zoom 100% -> 148% + subtle background Gaussian blur
                lt = (t - 39.0) / 4.0
                p = ease_in_out(lt)
                src_f = reader.sample(59.0 + lt * 1.1)
                frame, vp = crop_and_scale_viewport(src_f, zoom=lerp(1.00, 1.48, p), focus_x=427.0, focus_y=252.0, y_min=48, y_max=454)
                mod_rect = map_src_rect_to_1080((294, 182, 560, 322), vp)
                frame = apply_focus_vignette(frame, mod_rect, darken=0.18, blur_outside=8)
            else:
                # Shot 4C (43.00 - 48.00): 450% speed ramp across processing (01:00.5 -> 01:07.4) -> 100% snap on green toast (01:07.5 -> 01:10.0)!
                lt = t - 43.0
                if lt < 1.6:
                    p = ease_in_out(lt / 1.6)
                    src_t = lerp(60.4, 67.4, p)
                    blur_sp = 4.5
                    z, fx, fy = lerp(1.30, 1.15, p), lerp(427.0, 520.0, p), lerp(252.0, 210.0, p)
                else:
                    src_t = 67.5 + (lt - 1.6) * 0.72  # Holds cleanly on green toast (67.5..69.9)!
                    blur_sp = 1.0
                    p_toast = ease_out(min(1.0, (lt - 1.6) / 0.8))
                    z, fx, fy = lerp(1.15, 1.28, p_toast), lerp(520.0, 580.0, p_toast), lerp(210.0, 175.0, p_toast)
                src_f = reader.sample(src_t, speed_blur=blur_sp)
                frame, vp = crop_and_scale_viewport(src_f, zoom=z, focus_x=fx, focus_y=fy, y_min=48, y_max=454)
                if lt >= 1.6:
                    tr = map_src_rect_to_1080((582, 56, 842, 108), vp)
                    draw_glow_rect(frame, tr, color_bgr=(110, 250, 120), pulse_phase=(lt - 1.6) * 10.0, thickness=4, alpha=min(1.0, (lt - 1.6) * 3.0))

            # Title: 00:40.00 - 00:47.00 safe lower third
            if 40.0 <= t <= 47.0:
                a_in = ease_out(min(1.0, (t - 40.0) / 0.25))
                a_out = 1.0 - ease_in_out(max(0.0, (t - 46.70) / 0.30))
                composite_bgra(frame, b_baixa, OUT_W / 2.0, 966, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 05 | 00:48.00 – 01:01.00 | DARK/LIGHT TOGGLE & 360° MODULE TOUR
        # ===================================================================
        elif t < 61.0:
            if t < 50.5:
                # Shot 5A: Tight cut on top-right sun icon flipping Dark -> Light Mode in real time!
                lt = t - 48.0
                src_f = reader.sample(99.3 + lt * 0.85)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.42, focus_x=640.0, focus_y=155.0, y_min=48, y_max=454)
                if 48.55 <= t <= 49.35:
                    sp = map_src_rect_to_1080((706, 71, 706, 71), vp)[:2]
                    draw_click_pulse(frame, sp, (t - 48.55) / 0.80, color_bgr=(90, 220, 255))
            elif t < 53.25:
                # Shot 5B: Light Mode 'Entradas e Saídas' at 135% zoom + glowing highlight around Row 1 (R$ 1.290,00)
                lt = t - 50.5
                src_f = reader.sample(102.0 + lt * 0.18)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.35, focus_x=565.0, focus_y=232.0, y_min=48, y_max=454)
                r1 = map_src_rect_to_1080((338, 210, 842, 248), vp)
                draw_glow_rect(frame, r1, color_bgr=(240, 150, 50), pulse_phase=lt * 10.0, thickness=4)
            elif t < 56.0:
                # Shot 5C: 'Estoque & Produtos' brisk downward pan showing 14 products, R$ 95.533, balance 7 & status pills
                lt = (t - 53.25) / 2.75
                src_f = reader.sample(105.6 + lt * 2.2)
                fy = lerp(175.0, 295.0, ease_in_out(lt))
                frame, _ = crop_and_scale_viewport(src_f, zoom=1.24, focus_x=485.0, focus_y=fy, y_min=48, y_max=454)
            else:
                # Shot 5D (56.00 - 61.00): 'Controle Financeiro' Receitas/Despesas/Saldo KPIs + table '+ R$ 1.290,00 Pago'
                lt = (t - 56.0) / 5.0
                src_f = reader.sample(114.6 + lt * 1.4)  # Shows BOTH top KPI cards AND '+ R$ 1.290,00 Pago'!
                fy = lerp(195.0, 275.0, ease_in_out(lt))
                frame, vp = crop_and_scale_viewport(src_f, zoom=lerp(1.14, 1.26, ease_in_out(lt)), focus_x=485.0, focus_y=fy, y_min=48, y_max=454)
                if lt > 0.35:
                    pr = map_src_rect_to_1080((142, 268, 840, 304), vp)
                    draw_glow_rect(frame, pr, color_bgr=(95, 220, 95), pulse_phase=lt * 12.0, thickness=3, alpha=min(1.0, (lt - 0.35) * 3.0))

            # Title: 00:49.00 - 01:00.00 top-center safe zone
            if 49.0 <= t <= 60.0:
                a_in = ease_out(min(1.0, (t - 49.0) / 0.28))
                a_out = 1.0 - ease_in_out(max(0.0, (t - 59.65) / 0.35))
                composite_bgra(frame, b_360, OUT_W / 2.0, 84, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 06 | 01:01.00 – 01:14.00 | WHITE-LABEL BRANDING & AUDIT LOG
        # ===================================================================
        elif t < 74.0:
            if t < 63.5:
                # Shot 6A: Lateral slide into 'Configurações & White-Label' typing 'SUA EMPRESA' at 450% speed ramp
                lt = t - 61.0
                p = ease_in_out(lt / 2.5)
                src_t = lerp(127.5, 139.0, p)
                src_f = reader.sample(src_t, speed_blur=4.5)
                frame, _ = crop_and_scale_viewport(src_f, zoom=1.35, focus_x=322.0, focus_y=235.0, y_min=48, y_max=454)
                if lt < 0.32 and prev_frame_for_trans is not None:
                    sp = ease_out(lt / 0.32)
                    ox = int(round((1.0 - sp) * OUT_W))
                    if ox > 0:
                        comp = prev_frame_for_trans.copy()
                        comp[:, ox:] = frame[:, : OUT_W - ox]
                        frame = comp
            elif t < 65.0:
                # Shot 6B: Selecting 'Prestação de Serviços' segment (source 02:20.6 - 02:22.2)
                lt = t - 63.5
                src_f = reader.sample(140.6 + lt * 1.0)
                frame, _ = crop_and_scale_viewport(src_f, zoom=1.32, focus_x=365.0, focus_y=250.0, y_min=48, y_max=454)
            elif t < 68.0:
                # Shot 6C: Authority cut to 'Log de Auditoria (Últimas Operações)' at 145% zoom + discreet badge
                lt = (t - 65.0) / 3.0
                src_f = reader.sample(147.6 + lt * 1.6)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.45, focus_x=485.0, focus_y=lerp(245.0, 295.0, ease_in_out(lt)), y_min=48, y_max=454)
                ar = map_src_rect_to_1080((142, 132, 838, 178), vp)
                draw_glow_rect(frame, ar, color_bgr=(80, 210, 255), pulse_phase=lt * 10.0, thickness=3, alpha=0.8)
                a_b = ease_out(min(1.0, (t - 65.0) / 0.25)) * (1.0 - ease_in_out(max(0.0, (t - 67.7) / 0.3)))
                composite_bgra(frame, b_audit, OUT_W - 355, 92, alpha=a_b)
            elif t < 71.0:
                # Shot 6D: Click 'Salvar Personalização' -> green confirmation toast + sidebar 'SUA EMPRESA'
                lt = t - 68.0
                src_f = reader.sample(152.9 + lt * 0.75)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.08, focus_x=427.0, focus_y=235.0, y_min=48, y_max=454)
                if lt > 0.3:
                    tr = map_src_rect_to_1080((574, 54, 842, 102), vp)
                    sr = map_src_rect_to_1080((8, 56, 128, 96), vp)
                    draw_glow_rect(frame, tr, color_bgr=(100, 245, 110), pulse_phase=lt * 10.0, thickness=4)
                    draw_glow_rect(frame, sr, color_bgr=(255, 195, 70), pulse_phase=lt * 10.0, thickness=4)
            else:
                # Shot 6E (71.00 - 74.00, exact 3.0s kinetic montage): Orange -> Red -> Green -> Blue on 0.75s beats!
                lt = t - 71.0
                if lt < 0.75:
                    src_f = reader.sample(158.6 + lt * 0.5)   # Orange
                elif lt < 1.50:
                    src_f = reader.sample(160.4 + (lt - 0.75) * 0.4)  # Red
                elif lt < 2.25:
                    src_f = reader.sample(161.6 + (lt - 1.50) * 0.4)  # Green
                else:
                    src_f = reader.sample(163.0 + (lt - 2.25) * 0.5)  # Blue
                frame, _ = crop_and_scale_viewport(src_f, zoom=1.14, focus_x=427.0, focus_y=251.0, y_min=48, y_max=454)

            # High-impact headline: 01:08.00 - 01:14.00
            if 68.0 <= t <= 74.0:
                a_in = ease_out(min(1.0, (t - 68.0) / 0.25))
                a_out = 1.0 - ease_in_out(max(0.0, (t - 73.70) / 0.30))
                composite_bgra(frame, b_whitelabel, OUT_W / 2.0, 966, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 07 | 01:14.00 – 01:28.00 | TECHNICAL CLIMAX: GOOGLE SHEETS DB
        # (INTENTIONAL BROWSER REVEAL: y_min=0 exposes Google URL + Tab! y_max=454 masks taskbar!)
        # ===================================================================
        elif t < 88.0:
            if t < 77.5:
                # Shot 7A: Pedidos tab (#PED-001) -> Config_Empresa tab (SUA EMPRESA)
                lt = t - 74.0
                if lt < 1.75:
                    src_f = reader.sample(173.3 + lt * 0.9)  # Pedidos tab
                else:
                    src_f = reader.sample(176.0 + (lt - 1.75) * 0.9)  # Config_Empresa tab
                frame, _ = crop_and_scale_viewport(src_f, zoom=1.02, focus_x=427.0, focus_y=227.0, y_min=0, y_max=454)
            elif t < 82.0:
                # Shot 7B: Clientes & Fornecedores '+ Novo Cliente' -> EXCISE autofill (03:17)! -> 500% ramp typing 'João das Dores' -> 100% 'Salvar Cadastro'
                lt = t - 77.5
                if lt < 1.0:
                    src_t = 192.0 + lt * 1.3   # Clicking + Novo Cliente (03:12.0..03:13.3)
                    blur_sp = 1.0
                elif lt < 3.4:
                    # 500% speed ramp cleanly AFTER autofill popup is gone (source 200.5 -> 212.5)!
                    p = ease_in_out((lt - 1.0) / 2.4)
                    src_t = lerp(200.5, 212.5, p)
                    blur_sp = 5.0
                else:
                    # 100% real-time click on 'Salvar Cadastro' (source 212.8 -> 213.9)
                    src_t = 212.8 + (lt - 3.4) * 1.0
                    blur_sp = 1.0
                src_f = reader.sample(src_t, speed_blur=blur_sp)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.04, focus_x=427.0, focus_y=227.0, y_min=0, y_max=454)
                if 81.1 <= t <= 81.75:
                    sc_pt = map_src_rect_to_1080((495, 368, 495, 368), vp)[:2]
                    draw_click_pulse(frame, sc_pt, (t - 81.1) / 0.65, color_bgr=(255, 195, 70))
            elif t < 84.0:
                # Shot 7C: Green toast 'Cliente cadastrado!' + counter 'Clientes (11)'
                lt = t - 82.0
                src_f = reader.sample(218.5 + lt * 0.75)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.04, focus_x=427.0, focus_y=227.0, y_min=0, y_max=454)
                tr = map_src_rect_to_1080((584, 58, 760, 86), vp)
                draw_glow_rect(frame, tr, color_bgr=(100, 245, 110), pulse_phase=lt * 10.0, thickness=4)
            else:
                # Shot 7D (84.00 - 88.00 — ZERO HIDDEN CUTS!): Continuous click on 'Saas Controle Interno' tab (220.2 -> 224.2)
                # + rapid punch-in 100% -> 155% onto Row 12 ('João das Dores') + glowing emerald rectangle!
                lt = t - 84.0
                src_f = reader.sample(220.2 + lt * 1.0)  # 100% continuous unedited 1x playback!
                if lt < 0.9:
                    z, fx, fy = 1.00, 427.0, 227.0
                else:
                    p = ease_out(min(1.0, (lt - 0.9) / 1.15))
                    z = lerp(1.00, 1.55, p)
                    fx = lerp(427.0, 290.0, p)
                    fy = lerp(227.0, 310.0, p)
                frame, vp = crop_and_scale_viewport(src_f, zoom=z, focus_x=fx, focus_y=fy, y_min=0, y_max=454)
                if lt >= 0.85:
                    r12 = map_src_rect_to_1080((6, 350, 846, 367), vp)
                    draw_glow_rect(frame, r12, color_bgr=(95, 255, 85), pulse_phase=(lt - 0.85) * 14.0, thickness=5, alpha=min(1.0, (lt - 0.85) * 2.5))

            # Lower sleek translucent bar typography (Scenes 7)
            if 75.0 <= t <= 81.0:
                a = ease_out(min(1.0, (t - 75.0) / 0.25)) * (1.0 - ease_in_out(max(0.0, (t - 80.7) / 0.3)))
                composite_bgra(frame, b_db_sheets, OUT_W / 2.0, 985, alpha=a)
            elif 82.0 <= t <= 88.0:
                a = ease_out(min(1.0, (t - 82.0) / 0.25)) * (1.0 - ease_in_out(max(0.0, (t - 87.7) / 0.3)))
                composite_bgra(frame, b_sync_rt, OUT_W / 2.0, 985, alpha=a)

        # ===================================================================
        # SCENE 08 | 01:28.00 – 01:37.00 | GOOGLE CLOUD SECURITY & ZERO INFRA
        # (INTENTIONAL BROWSER REVEAL: y_min=0, y_max=454)
        # ===================================================================
        elif t < 97.0:
            lt = t - 88.0
            if lt < 5.0:
                # Smooth unhurried horizontal pan across bottom structured sheet-tab bar (Pedidos..Movimentações)
                p = ease_in_out(lt / 5.0)
                src_f = reader.sample(228.0 + p * 2.0)
                fx = lerp(240.0, 625.0, p)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.42, focus_x=fx, focus_y=360.0, y_min=0, y_max=454)
                tab_r = map_src_rect_to_1080((75, 424, 770, 452), vp)
                draw_glow_rect(frame, tab_r, color_bgr=(90, 235, 160), pulse_phase=lt * 6.0, thickness=3, alpha=0.75)
            else:
                # Sharp detail shot of top browser secure Google URL address bar + 'Saas Controle Interno' tab
                p = ease_in_out((lt - 5.0) / 4.0)
                src_f = reader.sample(171.2 + p * 1.2)
                fx = lerp(280.0, 420.0, p)
                frame, vp = crop_and_scale_viewport(src_f, zoom=1.48, focus_x=fx, focus_y=110.0, y_min=0, y_max=454)
                url_r = map_src_rect_to_1080((4, 2, 620, 47), vp)
                draw_glow_rect(frame, url_r, color_bgr=(255, 195, 65), pulse_phase=lt * 8.0, thickness=4, alpha=0.85)

            # Badges in lower-center zone
            if 89.0 <= t <= 93.0:
                a = ease_out(min(1.0, (t - 89.0) / 0.25)) * (1.0 - ease_in_out(max(0.0, (t - 92.7) / 0.3)))
                # Padlock animates smoothly shut over 0.45s starting at 89.25s!
                lock_p = ease_out(clamp01((t - 89.25) / 0.45))
                composite_bgra(frame, get_padlock_badge(lock_p), OUT_W / 2.0, 885, alpha=a)
            elif 93.0 <= t <= 97.0:
                a = ease_out(min(1.0, (t - 93.0) / 0.22)) * (1.0 - ease_in_out(max(0.0, (t - 96.7) / 0.3)))
                composite_bgra(frame, b_no_domain, OUT_W / 2.0, 885, alpha=a)
                # Restrained light-flash reveal at 93.00 - 93.22
                if t < 93.22:
                    fl = (1.0 - (t - 93.0) / 0.22) * 0.28
                    frame = np.clip(frame.astype(np.float32) + 255.0 * fl, 0, 255).astype(np.uint8)

        # ===================================================================
        # SCENE 09 | 01:37.00 – 01:45.00 | VALUE STACK & CTA END-CARD
        # ===================================================================
        else:
            frame = backdrop_navy.copy()
            lt = t - 97.0

            if lt < 5.0:
                # Shot 9A (97.00 - 102.00): Morph into Blue Dashboard scaling 100% -> 72% shifted right-of-center (zero badge overlap!)
                p = ease_out(min(1.0, lt / 1.35))
                cx_card = lerp(OUT_W * 0.50, OUT_W * 0.695, p)
                cy_card = OUT_H * 0.51 + math.sin(lt * 1.6) * 6.0
                sc_card = lerp(1.36, 0.88, p)
                composite_bgra(frame, blue_card_72, cx_card, cy_card, scale=sc_card, alpha=1.0)
                # Smooth blur-dissolve morph from Scene 08 during first 0.40s
                if lt < 0.40 and prev_frame_for_trans is not None:
                    mp = ease_in_out(lt / 0.40)
                    bk = max(3, int(round(mp * 14)) * 2 + 1)
                    prev_b = cv2.GaussianBlur(prev_frame_for_trans, (bk, bk), 0)
                    frame = cv2.addWeighted(prev_b, 1.0 - mp, frame, mp, 0)

                # Cascading left-side value badges locked to 01:38, 01:39, 01:40
                for b_spr, b_t, b_y in [(b_v1, 98.0, 390), (b_v2, 99.0, 520), (b_v3, 100.0, 650)]:
                    if t >= b_t:
                        bp = ease_out(min(1.0, (t - b_t) / 0.30))
                        bx = lerp(-240.0, 330.0, bp)
                        composite_bgra(frame, b_spr, bx, b_y, alpha=bp)
            else:
                # Shot 9B (102.00 - 105.00): Dashboard glides off-screen left -> High-contrast centered CTA End-Card!
                et = lt - 5.0  # 0.0 -> 3.0s
                if et < 0.55:
                    gp = ease_in_out(et / 0.55)
                    composite_bgra(frame, blue_card_72, lerp(OUT_W * 0.695, -OUT_W * 0.50, gp), OUT_H * 0.51, scale=0.88, alpha=1.0 - gp)
                    for b_spr, b_y in [(b_v1, 390), (b_v2, 520), (b_v3, 650)]:
                        composite_bgra(frame, b_spr, lerp(330.0, -320.0, gp), b_y, alpha=1.0 - gp)

                # Centered End-Card Headline + Elevated Sheen-Pulsing CTA Button
                hp = ease_out(min(1.0, max(0.0, (et - 0.15) / 0.38)))
                cp = ease_out(min(1.0, max(0.0, (et - 0.38) / 0.38)))
                composite_bgra(frame, b_end_head, OUT_W / 2.0, 445 + (1.0 - hp) * 26.0, alpha=hp)
                sheen_p = ((et - 0.5) * 0.85) % 1.35
                cta_spr = make_cta_button("SOLICITE SUA DEMONSTRAÇÃO AGORA", sheen_p)
                pulse_sc = 1.0 + 0.018 * math.sin(et * 6.0)
                composite_bgra(frame, cta_spr, OUT_W / 2.0, 625 + (1.0 - cp) * 24.0, scale=pulse_sc, alpha=cp)

                # Smooth fade-out to pure black (#000000) reaching exact black at 01:45.00!
                if t >= 104.15:
                    fade_blk = clamp01((105.0 - t) / 0.85)
                    frame = np.clip(frame.astype(np.float32) * fade_blk, 0, 255).astype(np.uint8)
                if f_idx == TOTAL_FRAMES - 1:
                    frame[:] = 0  # Guaranteed exact #000000 on final frame at 01:45.00!

        # Cache last frame before transition boundaries (22.0s, 61.0s, 97.0s)
        if f_idx in (int(22.0 * OUT_FPS) - 1, int(61.0 * OUT_FPS) - 1, int(97.0 * OUT_FPS) - 1):
            prev_frame_for_trans = frame.copy()

        proc.stdin.write(frame.tobytes())
        if f_idx in qa_frame_map:
            qa_captures[qa_frame_map[f_idx]] = frame.copy()

        if (f_idx + 1) % 450 == 0 or f_idx == TOTAL_FRAMES - 1:
            print(f"Rendered {f_idx+1}/{TOTAL_FRAMES} frames ({t:06.2f}s) in {time.time()-t_run:.1f}s", flush=True)

    reader.close()
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg video render failed:\n{err}")

    # Save 15-frame visual QA contact sheets (Sheet A: first 8 QA points, Sheet B: last 7 QA points)
    def save_qa_sheet(times_sub: list[float], path: Path) -> None:
        tiles = []
        for sec in times_sub:
            im = cv2.resize(qa_captures[sec], (640, 360), interpolation=cv2.INTER_AREA)
            mm, ss = int(sec // 60), sec % 60
            cv2.rectangle(im, (6, 6), (170, 42), (0, 0, 0), -1)
            cv2.putText(im, f"{mm:02d}:{ss:04.1f}", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 160), 2, cv2.LINE_AA)
            tiles.append(im)
        while len(tiles) < 8:
            tiles.append(np.zeros((360, 640, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[r*2:(r+1)*2]) for r in range(4)])
        cv2.imwrite(str(path), grid)

    save_qa_sheet(qa_times[:8], WORK_DIR / "qa_master_part1.png")
    save_qa_sheet(qa_times[8:], WORK_DIR / "qa_master_part2.png")
    print("Saved QA sheets: work/qa_master_part1.png & work/qa_master_part2.png", flush=True)

    # -----------------------------------------------------------------------
    # Audio Assembly: 9-Scene VO Stem + Corporate-Tech Music + Frame-Accurate SFX
    # -----------------------------------------------------------------------
    vo_manifest = json.loads(vo_manifest_path.read_text(encoding="utf-8"))
    vo_full = np.zeros((int(round(TOTAL_DUR * SR)), 2), dtype=np.float64)
    for item in vo_manifest:
        sr_w, data_w = wavfile.read(item["wav"])
        if data_w.ndim == 1:
            data_w = np.stack([data_w, data_w], axis=1)
        arr = data_w.astype(np.float64) / 32768.0
        s0 = int(round(float(item["place_s"]) * SR))
        s1 = min(len(vo_full), s0 + len(arr))
        if s1 > s0:
            vo_full[s0:s1] += arr[: s1 - s0]

    vo_raw_wav = WORK_DIR / "vo_full_raw.wav"
    wavfile.write(str(vo_raw_wav), SR, np.clip(vo_full * 32767.0, -32767, 32767).astype(np.int16))

    # Broadcast VO processing (80Hz HPF, gentle de-ess, 3:1 compression, -14 LUFS)
    vo_proc_wav = WORK_DIR / "vo_full_broadcast.wav"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(vo_raw_wav),
        "-af", (
            "highpass=f=80,equalizer=f=6800:t=q:w=2.0:g=-2.2,equalizer=f=3200:t=q:w=1.4:g=1.4,"
            "acompressor=threshold=-20dB:ratio=3:attack=10:release=110:makeup=2,"
            "loudnorm=I=-14.0:TP=-1.2:LRA=11.0,aresample=48000"
        ),
        "-c:a", "pcm_s16le", str(vo_proc_wav),
    ], check=True)

    music_wav = generate_corporate_tech_music(WORK_DIR / "music_corporate_tech.wav", TOTAL_DUR)
    sfx_events = [
        (0.02, "bass_impact"),
        (1.02, "whoosh"),
        (1.34, "click"),
        (1.67, "click"),
        (2.00, "click"),
        (2.92, "whoosh"),
        (13.85, "click"),          # J-cut pre-click before Tudo filter
        (21.95, "metallic_whoosh"),
        (27.95, "click"),          # Salvar Pedido click
        (31.95, "whatsapp_chime"), # Loaded WhatsApp page
        (38.10, "click"),          # Encerrar Pedido click
        (44.65, "confirm_bell"),   # Top-right green toast
        (48.60, "airy_flip"),      # Sun icon Dark->Light flip
        (60.95, "whoosh"),         # Slide into White-Label
        (68.25, "confirm_bell"),   # Salvar Personalização toast
        (71.00, "musical_click"),  # Orange
        (71.75, "musical_click"),  # Red
        (72.50, "musical_click"),  # Green
        (73.25, "musical_click"),  # Blue
        (81.15, "click"),          # Salvar Cadastro
        (82.05, "confirm_bell"),   # Cliente cadastrado toast
        (84.90, "harmonic_chord"), # Row 12 João das Dores real-time sync climax!
        (89.60, "padlock_snap"),   # Padlock animation snaps shut
        (93.00, "airy_flip"),      # Light-flash reveal
        (98.00, "badge_pop"),      # ZERO MENSALIDADE
        (99.00, "badge_pop"),      # SEM DOMÍNIO OU HOSPEDAGEM
        (100.00, "badge_pop"),     # 100% SEU NO GOOGLE
        (102.05, "harmonic_chord"),# Final CTA End-Card resolve!
    ]
    sfx_wav = generate_sfx_stem(WORK_DIR / "sfx_master.wav", TOTAL_DUR, sfx_events)

    # Final Broadcast Audio Mix + Mux into output/commercial_master_1080p.mp4
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_mp4 = OUTPUT_DIR / "commercial_master_1080p.mp4"
    filter_complex = (
        f"[1:a]asplit=2[vo_mix][vo_sc];"
        f"[2:a]atrim=0:{TOTAL_DUR:.3f},asetpts=PTS-STARTPTS,volume=-16.5dB[mus_base];"
        f"[mus_base][vo_sc]sidechaincompress=threshold=0.025:ratio=4.5:attack=25:release=320[mus_duck];"
        f"[3:a]atrim=0:{TOTAL_DUR:.3f},asetpts=PTS-STARTPTS,volume=-13.0dB[sfx_lvl];"
        f"[vo_mix][mus_duck][sfx_lvl]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,"
        f"afade=t=out:st=104.2:d=0.80,"
        f"loudnorm=I=-14.0:TP=-1.2:LRA=11.0,alimiter=limit=0.88[aout]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(video_only),
        "-i", str(vo_proc_wav),
        "-i", str(music_wav),
        "-i", str(sfx_wav),
        "-filter_complex", filter_complex,
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "320k", "-ar", str(SR), "-ac", "2",
        "-movflags", "+faststart",
        str(final_mp4),
    ], check=True)
    print(f"MASTER COMPLETE: {final_mp4} (total elapsed {time.time()-t_run:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
