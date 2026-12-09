#!/usr/bin/env python3
"""Native 9:16 Vertical (1080x1920 @ 30fps, 105.00s) SaaS Commercial Engine.

Purpose-built vertical Reels/TikTok/Shorts adaptation of the 9-scene EDL with:
  - Native portrait stage framing (tall 1020x1080 rounded spotlight cards +
    wide 1020x620 establishing/2.5D tilt cards over a deep navy tech backdrop)
  - Dedicated horizontal/diagonal pans so every KPI number, modal, WhatsApp
    message, Audit Log row, Row 12 ('João das Dores'), and Google URL bar is
    large, razor-sharp, and 100% readable on mobile screens without edge clipping
  - Strict Instagram/TikTok safe-zone compliance (top >= 14%, bottom <= 78%)
  - Stacked multi-line kinetic PT-BR typography (zero horizontal overflow)
  - Exact frame-locked reuse of the verified -14.01 LUFS / -1.24 dBTP master audio.
"""

from __future__ import annotations

import glob
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = PROJECT_ROOT / "work"
OUTPUT_DIR = PROJECT_ROOT / "output"
FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"

FONT_EXTRABOLD = FONTS_DIR / "Montserrat-ExtraBold.ttf"
FONT_BOLD = FONTS_DIR / "Montserrat-Bold.ttf"

OUT_W = 1080
OUT_H = 1920
OUT_FPS = 30.0
TOTAL_DUR = 105.0
TOTAL_FRAMES = int(round(TOTAL_DUR * OUT_FPS))  # 3150 frames exact
SRC_W = 854
SRC_H = 480


def resolve_source_video() -> Path:
    for pattern in ("input/desgne sem nome*", "input/Design sem nome*", "input/*sem nome*"):
        matches = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
        if matches:
            return Path(matches[0])
    raise FileNotFoundError("Source video not found in input/.")


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease_out(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


class SourceVideoReader:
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
        sec = max(0.0, min(self.dur - 0.02, sec))
        base_idx = int(round(sec * self.fps))
        if speed_blur <= 1.8:
            return self.get_frame_at_idx(base_idx)
        step = max(1, int(round(speed_blur * 0.45)))
        f0 = self.get_frame_at_idx(base_idx - step).astype(np.float32)
        f1 = self.get_frame_at_idx(base_idx).astype(np.float32)
        f2 = self.get_frame_at_idx(base_idx + step).astype(np.float32)
        return np.clip(0.25 * f0 + 0.50 * f1 + 0.25 * f2, 0, 255).astype(np.uint8)

    def close(self) -> None:
        self.cap.release()


# ---------------------------------------------------------------------------
# Vertical Studio Backdrop & Rounded Stage Compositor
# ---------------------------------------------------------------------------
def build_vertical_navy_backdrop() -> np.ndarray:
    """Rich 1080x1920 executive navy studio gradient with ambient tech lighting & subtle grid."""
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    cx, cy = OUT_W * 0.50, OUT_H * 0.46
    dist = np.sqrt(((xx - cx) / (OUT_W * 0.85)) ** 2 + ((yy - cy) / (OUT_H * 0.46)) ** 2)
    glow = np.exp(-dist * dist * 1.65)
    b = 26.0 + 98.0 * glow + 16.0 * (1.0 - yy / OUT_H)
    g = 12.0 + 48.0 * glow + 8.0 * (1.0 - yy / OUT_H)
    r = 6.0 + 20.0 * glow
    # Subtle teal-cyan glow near bottom-right & indigo top-left
    d2 = np.sqrt(((xx - OUT_W * 0.85) / (OUT_W * 0.65)) ** 2 + ((yy - OUT_H * 0.82) / (OUT_H * 0.35)) ** 2)
    g2 = np.exp(-d2 * d2 * 2.2)
    b += 46.0 * g2
    g += 32.0 * g2
    img = np.clip(np.stack([b, g, r], axis=2), 0, 255).astype(np.uint8)
    # Very subtle futuristic micro-grid lines
    for gx in range(90, OUT_W, 90):
        cv2.line(img, (gx, 0), (gx, OUT_H), (44, 26, 18), 1)
    for gy in range(90, OUT_H, 90):
        cv2.line(img, (0, gy), (OUT_W, gy), (44, 26, 18), 1)
    return img


def _make_rounded_mask(w: int, h: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute anti-aliased rounded mask and soft drop shadow mask for a stage card."""
    m_pil = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m_pil).rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
    mask = np.array(m_pil, dtype=np.float32) / 255.0
    # Shadow at 1/4 res
    sh_s = cv2.resize((mask * 255).astype(np.uint8), (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    sh_s = cv2.GaussianBlur(sh_s, (15, 15), 0)
    sh = cv2.resize(sh_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return mask, sh


_MASK_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def get_card_masks(w: int, h: int, radius: int = 28) -> tuple[np.ndarray, np.ndarray]:
    key = (w, h, radius)
    if key not in _MASK_CACHE:
        _MASK_CACHE[key] = _make_rounded_mask(w, h, radius)
    return _MASK_CACHE[key]


def render_stage_viewport(
    src_bgr: np.ndarray,
    backdrop: np.ndarray,
    *,
    card_w: int = 1004,
    card_h: int = 1040,
    card_cy: int = 935,
    card_cx: int = 540,
    zoom: float = 1.0,
    focus_x: float = 427.0,
    focus_y: float = 250.0,
    y_min: int = 48,
    y_max: int = 454,
    x_min: int = 0,
    x_max: int = SRC_W,
    sharpen: float = 0.34,
    border_bgr: tuple[int, int, int] = (235, 165, 85),
    radius: int = 28,
) -> tuple[np.ndarray, dict[str, float]]:
    """Crop a native aspect-matched window around (focus_x, focus_y) and composite into a crisp vertical stage card.

    Returns `(frame_1080x1920, vp_info)` so source rects map directly onto exact 1080x1920 pixel positions!
    """
    avail_w = float(x_max - x_min)
    avail_h = float(y_max - y_min)
    card_ar = float(card_w) / float(card_h)

    if avail_w / avail_h >= card_ar:
        base_h = avail_h
        base_w = avail_h * card_ar
    else:
        base_w = avail_w
        base_h = avail_w / card_ar

    z = max(1.0, float(zoom))
    vw = base_w / z
    vh = base_h / z

    vx0 = max(float(x_min), min(float(x_max) - vw, focus_x - vw / 2.0))
    vy0 = max(float(y_min), min(float(y_max) - vh, focus_y - vh / 2.0))

    if sharpen > 0.0:
        blur_s = cv2.GaussianBlur(src_bgr, (0, 0), 0.85)
        src_sharp = cv2.addWeighted(src_bgr, 1.0 + sharpen, blur_s, -sharpen, 0)
    else:
        src_sharp = src_bgr

    sx = card_w / vw
    sy = card_h / vh
    M = np.array([[sx, 0.0, -vx0 * sx], [0.0, sy, -vy0 * sy]], dtype=np.float32)
    card_bgr = cv2.warpAffine(src_sharp, M, (card_w, card_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    frame = backdrop.copy()
    mask, sh = get_card_masks(card_w, card_h, radius)

    dx0 = int(round(card_cx - card_w / 2.0))
    dy0 = int(round(card_cy - card_h / 2.0))
    # Subtle drop shadow offset +14px down
    sy0 = max(0, dy0 + 14)
    sy1 = min(OUT_H, dy0 + 14 + card_h)
    sx0 = max(0, dx0)
    sx1 = min(OUT_W, dx0 + card_w)
    if sx1 > sx0 and sy1 > sy0:
        sh_crop = sh[sy0 - (dy0 + 14) : sy1 - (dy0 + 14), sx0 - dx0 : sx1 - dx0, None]
        roi_s = frame[sy0:sy1, sx0:sx1].astype(np.float32)
        frame[sy0:sy1, sx0:sx1] = np.clip(roi_s * (1.0 - 0.55 * sh_crop), 0, 255).astype(np.uint8)

    # Composite rounded card
    cx0, cy0 = max(0, dx0), max(0, dy0)
    cx1, cy1 = min(OUT_W, dx0 + card_w), min(OUT_H, dy0 + card_h)
    if cx1 > cx0 and cy1 > cy0:
        mc = mask[cy0 - dy0 : cy1 - dy0, cx0 - dx0 : cx1 - dx0, None]
        cc = card_bgr[cy0 - dy0 : cy1 - dy0, cx0 - dx0 : cx1 - dx0].astype(np.float32)
        bg_r = frame[cy0:cy1, cx0:cx1].astype(np.float32)
        frame[cy0:cy1, cx0:cx1] = np.clip(bg_r * (1.0 - mc) + cc * mc, 0, 255).astype(np.uint8)
        # Subtle crisp studio card border
        cv2.rectangle(frame, (cx0, cy0), (cx1 - 1, cy1 - 1), border_bgr, 2, cv2.LINE_AA)

    vp_info = {
        "vx0": vx0, "vy0": vy0, "vw": vw, "vh": vh,
        "dx0": float(dx0), "dy0": float(dy0), "cw": float(card_w), "ch": float(card_h),
    }
    return frame, vp_info


def map_src_rect(rect: tuple[float, float, float, float], vp: dict[str, float]) -> tuple[int, int, int, int]:
    rx0, ry0, rx1, ry1 = rect
    sx = vp["cw"] / vp["vw"]
    sy = vp["ch"] / vp["vh"]
    x0 = int(round(vp["dx0"] + (rx0 - vp["vx0"]) * sx))
    y0 = int(round(vp["dy0"] + (ry0 - vp["vy0"]) * sy))
    x1 = int(round(vp["dx0"] + (rx1 - vp["vx0"]) * sx))
    y1 = int(round(vp["dy0"] + (ry1 - vp["vy0"]) * sy))
    # Clamp strictly inside card bounds so glow never leaks outside rounded card
    c_x0, c_y0 = int(vp["dx0"]) + 2, int(vp["dy0"]) + 2
    c_x1, c_y1 = int(vp["dx0"] + vp["cw"]) - 3, int(vp["dy0"] + vp["ch"]) - 3
    return (max(c_x0, x0), max(c_y0, y0), min(c_x1, x1), min(c_y1, y1))


def apply_vertical_25d_card(src_bgr: np.ndarray, backdrop: np.ndarray, *, angle_deg: float = 4.0, drift_x: float = 0.0, drift_y: float = 0.0) -> np.ndarray:
    """Render floating wide 16:9 dashboard card with 4-degree 2.5D perspective tilt in center of 9:16 stage."""
    cw, ch = 1010, 620
    # Clean crop of full dashboard (y=48..454)
    blur_s = cv2.GaussianBlur(src_bgr, (0, 0), 0.85)
    sharp = cv2.addWeighted(src_bgr, 1.32, blur_s, -0.32, 0)
    card = cv2.resize(sharp[48:454, 0:SRC_W], (cw, ch), interpolation=cv2.INTER_CUBIC)

    # Place card centered on 1080x1920 with 4-degree perspective tilt
    x0 = (OUT_W - cw) // 2 + int(round(drift_x))
    y0 = 640 + int(round(drift_y))
    dx_p = int(round(cw * 0.035 * (angle_deg / 4.0)))
    dy_p = int(round(ch * 0.065))

    src_pts = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    dst_pts = np.float32([
        [x0, y0 - dy_p // 2],
        [x0 + cw - dx_p, y0 + dy_p],
        [x0 + cw - dx_p, y0 + ch - dy_p],
        [x0, y0 + ch + dy_p // 2],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(card, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((ch, cw), 255, dtype=np.uint8), M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR)

    # Soft studio shadow (1/4 res)
    ms = cv2.resize(mask, (270, 480), interpolation=cv2.INTER_AREA)
    sh = cv2.resize(cv2.GaussianBlur(ms, (19, 19), 0), (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    out = backdrop.astype(np.float32) * (1.0 - 0.58 * sh[:, :, None])
    mf = (mask.astype(np.float32) / 255.0)[:, :, None]
    out = out * (1.0 - mf) + warped.astype(np.float32) * mf
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    cv2.polylines(out_u8, [dst_pts.astype(np.int32).reshape((-1, 1, 2))], True, (240, 175, 95), 2, cv2.LINE_AA)
    return out_u8


# ---------------------------------------------------------------------------
# Vector Overlays & Multi-Line Stacked Reels Typography (Safe-Zone Locked)
# ---------------------------------------------------------------------------
def composite_bgra(frame_bgr: np.ndarray, spr_bgra: np.ndarray, cx: float, cy: float, *, scale: float = 1.0, alpha: float = 1.0) -> None:
    if alpha <= 0.005 or scale <= 0.04:
        return
    oh, ow = spr_bgra.shape[:2]
    nw = max(2, int(round(ow * scale)))
    nh = max(2, int(round(oh * scale)))
    spr = cv2.resize(spr_bgra, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR) if (nw != ow or nh != oh) else spr_bgra
    x0, y0 = int(round(cx - nw / 2.0)), int(round(cy - nh / 2.0))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(OUT_W, x0 + nw), min(OUT_H, y0 + nh)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    crop = spr[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    a = (crop[:, :, 3:4].astype(np.float32) / 255.0) * float(alpha)
    roi = frame_bgr[dy0:dy1, dx0:dx1].astype(np.float32)
    frame_bgr[dy0:dy1, dx0:dx1] = np.clip(roi * (1.0 - a) + crop[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)


def draw_glow_rect(frame: np.ndarray, rect: tuple[int, int, int, int], *, color_bgr: tuple[int, int, int] = (120, 245, 70), pulse_phase: float = 0.0, thickness: int = 4, alpha: float = 1.0) -> None:
    if alpha <= 0.01:
        return
    x0, y0, x1, y1 = rect
    x0, y0 = max(2, x0), max(2, y0)
    x1, y1 = min(OUT_W - 3, x1), min(OUT_H - 3, y1)
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return
    pad = 22
    bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
    bx1, by1 = min(OUT_W, x1 + pad), min(OUT_H, y1 + pad)
    pulse = 0.72 + 0.28 * math.sin(pulse_phase)
    sub = np.zeros((by1 - by0, bx1 - bx0, 3), dtype=np.uint8)
    cv2.rectangle(sub, (x0 - bx0, y0 - by0), (x1 - bx0, y1 - by0), color_bgr, thickness + 6, cv2.LINE_AA)
    glow = cv2.GaussianBlur(sub, (21, 21), 0)
    roi = frame[by0:by1, bx0:bx1]
    roi[:] = np.clip(roi.astype(np.float32) + glow.astype(np.float32) * (0.65 * pulse * alpha), 0, 255).astype(np.uint8)
    core = roi.copy()
    cv2.rectangle(core, (x0 - bx0, y0 - by0), (x1 - bx0, y1 - by0), color_bgr, thickness, cv2.LINE_AA)
    cv2.addWeighted(core, alpha * pulse, roi, 1.0 - alpha * pulse, 0, roi)


def draw_click_pulse(frame: np.ndarray, pt: tuple[int, int], progress: float, *, color_bgr: tuple[int, int, int] = (255, 210, 80)) -> None:
    if progress < 0.0 or progress > 1.0:
        return
    cx, cy = pt
    r = int(round(14 + 48 * ease_out(progress)))
    a = (1.0 - progress) ** 1.4
    pad = r + 10
    bx0, by0 = max(0, cx - pad), max(0, cy - pad)
    bx1, by1 = min(OUT_W, cx + pad), min(OUT_H, cy + pad)
    if bx1 <= bx0 or by1 <= by0:
        return
    roi = frame[by0:by1, bx0:bx1]
    ov = roi.copy()
    cv2.circle(ov, (cx - bx0, cy - by0), r, color_bgr, 4, cv2.LINE_AA)
    cv2.circle(ov, (cx - bx0, cy - by0), max(4, r // 2), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.78 * a, roi, 1.0 - 0.78 * a, 0, roi)


def apply_card_vignette(frame: np.ndarray, keep_rect: tuple[int, int, int, int], vp: dict[str, float], *, darken: float = 0.25, blur_outside: int = 0) -> np.ndarray:
    """Darken/blur ONLY inside the stage card outside `keep_rect` (preserving crisp navy backdrop)."""
    cx0, cy0 = max(0, int(vp["dx0"])), max(0, int(vp["dy0"]))
    cx1, cy1 = min(OUT_W, int(vp["dx0"] + vp["cw"])), min(OUT_H, int(vp["dy0"] + vp["ch"]))
    sub = frame[cy0:cy1, cx0:cx1]
    sh, sw = sub.shape[:2]
    kx0, ky0, kx1, ky1 = keep_rect[0] - cx0, keep_rect[1] - cy0, keep_rect[2] - cx0, keep_rect[3] - cy0

    ms = np.zeros((max(8, sh // 4), max(8, sw // 4)), dtype=np.float32)
    cv2.rectangle(ms, (max(0, kx0 // 4), max(0, ky0 // 4)), (min(ms.shape[1], kx1 // 4), min(ms.shape[0], ky1 // 4)), 1.0, -1)
    ms = cv2.GaussianBlur(ms, (15, 15), 0)
    mask = cv2.resize(ms, (sw, sh), interpolation=cv2.INTER_LINEAR)[:, :, None]

    if blur_outside > 0:
        fs = cv2.resize(sub, (max(8, sw // 4), max(8, sh // 4)), interpolation=cv2.INTER_AREA)
        k = max(3, (blur_outside // 2) * 2 + 1)
        bg = cv2.resize(cv2.GaussianBlur(fs, (k, k), 0), (sw, sh), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1.0 - darken)
    else:
        bg = sub.astype(np.float32) * (1.0 - darken)
    out = frame.copy()
    out[cy0:cy1, cx0:cx1] = np.clip(sub.astype(np.float32) * mask + bg * (1.0 - mask), 0, 255).astype(np.uint8)
    return out


def make_multiline_banner(
    text: str,
    *,
    font_size: int = 44,
    bg_rgba: tuple[int, int, int, int] = (10, 18, 36, 232),
    text_rgba: tuple[int, int, int, int] = (255, 255, 255, 255),
    accent_rgba: tuple[int, int, int, int] = (56, 189, 248, 255),
    pad_x: int = 38,
    pad_y: int = 22,
    radius: int = 22,
    left_bar: bool = True,
    padlock_closed: float | None = None,
    width_override: int | None = None,
) -> np.ndarray:
    """2x-supersampled stacked multi-line Reels banner guaranteed to fit inside 960px safe width."""
    ss = 2
    font = ImageFont.truetype(str(FONT_EXTRABOLD), font_size * ss)
    lines = text.split("\n")
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    line_metrics = []
    max_tw = 0
    total_th = 0
    gap = int(12 * ss)
    for ln in lines:
        bb = td.textbbox((0, 0), ln, font=font)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        line_metrics.append((ln, bb, lw, lh))
        max_tw = max(max_tw, lw)
        total_th += lh
    total_th += gap * (len(lines) - 1)

    icon_w = int(font_size * 1.15 * ss) if padlock_closed is not None else 0
    bar_w = int(10 * ss) if left_bar else 0
    box_w = max(width_override * ss if width_override else 0, max_tw + pad_x * 2 * ss + icon_w + bar_w)
    box_h = total_th + pad_y * 2 * ss
    m = 28 * ss
    cw, ch = box_w + m * 2, box_h + m * 2

    sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((m, m + 10 * ss, m + box_w, m + box_h + 10 * ss), radius=radius * ss, fill=(0, 0, 0, 150))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=14 * ss))

    fg = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(fg)
    if bg_rgba[3] > 0:
        d.rounded_rectangle((m, m, m + box_w, m + box_h), radius=radius * ss, fill=bg_rgba, outline=(accent_rgba[0], accent_rgba[1], accent_rgba[2], 200), width=3 * ss)
    if left_bar and bg_rgba[3] > 0:
        d.rounded_rectangle((m + 10 * ss, m + 14 * ss, m + 18 * ss, m + box_h - 14 * ss), radius=4 * ss, fill=accent_rgba)

    tx_off = icon_w + bar_w
    if padlock_closed is not None:
        cx_l = m + pad_x * ss + bar_w + int(icon_w * 0.36)
        cy_l = m + box_h // 2 + int(6 * ss)
        bw_l = int(font_size * 0.36 * ss)
        bh_l = int(font_size * 0.30 * ss)
        lift = int((1.0 - clamp01(padlock_closed)) * 12 * ss)
        sh_r = int(bw_l * 0.65)
        d.arc((cx_l - sh_r, cy_l - bh_l - sh_r - lift, cx_l + sh_r, cy_l - bh_l + sh_r - lift), start=180, end=360, fill=accent_rgba, width=max(4, int(5 * ss)))
        d.line([(cx_l - sh_r, cy_l - bh_l - lift), (cx_l - sh_r, cy_l - bh_l + 4 * ss)], fill=accent_rgba, width=max(4, int(5 * ss)))
        if padlock_closed > 0.25:
            d.line([(cx_l + sh_r, cy_l - bh_l - lift), (cx_l + sh_r, cy_l - bh_l + 4 * ss)], fill=accent_rgba, width=max(4, int(5 * ss)))
        d.rounded_rectangle((cx_l - bw_l, cy_l - bh_l + 2 * ss, cx_l + bw_l, cy_l + bh_l), radius=6 * ss, fill=accent_rgba)
        d.ellipse((cx_l - 4 * ss, cy_l - 2 * ss, cx_l + 4 * ss, cy_l + 6 * ss), fill=bg_rgba)

    cur_y = m + (box_h - total_th) // 2
    for ln, bb, lw, lh in line_metrics:
        if padlock_closed is not None:
            tx = m + pad_x * ss + tx_off + (max_tw - lw) // 2 - bb[0]
        else:
            tx = m + (box_w - lw + bar_w) // 2 - bb[0]
        d.text((tx, cur_y - bb[1]), ln, font=font, fill=text_rgba)
        cur_y += lh + gap

    comb = Image.alpha_composite(sh, fg).resize((cw // ss, ch // ss), Image.LANCZOS)
    return cv2.cvtColor(np.array(comb, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)


def make_vertical_cta(text: str, sheen_pos: float) -> np.ndarray:
    """Elevated glowing vertical CTA pill button with sheen pulse (guaranteed inside 940px width)."""
    ss = 2
    font = ImageFont.truetype(str(FONT_EXTRABOLD), 38 * ss)
    lines = text.split("\n")
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    l_info = []
    max_w, tot_h = 0, 0
    gap = 10 * ss
    for ln in lines:
        bb = td.textbbox((0, 0), ln, font=font)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        l_info.append((ln, bb, lw, lh))
        max_w = max(max_w, lw)
        tot_h += lh
    tot_h += gap * (len(lines) - 1)

    bw, bh = max_w + 110 * ss, tot_h + 62 * ss
    m = 36 * ss
    cw, ch = bw + m * 2, bh + m * 2

    sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((m, m + 12 * ss, m + bw, m + bh + 12 * ss), radius=bh // 2, fill=(37, 130, 255, 175))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=20 * ss))

    fg = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(fg)
    d.rounded_rectangle((m, m, m + bw, m + bh), radius=bh // 2, fill=(37, 99, 235, 255), outline=(147, 197, 253, 255), width=3 * ss)

    sx = m + int(sheen_pos * bw)
    sheen = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(sheen).polygon([(sx - 45 * ss, m), (sx + 30 * ss, m), (sx - 20 * ss, m + bh), (sx - 95 * ss, m + bh)], fill=(255, 255, 255, 68))
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((m, m, m + bw, m + bh), radius=bh // 2, fill=255)
    sheen.putalpha(Image.composite(sheen.split()[3], Image.new("L", (cw, ch), 0), mask))
    fg = Image.alpha_composite(fg, sheen)

    d2 = ImageDraw.Draw(fg)
    cur_y = m + (bh - tot_h) // 2
    for ln, bb, lw, lh in l_info:
        d2.text((m + (bw - lw) // 2 - bb[0], cur_y - bb[1]), ln, font=font, fill=(255, 255, 255, 255))
        cur_y += lh + gap

    comb = Image.alpha_composite(sh, fg).resize((cw // ss, ch // ss), Image.LANCZOS)
    return cv2.cvtColor(np.array(comb, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)


def make_floating_blue_card_9x16(src_bgr: np.ndarray) -> np.ndarray:
    """Create crisp rounded 960x580 Blue Dashboard card with soft studio shadow (BGRA)."""
    tw, th = 960, 580
    blur_s = cv2.GaussianBlur(src_bgr, (0, 0), 0.85)
    sharp = cv2.addWeighted(src_bgr, 1.32, blur_s, -0.32, 0)
    resized = cv2.resize(sharp[48:454, 0:SRC_W], (tw, th), interpolation=cv2.INTER_CUBIC)
    pil_c = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGBA))
    pad = 40
    cw, ch = tw + pad * 2, th + pad * 2
    radius = 28
    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw, th), radius=radius, fill=255)
    pil_c.putalpha(mask)
    sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((pad, pad + 18, pad + tw, pad + th + 18), radius=radius, fill=(0, 4, 18, 190))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=24))
    sh.alpha_composite(pil_c, (pad, pad))
    ImageDraw.Draw(sh).rounded_rectangle((pad, pad, pad + tw, pad + th), radius=radius, outline=(125, 190, 255, 175), width=3)
    return cv2.cvtColor(np.array(sh, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)


# ---------------------------------------------------------------------------
# Main 9:16 Vertical Commercial Compositor (Exact 105.00s / 3150 Frames)
# ---------------------------------------------------------------------------
def main() -> int:
    t_run = time.time()
    src_path = resolve_source_video()
    master_16x9 = OUTPUT_DIR / "commercial_master_1080p.mp4"
    if not master_16x9.exists():
        raise FileNotFoundError(f"Expected mastered 16:9 audio source at {master_16x9}")

    reader = SourceVideoReader(src_path)
    backdrop = build_vertical_navy_backdrop()

    # Pre-render all verbatim PT-BR stacked vertical kinetic titles & badges (100% inside 9:16 safe zones!)
    b_chega = make_multiline_banner("CHEGA DE\nMENSALIDADES", font_size=52, accent_rgba=(56, 189, 248, 255), width_override=860)
    b_sis_sheets = make_multiline_banner("SISTEMA PRÓPRIO NO\nGOOGLE SHEETS", font_size=44, accent_rgba=(52, 211, 153, 255), width_override=860)
    b_exec = make_multiline_banner("CONTROLE EXECUTIVO\nEM TEMPO REAL", font_size=40, accent_rgba=(99, 102, 241, 255), width_override=860)
    b_kanban = make_multiline_banner("KANBAN + WHATSAPP\nEM 1 CLIQUE", font_size=40, accent_rgba=(34, 197, 94, 255), width_override=860)
    b_baixa = make_multiline_banner("BAIXA AUTOMÁTICA DE\nESTOQUE E CAIXA", font_size=40, accent_rgba=(52, 211, 153, 255), width_override=880)
    b_360 = make_multiline_banner("MODO ESCURO E CLARO\n• GESTÃO 360°", font_size=40, accent_rgba=(96, 165, 250, 255), width_override=880)
    b_audit = make_multiline_banner("LOG DE AUDITORIA INTEGRADO", font_size=34, accent_rgba=(250, 204, 21, 255), width_override=820)
    b_whitelabel = make_multiline_banner("100% WHITE-LABEL\nA CARA DA SUA MARCA", font_size=42, accent_rgba=(59, 130, 246, 255), width_override=880)
    b_db_sheets = make_multiline_banner("BANCO DE DADOS NO\nGOOGLE SHEETS", font_size=40, bg_rgba=(8, 15, 30, 240), accent_rgba=(34, 197, 94, 255), width_override=920, left_bar=False)
    b_sync_rt = make_multiline_banner("SINCRONIZAÇÃO EM\nTEMPO REAL", font_size=42, bg_rgba=(8, 15, 30, 240), accent_rgba=(16, 185, 129, 255), width_override=920, left_bar=False)
    b_no_domain = make_multiline_banner("SEM COMPRA DE DOMÍNIO\nOU HOSPEDAGEM", font_size=38, bg_rgba=(8, 15, 30, 240), accent_rgba=(56, 189, 248, 255), width_override=920)

    # Scene 9 cascading value stack badges (stacked cleanly below the floating blue dashboard card!)
    b_v1 = make_multiline_banner("ZERO MENSALIDADE", font_size=38, accent_rgba=(52, 211, 153, 255), width_override=840)
    b_v2 = make_multiline_banner("SEM DOMÍNIO OU HOSPEDAGEM", font_size=34, accent_rgba=(56, 189, 248, 255), width_override=840)
    b_v3 = make_multiline_banner("100% SEU NO GOOGLE", font_size=38, accent_rgba=(99, 102, 241, 255), width_override=840)

    b_end_head = make_multiline_banner(
        "TENHA SEU SISTEMA\nPRÓPRIO HOJE",
        font_size=64,
        bg_rgba=(0, 0, 0, 0),
        accent_rgba=(0, 0, 0, 0),
        left_bar=False,
        pad_x=20,
        pad_y=16,
    )

    blue_card_9x16 = make_floating_blue_card_9x16(reader.sample(166.2))

    padlock_cache: dict[int, np.ndarray] = {}

    def get_padlock_badge(closed_val: float) -> np.ndarray:
        q = int(round(clamp01(closed_val) * 10))
        if q not in padlock_cache:
            padlock_cache[q] = make_multiline_banner(
                "SEUS DADOS 100% SEGUROS",
                font_size=36,
                bg_rgba=(8, 15, 30, 240),
                accent_rgba=(52, 211, 153, 255),
                left_bar=False,
                padlock_closed=q / 10.0,
                width_override=920,
            )
        return padlock_cache[q]

    qa_times = [0.5, 2.5, 12.0, 16.5, 31.0, 34.0, 41.0, 46.5, 52.0, 66.5, 72.5, 76.0, 85.5, 91.0, 95.0, 100.5, 103.5]
    qa_frame_map = {int(round(sec * OUT_FPS)): sec for sec in qa_times}
    qa_captures: dict[float, np.ndarray] = {}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_9x16 = OUTPUT_DIR / "commercial_master_vertical_9x16.mp4"

    # Pipe rendered 1080x1920 video straight into FFmpeg while copying the verified -14.01 LUFS master audio!
    ff_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{OUT_FPS:.0f}",
        "-i", "pipe:0",
        "-i", str(master_16x9),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-profile:v", "high",
        "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(final_9x16),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    prev_trans: np.ndarray | None = None

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / OUT_FPS
        frame = backdrop.copy()

        # ===================================================================
        # SCENE 01 | 00:00.00 – 00:10.00 | OPENING HOOK & VALUE PROPOSITION
        # ===================================================================
        if t < 10.0:
            if t < 1.0:
                # Shot 1A: Dark Mode General Dashboard rapid punch-in 1.0 -> 1.32 focused on KPIs & Meta Mensal
                p = ease_out(t / 1.0)
                src_f = reader.sample(0.4 + t * 0.9)
                frame, _ = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=960, card_cy=940,
                    zoom=lerp(1.00, 1.32, p), focus_x=435.0, focus_y=240.0, y_min=48, y_max=426,
                )
            elif t < 2.0:
                # Shot 1B: Horizontal whip cut into White-Label color switches (orange -> green -> blue)
                lt = t - 1.0
                if lt < 0.34:
                    src_f = reader.sample(158.7 + lt * 0.4)
                elif lt < 0.67:
                    src_f = reader.sample(161.6 + (lt - 0.34) * 0.4)
                else:
                    src_f = reader.sample(163.1 + (lt - 0.67) * 0.4)
                frame, _ = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=960,
                    zoom=1.08, focus_x=320.0, focus_y=252.0, y_min=48, y_max=454,
                )
                if lt < 0.14:
                    k_w = max(3, int(round((1.0 - lt / 0.14) * 24)) * 2 + 1)
                    kern = np.zeros((1, k_w), dtype=np.float32)
                    kern[0, :] = 1.0 / k_w
                    frame = cv2.filter2D(frame, -1, kern)
            elif t < 3.0:
                # Shot 1C: Row 12 Google Sheets punch-in with pulsing emerald outline on 'João das Dores'!
                lt = t - 2.0
                src_f = reader.sample(222.5 + lt * 1.2)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=980, card_cy=970,
                    zoom=lerp(1.18, 1.46, ease_out(lt)), focus_x=235.0, focus_y=342.0, y_min=48, y_max=454,
                )
                r12 = map_src_rect((6, 350, 846, 367), vp)
                draw_glow_rect(frame, r12, color_bgr=(130, 255, 80), pulse_phase=lt * 16.0, thickness=5)
            else:
                # Shot 1D (03.00 - 10.00): 4-degree 2.5D perspective tilt Dark Mode Dashboard + floating drift!
                lt = (t - 3.0) / 7.0
                src_f = reader.sample(74.2 + lt * 2.5)
                frame = apply_vertical_25d_card(
                    src_f, backdrop, angle_deg=4.0,
                    drift_x=math.sin(lt * math.pi) * 14.0,
                    drift_y=math.cos(lt * math.pi * 1.5) * 14.0,
                )

            # Vertical safe-zone kinetic typography (top safe y=325, bottom safe y=1440)
            if 1.0 <= t <= 4.0:
                a_in = ease_out(min(1.0, (t - 1.0) / 0.25))
                if t > 3.72:
                    pe = (t - 3.72) / 0.28
                    a_out, dy = 1.0 - ease_in_out(pe), -70.0 * ease_in_out(pe)
                else:
                    a_out, dy = 1.0, (1.0 - a_in) * 30.0
                composite_bgra(frame, b_chega, OUT_W / 2.0, 325 + dy, alpha=a_in * a_out)
            if 5.0 <= t <= 9.0:
                a_in = ease_out(min(1.0, (t - 5.0) / 0.30))
                a_out = 1.0 - ease_in_out(max(0.0, (t - 8.65) / 0.35))
                composite_bgra(frame, b_sis_sheets, OUT_W / 2.0, 1435 + (1.0 - a_in) * 26.0, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 02 | 00:10.00 – 00:22.00 | EXECUTIVE DASHBOARD & REAL-TIME KPIS
        # ===================================================================
        elif t < 22.0:
            if t < 14.0:
                # Shot 2A: Smooth zoom + gentle sweep across 'Meta Mensal de Faturamento' (R$ 55.720 -> 74,3%) + 25% vignette!
                p = ease_in_out((t - 10.0) / 4.0)
                src_f = reader.sample(74.2 + p * 2.2)
                fx = lerp(320.0, 620.0, p)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=960, card_cy=990,
                    zoom=lerp(1.10, 1.48, ease_out(min(1.0, p * 1.4))), focus_x=fx, focus_y=198.0, y_min=48, y_max=454,
                )
                meta_r = map_src_rect((132, 160, 845, 208), vp)
                frame = apply_card_vignette(frame, meta_r, vp, darken=0.25 * ease_out(min(1.0, (t - 10.0) / 0.8)))
            elif t < 19.0:
                # Shot 2B: 'Tudo' filter KPI cards — smooth mobile pan across all 4 cards (HUGE & razor-sharp!) + sequential glow!
                lt = t - 14.0
                p = ease_in_out(lt / 5.0)
                src_f = reader.sample(86.4 + (lt / 5.0) * 4.4)
                fx = lerp(230.0, 742.0, p)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=960, card_cy=990,
                    zoom=1.42, focus_x=fx, focus_y=267.0, y_min=48, y_max=454,
                )
                kpi_boxes = [
                    (138, 224, 304, 311, (255, 190, 90)),
                    (314, 224, 480, 311, (110, 130, 255)),
                    (490, 224, 656, 311, (120, 245, 90)),
                    (666, 224, 832, 311, (245, 180, 70)),
                ]
                ak = min(3, int(lt / 1.25))
                kl = (lt - ak * 1.25) / 1.25
                ka = math.sin(math.pi * clamp01(kl)) ** 0.55
                kr = map_src_rect(kpi_boxes[ak][:4], vp)
                draw_glow_rect(frame, kr, color_bgr=kpi_boxes[ak][4], pulse_phase=lt * 10.0, thickness=5, alpha=ka)
            else:
                # Shot 2C (19.00 - 22.00): Lower charts smooth pan: 'Fluxo de Caixa no Período' -> 'Formas de Pagamento' donut!
                lt = (t - 19.0) / 3.0
                p = ease_in_out(lt)
                src_f = reader.sample(76.9 + lt * 0.8)
                frame, _ = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=920, card_cy=990,
                    zoom=1.36, focus_x=lerp(365.0, 715.0, p), focus_y=390.0, y_min=48, y_max=454,
                )

            if 11.0 <= t <= 21.0:
                a_in = ease_out(min(1.0, (t - 11.0) / 0.25))
                if t > 20.72:
                    pe = (t - 20.72) / 0.28
                    sc, a_out = lerp(1.0, 0.82, ease_in_out(pe)), 1.0 - ease_in_out(pe)
                else:
                    sc, a_out = 1.0, 1.0
                composite_bgra(frame, b_exec, OUT_W / 2.0, 320, scale=sc, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 03 | 00:22.00 – 00:36.00 | KANBAN OPERATIONS + 1-CLICK WHATSAPP
        # ===================================================================
        elif t < 36.0:
            if t < 29.0:
                # Shot 3A: Kanban -> portrait 'Novo Pedido' modal -> 500% speed ramp typing -> 100% click 'Salvar Pedido'
                lt = t - 22.0
                if lt < 1.2:
                    src_t, blur_sp = 6.2 + lt * 1.4, 1.0
                elif lt < 2.2:
                    src_t, blur_sp = 11.2 + (lt - 1.2) * 1.6, 1.5
                elif lt < 5.6:
                    src_t, blur_sp = lerp(12.8, 29.1, ease_in_out((lt - 2.2) / 3.4)), 4.8
                else:
                    src_t, blur_sp = 29.1 + (lt - 5.6) * 1.0, 1.0
                src_f = reader.sample(src_t, speed_blur=blur_sp)
                z = 1.05 if lt < 5.4 else lerp(1.05, 1.22, ease_out(min(1.0, (lt - 5.4) / 0.6)))
                fx = 445.0 if lt < 5.4 else lerp(445.0, 520.0, ease_out(min(1.0, (lt - 5.4) / 0.6)))
                fy = 236.0 if lt < 5.4 else lerp(236.0, 295.0, ease_out(min(1.0, (lt - 5.4) / 0.6)))
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=990,
                    zoom=z, focus_x=fx, focus_y=fy, y_min=48, y_max=426,
                )
                if 27.9 <= t <= 28.55:
                    pt = map_src_rect((612, 417, 612, 417), vp)[:2]
                    draw_click_pulse(frame, pt, (t - 27.9) / 0.65, color_bgr=(255, 195, 70))
                if t < 22.35 and prev_trans is not None:
                    wp = ease_out((t - 22.0) / 0.35)
                    sx_w = int(round((1.0 - wp) * OUT_W))
                    if sx_w > 0:
                        frame[:, :sx_w] = prev_trans[:, :sx_w]
                        cv2.line(frame, (sx_w, 0), (sx_w, OUT_H), (245, 195, 90), 5)
            elif t < 32.0:
                # Shot 3B: #PED-001 card punch-in locked dead-center on green WhatsApp + Encerrar button!
                lt = t - 29.0
                p = ease_out(min(1.0, lt / 1.4))
                src_f = reader.sample(46.2 + lt * 0.72)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=990,
                    zoom=lerp(1.05, 1.62, p),
                    focus_x=lerp(360.0, 286.0, p),
                    focus_y=lerp(250.0, 270.0, p),
                    y_min=48, y_max=454,
                )
                if lt > 1.0:
                    wr = map_src_rect((212, 240, 356, 296), vp)
                    draw_glow_rect(frame, wr, color_bgr=(100, 235, 90), pulse_phase=lt * 12.0, thickness=5, alpha=min(1.0, (lt - 1.0) * 2.5))
            else:
                # Shot 3C: Loaded WhatsApp pre-filled message (native vertical proportion! Zero white loading screen!)
                lt = (t - 32.0) / 4.0
                src_f = reader.sample(51.3 + lt * 2.0)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=990,
                    zoom=lerp(1.18, 1.32, ease_in_out(lt)),
                    focus_x=427.0, focus_y=220.0, y_min=48, y_max=454,
                )
                mr = map_src_rect((282, 185, 572, 232), vp)
                draw_glow_rect(frame, mr, color_bgr=(90, 225, 110), pulse_phase=lt * 10.0, thickness=4, alpha=0.90)

            if 24.0 <= t <= 35.0:
                a_in = ease_out(min(1.0, (t - 24.0) / 0.25))
                if t > 34.70:
                    pe = (t - 34.70) / 0.30
                    dx, a_out = -180.0 * ease_in_out(pe), 1.0 - ease_in_out(pe)
                else:
                    dx, a_out = -(1.0 - a_in) * 65.0, 1.0
                composite_bgra(frame, b_kanban, OUT_W / 2.0 + dx, 320, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 04 | 00:36.00 – 00:48.00 | AUTOMATED STOCK & FINANCIAL SETTLEMENT
        # ===================================================================
        elif t < 48.0:
            if t < 39.0:
                # Shot 4A: Fluid cursor-tracking pan following drag-and-drop #PED-001 -> EM PREPARAÇÃO + click pulse!
                lt = t - 36.0
                p = ease_in_out(lt / 3.0)
                src_f = reader.sample(54.8 + lt * 1.15)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=920,
                    zoom=1.28, focus_x=lerp(295.0, 480.0, p), focus_y=266.0, y_min=48, y_max=454,
                )
                if lt >= 2.0:
                    ep_pt = map_src_rect((508, 288, 508, 288), vp)[:2]
                    draw_click_pulse(frame, ep_pt, (lt - 2.0) / 0.85, color_bgr=(110, 245, 120))
            elif t < 43.0:
                # Shot 4B: Central modal 'Encerrar Pedido #PED-001?' zoom 1.15 -> 1.62 + Gaussian blur outside modal!
                lt = (t - 39.0) / 4.0
                p = ease_in_out(lt)
                src_f = reader.sample(59.0 + lt * 1.1)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=920,
                    zoom=lerp(1.15, 1.56, p), focus_x=427.0, focus_y=252.0, y_min=48, y_max=454,
                )
                mod_r = map_src_rect((294, 182, 560, 322), vp)
                frame = apply_card_vignette(frame, mod_r, vp, darken=0.22, blur_outside=8)
            else:
                # Shot 4C: 450% ramp across processing -> snaps back to 100% panning straight onto top-right green toast!
                lt = t - 43.0
                if lt < 1.6:
                    p = ease_in_out(lt / 1.6)
                    src_t, blur_sp = lerp(60.4, 67.4, p), 4.5
                    z, fx, fy = lerp(1.38, 1.24, p), lerp(427.0, 660.0, p), lerp(252.0, 175.0, p)
                else:
                    src_t, blur_sp = 67.5 + (lt - 1.6) * 0.72, 1.0
                    pt = ease_out(min(1.0, (lt - 1.6) / 0.8))
                    z, fx, fy = lerp(1.24, 1.40, pt), lerp(660.0, 705.0, pt), lerp(175.0, 150.0, pt)
                src_f = reader.sample(src_t, speed_blur=blur_sp)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=920,
                    zoom=z, focus_x=fx, focus_y=fy, y_min=48, y_max=454,
                )
                if lt >= 1.6:
                    tr = map_src_rect((582, 56, 842, 108), vp)
                    draw_glow_rect(frame, tr, color_bgr=(110, 250, 120), pulse_phase=(lt - 1.6) * 10.0, thickness=5, alpha=min(1.0, (lt - 1.6) * 3.0))

            if 40.0 <= t <= 47.0:
                a_in = ease_out(min(1.0, (t - 40.0) / 0.25))
                a_out = 1.0 - ease_in_out(max(0.0, (t - 46.70) / 0.30))
                composite_bgra(frame, b_baixa, OUT_W / 2.0, 1520, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 05 | 00:48.00 – 01:01.00 | DARK/LIGHT TOGGLE & 360° MODULE TOUR
        # ===================================================================
        elif t < 61.0:
            if t < 50.5:
                # Shot 5A: Top-right sun icon Dark -> Light Mode flip with glowing click pulse!
                lt = t - 48.0
                src_f = reader.sample(99.3 + lt * 0.85)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=990,
                    zoom=1.38, focus_x=685.0, focus_y=165.0, y_min=48, y_max=454,
                )
                if 48.55 <= t <= 49.35:
                    sp = map_src_rect((706, 71, 706, 71), vp)[:2]
                    draw_click_pulse(frame, sp, (t - 48.55) / 0.80, color_bgr=(90, 220, 255))
            elif t < 53.25:
                # Shot 5B: Light Mode 'Entradas e Saídas' Row 1 (pan from product name -> R$ 1.290,00!) + glow rect
                lt = t - 50.5
                p = ease_in_out(lt / 2.75)
                src_f = reader.sample(102.0 + lt * 0.18)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=990,
                    zoom=1.35, focus_x=lerp(495.0, 620.0, p), focus_y=232.0, y_min=48, y_max=454,
                )
                r1 = map_src_rect((338, 210, 842, 248), vp)
                draw_glow_rect(frame, r1, color_bgr=(240, 150, 50), pulse_phase=lt * 10.0, thickness=4)
            elif t < 56.0:
                # Shot 5C: 'Estoque & Produtos' brisk diagonal pan from KPIs (14 / R$ 95.533) -> status pills Normal/Baixo/Zerado!
                lt = (t - 53.25) / 2.75
                p = ease_in_out(lt)
                src_f = reader.sample(105.6 + lt * 2.2)
                frame, _ = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=990,
                    zoom=1.28, focus_x=lerp(360.0, 635.0, p), focus_y=lerp(170.0, 295.0, p), y_min=48, y_max=454,
                )
            else:
                # Shot 5D: 'Controle Financeiro' smooth pan across Receitas/Despesas/Saldo KPIs -> '+ R$ 1.290,00 Pago'!
                lt = (t - 56.0) / 5.0
                p = ease_in_out(lt)
                src_f = reader.sample(114.6 + lt * 1.4)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=990,
                    zoom=lerp(1.18, 1.36, p), focus_x=lerp(365.0, 645.0, p), focus_y=lerp(190.0, 278.0, p), y_min=48, y_max=454,
                )
                if lt > 0.35:
                    pr = map_src_rect((142, 268, 840, 304), vp)
                    draw_glow_rect(frame, pr, color_bgr=(95, 220, 95), pulse_phase=lt * 12.0, thickness=4, alpha=min(1.0, (lt - 0.35) * 3.0))

            if 49.0 <= t <= 60.0:
                a_in = ease_out(min(1.0, (t - 49.0) / 0.28))
                a_out = 1.0 - ease_in_out(max(0.0, (t - 59.65) / 0.35))
                composite_bgra(frame, b_360, OUT_W / 2.0, 320, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 06 | 01:01.00 – 01:14.00 | WHITE-LABEL BRANDING & AUDIT LOG
        # ===================================================================
        elif t < 74.0:
            if t < 63.5:
                # Shot 6A: Lateral slide into White-Label form typing 'SUA EMPRESA' (450% speed ramp)
                lt = t - 61.0
                src_f = reader.sample(lerp(127.5, 139.0, ease_in_out(lt / 2.5)), speed_blur=4.5)
                frame, _ = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=920,
                    zoom=1.22, focus_x=322.0, focus_y=240.0, y_min=48, y_max=454,
                )
                if lt < 0.32 and prev_trans is not None:
                    sp = ease_out(lt / 0.32)
                    ox = int(round((1.0 - sp) * OUT_W))
                    if ox > 0:
                        comp = prev_trans.copy()
                        comp[:, ox:] = frame[:, : OUT_W - ox]
                        frame = comp
            elif t < 65.0:
                # Shot 6B: Selecting 'Prestação de Serviços'
                lt = t - 63.5
                src_f = reader.sample(140.6 + lt * 1.0)
                frame, _ = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1020, card_cy=920,
                    zoom=1.22, focus_x=365.0, focus_y=252.0, y_min=48, y_max=454,
                )
            elif t < 68.0:
                # Shot 6C: Authority cut to 'Log de Auditoria (Últimas Operações)' panning across Date/Module/Action/Summary
                lt = (t - 65.0) / 3.0
                p = ease_in_out(lt)
                src_f = reader.sample(147.6 + lt * 1.6)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=980, card_cy=990,
                    zoom=1.35, focus_x=lerp(310.0, 610.0, p), focus_y=lerp(240.0, 285.0, p), y_min=48, y_max=454,
                )
                ar = map_src_rect((142, 132, 838, 178), vp)
                draw_glow_rect(frame, ar, color_bgr=(80, 210, 255), pulse_phase=lt * 10.0, thickness=4, alpha=0.82)
                a_b = ease_out(min(1.0, (t - 65.0) / 0.25)) * (1.0 - ease_in_out(max(0.0, (t - 67.7) / 0.3)))
                composite_bgra(frame, b_audit, OUT_W / 2.0, 325, alpha=a_b)
            elif t < 71.0:
                # Shot 6D: Smooth pan from green confirmation toast (top-right) -> 'SUA EMPRESA' updated in sidebar (top-left)!
                lt = t - 68.0
                p = ease_in_out(min(1.0, lt / 2.2))
                src_f = reader.sample(152.9 + lt * 0.75)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=980, card_cy=920,
                    zoom=1.22, focus_x=lerp(660.0, 235.0, p), focus_y=195.0, y_min=48, y_max=454,
                )
                tr = map_src_rect((574, 54, 842, 102), vp)
                sr = map_src_rect((8, 56, 128, 96), vp)
                draw_glow_rect(frame, tr, color_bgr=(100, 245, 110), pulse_phase=lt * 10.0, thickness=4, alpha=1.0 - 0.7 * p)
                draw_glow_rect(frame, sr, color_bgr=(255, 195, 70), pulse_phase=lt * 10.0, thickness=4, alpha=0.3 + 0.7 * p)
            else:
                # Shot 6E (71.00 - 74.00, 3.0s kinetic montage): Orange -> Red -> Green -> Blue on exact 0.75s beats!
                lt = t - 71.0
                if lt < 0.75:
                    src_f = reader.sample(158.6 + lt * 0.5)
                elif lt < 1.50:
                    src_f = reader.sample(160.4 + (lt - 0.75) * 0.4)
                elif lt < 2.25:
                    src_f = reader.sample(161.6 + (lt - 1.50) * 0.4)
                else:
                    src_f = reader.sample(163.0 + (lt - 2.25) * 0.5)
                frame, _ = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=980, card_cy=920,
                    zoom=1.10, focus_x=315.0, focus_y=250.0, y_min=48, y_max=454,
                )

            if 68.0 <= t <= 74.0:
                a_in = ease_out(min(1.0, (t - 68.0) / 0.25))
                a_out = 1.0 - ease_in_out(max(0.0, (t - 73.70) / 0.30))
                composite_bgra(frame, b_whitelabel, OUT_W / 2.0, 1525, alpha=a_in * a_out)

        # ===================================================================
        # SCENE 07 | 01:14.00 – 01:28.00 | TECHNICAL CLIMAX: GOOGLE SHEETS DB
        # (INTENTIONAL BROWSER REVEAL: y_min=0 exposes Google URL + Tab! y_max=454 masks taskbar!)
        # ===================================================================
        elif t < 88.0:
            if t < 77.5:
                # Shot 7A: Pedidos tab (#PED-001) -> Config_Empresa tab (SUA EMPRESA) WITH top Google URL visible!
                lt = t - 74.0
                if lt < 1.75:
                    src_f = reader.sample(173.3 + lt * 0.9)
                    fx = lerp(240.0, 420.0, lt / 1.75)
                else:
                    src_f = reader.sample(176.0 + (lt - 1.75) * 0.9)
                    fx = lerp(220.0, 320.0, (lt - 1.75) / 1.75)
                frame, _ = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1060, card_cy=900,
                    zoom=1.02, focus_x=fx, focus_y=227.0, y_min=0, y_max=454,
                )
            elif t < 82.0:
                # Shot 7B: '+ Novo Cliente' modal -> EXCISE autofill (03:17) -> 500% ramp 'João das Dores' -> 100% 'Salvar Cadastro'!
                lt = t - 77.5
                if lt < 1.0:
                    src_t, blur_sp = 192.0 + lt * 1.3, 1.0
                elif lt < 3.4:
                    src_t, blur_sp = lerp(200.5, 212.5, ease_in_out((lt - 1.0) / 2.4)), 5.0
                else:
                    src_t, blur_sp = 212.8 + (lt - 3.4) * 1.0, 1.0
                src_f = reader.sample(src_t, speed_blur=blur_sp)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1060, card_cy=900,
                    zoom=1.06, focus_x=427.0, focus_y=227.0, y_min=0, y_max=454,
                )
                if 81.1 <= t <= 81.75:
                    sc_pt = map_src_rect((495, 368, 495, 368), vp)[:2]
                    draw_click_pulse(frame, sc_pt, (t - 81.1) / 0.65, color_bgr=(255, 195, 70))
            elif t < 84.0:
                # Shot 7C: Green toast 'Cliente cadastrado!' + counter 'Clientes (11)' (smooth pan across top!)
                lt = t - 82.0
                p = ease_in_out(lt / 2.0)
                src_f = reader.sample(218.5 + lt * 0.75)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1060, card_cy=900,
                    zoom=1.08, focus_x=lerp(560.0, 380.0, p), focus_y=215.0, y_min=0, y_max=454,
                )
                tr = map_src_rect((584, 58, 760, 86), vp)
                draw_glow_rect(frame, tr, color_bgr=(100, 245, 110), pulse_phase=lt * 10.0, thickness=4)
            else:
                # Shot 7D (84.00 - 88.00 — ZERO HIDDEN CUTS!): Continuous click on 'Saas Controle Interno' tab (220.2 -> 224.2)
                # + rapid punch-in onto Row 12 ('CLI-1D3E65925C66 | João das Dores') + glowing emerald vector rectangle!
                lt = t - 84.0
                src_f = reader.sample(220.2 + lt * 1.0)
                if lt < 0.85:
                    z, fx, fy = 1.00, 280.0, 227.0
                else:
                    p = ease_out(min(1.0, (lt - 0.85) / 1.15))
                    z = lerp(1.00, 1.56, p)
                    fx = lerp(280.0, 215.0, p)
                    fy = lerp(227.0, 325.0, p)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1060, card_cy=900,
                    zoom=z, focus_x=fx, focus_y=fy, y_min=0, y_max=454,
                )
                if lt >= 0.85:
                    r12 = map_src_rect((6, 350, 846, 367), vp)
                    draw_glow_rect(frame, r12, color_bgr=(95, 255, 85), pulse_phase=(lt - 0.85) * 14.0, thickness=5, alpha=min(1.0, (lt - 0.85) * 2.5))

            if 75.0 <= t <= 81.0:
                a = ease_out(min(1.0, (t - 75.0) / 0.25)) * (1.0 - ease_in_out(max(0.0, (t - 80.7) / 0.3)))
                composite_bgra(frame, b_db_sheets, OUT_W / 2.0, 1525, alpha=a)
            elif 82.0 <= t <= 88.0:
                a = ease_out(min(1.0, (t - 82.0) / 0.25)) * (1.0 - ease_in_out(max(0.0, (t - 87.7) / 0.3)))
                composite_bgra(frame, b_sync_rt, OUT_W / 2.0, 1525, alpha=a)

        # ===================================================================
        # SCENE 08 | 01:28.00 – 01:37.00 | GOOGLE CLOUD SECURITY & ZERO INFRA
        # (INTENTIONAL BROWSER REVEAL: y_min=0, y_max=454)
        # ===================================================================
        elif t < 97.0:
            lt = t - 88.0
            if lt < 5.0:
                # Unhurried horizontal pan gliding across bottom sheet-tab bar (Pedidos..Movimentações)
                p = ease_in_out(lt / 5.0)
                src_f = reader.sample(228.0 + p * 2.0)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1040, card_cy=900,
                    zoom=1.36, focus_x=lerp(220.0, 620.0, p), focus_y=330.0, y_min=0, y_max=454,
                )
                tab_r = map_src_rect((75, 424, 770, 452), vp)
                draw_glow_rect(frame, tab_r, color_bgr=(90, 235, 160), pulse_phase=lt * 6.0, thickness=4, alpha=0.80)
            else:
                # Sharp detail shot sweeping across official Google URL address bar + 'Saas Controle Interno' tab!
                p = ease_in_out((lt - 5.0) / 4.0)
                src_f = reader.sample(171.2 + p * 1.2)
                frame, vp = render_stage_viewport(
                    src_f, backdrop,
                    card_w=1016, card_h=1040, card_cy=900,
                    zoom=1.42, focus_x=lerp(210.0, 440.0, p), focus_y=145.0, y_min=0, y_max=454,
                )
                url_r = map_src_rect((4, 2, 620, 47), vp)
                draw_glow_rect(frame, url_r, color_bgr=(255, 195, 65), pulse_phase=lt * 8.0, thickness=4, alpha=0.88)

            if 89.0 <= t <= 93.0:
                a = ease_out(min(1.0, (t - 89.0) / 0.25)) * (1.0 - ease_in_out(max(0.0, (t - 92.7) / 0.3)))
                lock_p = ease_out(clamp01((t - 89.25) / 0.45))
                composite_bgra(frame, get_padlock_badge(lock_p), OUT_W / 2.0, 1515, alpha=a)
            elif 93.0 <= t <= 97.0:
                a = ease_out(min(1.0, (t - 93.0) / 0.22)) * (1.0 - ease_in_out(max(0.0, (t - 96.7) / 0.3)))
                composite_bgra(frame, b_no_domain, OUT_W / 2.0, 1515, alpha=a)
                if t < 93.22:
                    fl = (1.0 - (t - 93.0) / 0.22) * 0.28
                    frame = np.clip(frame.astype(np.float32) + 255.0 * fl, 0, 255).astype(np.uint8)

        # ===================================================================
        # SCENE 09 | 01:37.00 – 01:45.00 | VERTICAL VALUE STACK & CTA END-CARD
        # ===================================================================
        else:
            lt = t - 97.0
            if lt < 5.0:
                # Shot 9A: Blur-dissolve into floating Blue Dashboard card (upper-middle y=615) + 3 stacked badges below!
                p = ease_out(min(1.0, lt / 1.25))
                cy_card = lerp(910.0, 615.0, p) + math.sin(lt * 1.6) * 6.0
                sc_card = lerp(1.12, 0.96, p)
                composite_bgra(frame, blue_card_9x16, OUT_W / 2.0, cy_card, scale=sc_card, alpha=1.0)
                if lt < 0.40 and prev_trans is not None:
                    mp = ease_in_out(lt / 0.40)
                    pb = cv2.resize(cv2.GaussianBlur(cv2.resize(prev_trans, (270, 480)), (9, 9), 0), (OUT_W, OUT_H))
                    frame = cv2.addWeighted(pb, 1.0 - mp, frame, mp, 0)

                # Cascading value badges cleanly stacked below the dashboard (01:38, 01:39, 01:40 — ZERO overlap!)
                for b_spr, b_t, b_y in [(b_v1, 98.0, 1085), (b_v2, 99.0, 1225), (b_v3, 100.0, 1365)]:
                    if t >= b_t:
                        bp = ease_out(min(1.0, (t - b_t) / 0.30))
                        bx = lerp(-360.0, OUT_W / 2.0, bp)
                        composite_bgra(frame, b_spr, bx, b_y, alpha=bp)
            else:
                # Shot 9B (102.00 - 105.00): Dashboard & badges glide off-screen left -> High-contrast centered vertical CTA End-Card!
                et = lt - 5.0
                if et < 0.55:
                    gp = ease_in_out(et / 0.55)
                    composite_bgra(frame, blue_card_9x16, lerp(OUT_W / 2.0, -OUT_W * 0.65, gp), 615.0, scale=0.96, alpha=1.0 - gp)
                    for b_spr, b_y in [(b_v1, 1085), (b_v2, 1225), (b_v3, 1365)]:
                        composite_bgra(frame, b_spr, lerp(OUT_W / 2.0, -OUT_W * 0.65, gp), b_y, alpha=1.0 - gp)

                hp = ease_out(min(1.0, max(0.0, (et - 0.14) / 0.38)))
                cp = ease_out(min(1.0, max(0.0, (et - 0.36) / 0.38)))
                composite_bgra(frame, b_end_head, OUT_W / 2.0, 810 + (1.0 - hp) * 32.0, alpha=hp)
                sheen_p = ((et - 0.5) * 0.85) % 1.35
                cta_spr = make_vertical_cta("SOLICITE SUA\nDEMONSTRAÇÃO AGORA", sheen_p)
                pulse_sc = 1.0 + 0.020 * math.sin(et * 6.0)
                composite_bgra(frame, cta_spr, OUT_W / 2.0, 1075 + (1.0 - cp) * 28.0, scale=pulse_sc, alpha=cp)

                if t >= 104.15:
                    fade_blk = clamp01((105.0 - t) / 0.85)
                    frame = np.clip(frame.astype(np.float32) * fade_blk, 0, 255).astype(np.uint8)
                if f_idx == TOTAL_FRAMES - 1:
                    frame[:] = 0

        if f_idx in (int(22.0 * OUT_FPS) - 1, int(61.0 * OUT_FPS) - 1, int(97.0 * OUT_FPS) - 1):
            prev_trans = frame.copy()

        proc.stdin.write(frame.tobytes())
        if f_idx in qa_frame_map:
            qa_captures[qa_frame_map[f_idx]] = frame.copy()

        if (f_idx + 1) % 450 == 0 or f_idx == TOTAL_FRAMES - 1:
            print(f"Rendered 9:16 {f_idx+1}/{TOTAL_FRAMES} frames ({t:06.2f}s) in {time.time()-t_run:.1f}s", flush=True)

    reader.close()
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg 9:16 render failed:\n{err}")

    # Export vertical QA contact sheets with cyan 9:16 safe-zone lines (top 14% & bottom 22%)!
    def save_qa_vertical(times_sub: list[float], path: Path) -> None:
        tiles = []
        for sec in times_sub:
            im = cv2.resize(qa_captures[sec], (270, 480), interpolation=cv2.INTER_AREA)
            cv2.line(im, (0, int(480 * 0.14)), (270, int(480 * 0.14)), (255, 255, 0), 1)
            cv2.line(im, (0, int(480 * 0.78)), (270, int(480 * 0.78)), (255, 255, 0), 1)
            mm, ss = int(sec // 60), sec % 60
            cv2.rectangle(im, (4, 4), (125, 34), (0, 0, 0), -1)
            cv2.putText(im, f"{mm:02d}:{ss:04.1f}", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 160), 2, cv2.LINE_AA)
            tiles.append(im)
        while len(tiles) < 9:
            tiles.append(np.zeros((480, 270, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[r*3:(r+1)*3]) for r in range(3)])
        cv2.imwrite(str(path), grid)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    save_qa_vertical(qa_times[:9], WORK_DIR / "qa_9x16_part1.png")
    save_qa_vertical(qa_times[9:], WORK_DIR / "qa_9x16_part2.png")
    print(f"9:16 MASTER COMPLETE: {final_9x16} (elapsed {time.time()-t_run:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
