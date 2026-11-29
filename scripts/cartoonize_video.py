#!/usr/bin/env python3
"""High-craft, temporally coherent 2D cartoon animation pipeline (Tier 1 ONNX + Tier 2 Cel2D).

Transforms raw video into cinema-grade cel-shaded 2D animation while preserving 1:1
framing, orientation, pacing, expressions, scene cuts, and synchronized original audio.

Engines:
  - Tier 1 (`hayao`, `shinkai`): AnimeGANv3 ONNX neural cel-shading + CIE Lab color
    harmonization + speckle-free XDoG charcoal-navy ink reinforcement + bidirectional
    DIS optical-flow temporal stabilization with forward-backward occlusion gating.
  - Tier 2 (`cel2d`): Deterministic multi-scale edge-preserving surface flattening +
    scene-locked CIE Lab soft-stepped cel quantization + XDoG/Scharr ink lineart +
    DIS optical-flow temporal stabilization (zero external model dependency).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.probe import MediaInfo, probe_media
from scripts.utils import WORK_DIR, run_cmd, setup_logging

logger = logging.getLogger("video_pipeline.cartoonize")

MODELS_DIR = PROJECT_ROOT / "assets" / "models"
ONNX_MODELS = {
    "hayao": MODELS_DIR / "AnimeGANv3_Hayao_36.onnx",
    "shinkai": MODELS_DIR / "AnimeGANv3_Shinkai_37.onnx",
}


# ---------------------------------------------------------------------------
# Phase 2: Normalization, Rotation Bake & Shot-Cut Detection
# ---------------------------------------------------------------------------
def normalize_source_video(
    input_path: Path,
    normalized_path: Path,
    *,
    denoise_strength: str = "light",
) -> tuple[Path, MediaInfo]:
    """Bake rotation, enforce exact CFR matching source cadence, and lightly deblock."""
    src_info = probe_media(input_path)
    normalized_path.parent.mkdir(parents=True, exist_ok=True)
    target_fps = round(src_info.fps, 3) if src_info.fps > 0 else 30.0

    # Gentle compression deblocking before edge/style extraction
    if denoise_strength == "none":
        vf = f"fps={target_fps},format=yuv420p"
    elif denoise_strength == "strong":
        vf = f"fps={target_fps},hqdn3d=2.5:1.8:4.0:3.0,format=yuv420p"
    else:
        vf = f"fps={target_fps},hqdn3d=1.6:1.2:2.8:2.2,format=yuv420p"

    logger.info(
        "Normalizing '%s' (%dx%d @ %.3ffps, %.3fs) -> '%s'",
        input_path.name,
        src_info.width,
        src_info.height,
        target_fps,
        src_info.duration,
        normalized_path.name,
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(input_path),
        "-vf", vf,
        "-fps_mode", "cfr",
        "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        str(normalized_path),
    ]
    run_cmd(cmd)
    return normalized_path, probe_media(normalized_path)


def load_frames_range(video_path: Path, start_idx: int = 0, end_idx: int = -1) -> list[np.ndarray]:
    """Read frames [start_idx, end_idx) from a CFR video cleanly."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    s = max(0, start_idx)
    e = total if end_idx < 0 else min(total, end_idx)
    if s > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
    frames: list[np.ndarray] = []
    for _ in range(max(0, e - s)):
        ok, frm = cap.read()
        if not ok:
            break
        frames.append(frm)
    cap.release()
    return frames


def detect_shot_cuts_and_motion(frames: list[np.ndarray]) -> tuple[set[int], np.ndarray]:
    """Detect shot cuts (color histogram break + MAD spike) and per-frame motion magnitude."""
    n = len(frames)
    cuts: set[int] = {0}
    mads = np.zeros(n, dtype=np.float32)
    if n <= 1:
        return cuts, mads

    prev_g = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    prev_h = cv2.calcHist([frames[0]], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    cv2.normalize(prev_h, prev_h)

    for i in range(1, n):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mad = float(np.mean(np.abs(g - prev_g)))
        mads[i] = mad
        h = cv2.calcHist([frames[i]], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(h, h)
        corr = float(cv2.compareHist(prev_h, h, cv2.HISTCMP_CORREL))
        if (corr < 0.78 and mad > 16.0) or corr < 0.58 or mad > 35.0:
            cuts.add(i)
        prev_g, prev_h = g, h

    return cuts, mads


# ---------------------------------------------------------------------------
# Coherent Ink Lineart Extraction (XDoG + Morphological Scharr, ZERO adaptiveThreshold)
# ---------------------------------------------------------------------------
def extract_coherent_ink_mask(
    bgr: np.ndarray,
    *,
    sigma: float = 0.85,
    k_sigma: float = 1.65,
    p_sharp: float = 18.0,
    eps: float = 0.035,
    phi: float = 14.0,
    min_component_area: int = 20,
) -> np.ndarray:
    """Extract clean, speckle-free hand-inked contours using XDoG + Scharr hysteresis."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Edge-preserving pre-smooth prevents texture noise ("crawling ants")
    smooth = cv2.bilateralFilter((gray * 255.0).astype(np.uint8), 5, 28, 28).astype(np.float32) / 255.0

    g1 = cv2.GaussianBlur(smooth, (0, 0), sigma)
    g2 = cv2.GaussianBlur(smooth, (0, 0), sigma * k_sigma)
    dog = (1.0 + p_sharp) * g1 - p_sharp * g2

    # Soft XDoG response: 1.0 on crisp dark contours, 0.0 on flat regions
    xdog_ink = np.where(dog >= eps, 0.0, 1.0 - (1.0 + np.tanh(phi * (dog - eps)))).astype(np.float32)
    xdog_ink = np.clip(xdog_ink, 0.0, 1.0)

    # Scharr gradient magnitude gate to suppress soft cheek-shadow creases & flat-region artifacts
    gx = cv2.Scharr(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(smooth, cv2.CV_32F, 0, 1)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    grad_gate = np.clip((grad_mag - 0.22) / 0.42, 0.0, 1.0)

    combined = np.clip(xdog_ink * 0.60 + grad_gate * 0.60, 0.0, 1.0)
    # Hysteresis-style dual threshold via morphological reconstruction
    strong = (combined > 0.56).astype(np.uint8)
    weak = (combined > 0.34).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    recon = cv2.bitwise_and(cv2.dilate(strong, kernel, iterations=2), weak)

    # Purge tiny floating speckles ("crawling ants") via connected-component area filter
    num_lbls, labels, stats, _ = cv2.connectedComponentsWithStats(recon, connectivity=8)
    clean_bin = np.zeros_like(recon)
    for lbl in range(1, num_lbls):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_component_area:
            clean_bin[labels == lbl] = 255

    # Soft luminance-weighted ink opacity (avoid muddying very dark regions or faces)
    lum_weight = np.clip((smooth - 0.14) / 0.36, 0.22, 1.0)
    ink_soft = cv2.GaussianBlur(clean_bin.astype(np.float32) / 255.0, (3, 3), 0.55)
    return np.clip(ink_soft * combined * lum_weight, 0.0, 1.0)


def composite_ink_lineart(
    bgr: np.ndarray,
    ink_mask: np.ndarray,
    *,
    line_weight: float = 0.14,
    ink_bgr: tuple[int, int, int] = (32, 20, 22),  # Deep charcoal-navy (RGB 22, 20, 32)
) -> np.ndarray:
    """Composite deep charcoal-navy ink contours smoothly onto cel-shaded base."""
    if line_weight <= 0.0:
        return bgr
    alpha = np.clip(ink_mask * line_weight, 0.0, 0.85)[:, :, None]
    ink_arr = np.array(ink_bgr, dtype=np.float32).reshape((1, 1, 3))
    out = bgr.astype(np.float32) * (1.0 - alpha) + ink_arr * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Tier 1 Engine: AnimeGANv3 ONNX + Color Harmonization + Micro-Ink Polish
# ---------------------------------------------------------------------------
class AnimeGANv3Stylizer:
    """Tier 1 neural anime cel-shading engine using verified AnimeGANv3 ONNX weights."""

    def __init__(self, preset: str = "hayao", infer_scale: float = 0.80, num_threads: int = 2) -> None:
        import onnxruntime as ort

        model_path = ONNX_MODELS.get(preset)
        if not model_path or not model_path.exists():
            raise FileNotFoundError(
                f"ONNX model for preset '{preset}' not found at {model_path}. "
                "Use --style-preset cel2d for zero-dependency Tier 2 mode."
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.preset = preset
        self.infer_scale = float(infer_scale)
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.inp_name = self.sess.get_inputs()[0].name
        logger.info("Loaded Tier 1 ONNX model '%s' (infer_scale=%.2f)", model_path.name, self.infer_scale)

    def stylize_frame(self, bgr: np.ndarray, *, line_weight: float = 0.14) -> np.ndarray:
        """Run AnimeGANv3 inference + CIE Lab color harmonization + subtle high-res ink polish."""
        h, w = bgr.shape[:2]
        nw = max(64, (int(round(w * self.infer_scale)) // 8) * 8)
        nh = max(64, (int(round(h * self.infer_scale)) // 8) * 8)

        rgb_in = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        tensor = (rgb_in.astype(np.float32) / 127.5 - 1.0)[None, ...]
        out_raw = self.sess.run(None, {self.inp_name: tensor})[0][0]
        rgb_out = np.clip((out_raw + 1.0) * 127.5, 0, 255).astype(np.uint8)
        neural_bgr = cv2.resize(cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_CUBIC)

        # Post-inference CIE Lab color harmonization:
        # Neutralize Hayao's warm olive-ochre shift while preserving vibrant 2D cel fills & fresh skin tones
        lab_n = cv2.cvtColor(neural_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        src_flat = cv2.bilateralFilter(bgr, 7, 45, 45)
        lab_s = cv2.cvtColor(src_flat, cv2.COLOR_BGR2LAB).astype(np.float32)

        chroma_blend = 0.30 if self.preset == "hayao" else 0.18
        a_ch = lab_n[:, :, 1] * (1.0 - chroma_blend) + lab_s[:, :, 1] * chroma_blend
        b_ch = lab_n[:, :, 2] * (1.0 - chroma_blend) + lab_s[:, :, 2] * chroma_blend
        l_norm = lab_n[:, :, 0] / 255.0
        mid_w = np.clip(1.0 - np.abs(l_norm - 0.55) * 1.6, 0.2, 1.0)
        lab_n[:, :, 1] = np.clip(128.0 + (a_ch - 128.0) * (1.0 + 0.10 * mid_w), 0, 255)
        lab_n[:, :, 2] = np.clip(128.0 + (b_ch - 128.0) * (1.0 + 0.08 * mid_w), 0, 255)
        lab_n[:, :, 2] = np.clip(lab_n[:, :, 2] + (l_norm - 0.48) * 2.5, 0, 255)
        harmonized = cv2.cvtColor(lab_n.astype(np.uint8), cv2.COLOR_LAB2BGR)

        if line_weight > 0.0:
            ink = extract_coherent_ink_mask(bgr, min_component_area=26)
            harmonized = composite_ink_lineart(harmonized, ink, line_weight=line_weight)

        return harmonized


def _build_hb_cel_lut(levels: int = 4, steepness: float = 11.5, cel_mix: float = 0.58) -> np.ndarray:
    """Build globally locked Hanna-Barbera smooth sigmoid-stepped cel luminance LUT."""
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    centers = np.linspace(0.20, 0.82, levels - 1)
    y = np.zeros_like(x)
    step = 1.0 / levels
    for c in centers:
        y += step / (1.0 + np.exp(-steepness * (x - c)))
    y = (y - y.min()) / max(1e-6, y.max() - y.min())
    out = cel_mix * y + (1.0 - cel_mix) * x
    out = np.clip(0.05 + 0.92 * out, 0.0, 1.0)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


class HannaBarberaStylizer:
    """Classic 1960s-1970s Hanna-Barbera Saturday-morning cel-animation engine.

    Combines AnimeGANv3 structural cartoonization with flat gouache surface flattening,
    YCrCb skin protection (crisp expressive faces without cheek blotches), focus-weighted
    cel-over-painted-background separation, vintage 1960s Technicolor/turquoise-sky palette,
    and warm espresso-black xerography ink lineart.
    """

    def __init__(self, infer_scale: float = 0.80, num_threads: int = 2) -> None:
        import onnxruntime as ort

        model_path = ONNX_MODELS["hayao"]
        if not model_path.exists():
            raise FileNotFoundError(f"Base ONNX model not found at {model_path} for Hanna-Barbera preset.")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.infer_scale = float(infer_scale)
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.inp_name = self.sess.get_inputs()[0].name
        self.cel_lut_bg = _build_hb_cel_lut(levels=4, steepness=11.5, cel_mix=0.58)
        self.cel_lut_skin = _build_hb_cel_lut(levels=4, steepness=7.0, cel_mix=0.22)
        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        logger.info("Loaded Hanna-Barbera cel-animation engine (base '%s', infer_scale=%.2f)", model_path.name, self.infer_scale)

    def stylize_frame(self, bgr: np.ndarray, *, line_weight: float = 0.72) -> np.ndarray:
        """Render frame in authentic 1960s Hanna-Barbera cel-over-gouache style."""
        h, w = bgr.shape[:2]
        nw = max(64, (int(round(w * self.infer_scale)) // 8) * 8)
        nh = max(64, (int(round(h * self.infer_scale)) // 8) * 8)

        # 1. Neural structural cartoon base
        rgb_in = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        tensor = (rgb_in.astype(np.float32) / 127.5 - 1.0)[None, ...]
        out_raw = self.sess.run(None, {self.inp_name: tensor})[0][0]
        rgb_out = np.clip((out_raw + 1.0) * 127.5, 0, 255).astype(np.uint8)
        neural = cv2.resize(cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_CUBIC)

        # 2. YCrCb skin mask for smooth cel faces with crisp eyes/glasses/smiles
        src_sm = cv2.bilateralFilter(bgr, 5, 28, 28)
        ycrcb = cv2.cvtColor(src_sm, cv2.COLOR_BGR2YCrCb)
        skin_raw = (
            (ycrcb[:, :, 1] >= 133)
            & (ycrcb[:, :, 1] <= 176)
            & (ycrcb[:, :, 2] >= 78)
            & (ycrcb[:, :, 2] <= 128)
            & (ycrcb[:, :, 0] >= 55)
        ).astype(np.uint8) * 255
        skin_clean = cv2.morphologyEx(skin_raw, cv2.MORPH_OPEN, self._k5)
        skin_clean = cv2.morphologyEx(skin_clean, cv2.MORPH_CLOSE, self._k9)
        skin_soft = cv2.GaussianBlur(skin_clean.astype(np.float32) / 255.0, (9, 9), 0)
        skin_inner = cv2.erode(skin_clean, self._k5, iterations=1).astype(np.float32) / 255.0
        skin_inner = cv2.GaussianBlur(skin_inner, (5, 5), 0)

        # 3. Focus-weighted cel-foreground vs. painted-gouache-background mask
        src_gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap_abs = np.abs(cv2.Laplacian(src_gray_u8, cv2.CV_32F, ksize=3))
        sharp_energy = cv2.GaussianBlur(lap_abs, (35, 35), 0)
        fg_focus = np.clip((sharp_energy - 3.0) / 8.0, 0.22, 1.0)

        # 4. Flat gouache surface flattening (protects crisp facial geometry inside skin)
        cel_flat = cv2.edgePreservingFilter(neural, flags=cv2.RECURS_FILTER, sigma_s=36, sigma_r=0.28)
        cel_flat = cv2.bilateralFilter(cel_flat, d=7, sigmaColor=36, sigmaSpace=36)
        skin_crisp = cv2.bilateralFilter(neural, d=5, sigmaColor=22, sigmaSpace=22)
        base_cel = (
            cel_flat.astype(np.float32) * (1.0 - skin_soft[:, :, None])
            + skin_crisp.astype(np.float32) * skin_soft[:, :, None]
        ).astype(np.uint8)

        # 5. Authentic 1960s Hanna-Barbera Saturday-morning Technicolor & gouache palette
        lab_c = cv2.cvtColor(base_cel, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_s = cv2.cvtColor(src_sm, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_c[:, :, 1] = lab_c[:, :, 1] * 0.74 + lab_s[:, :, 1] * 0.26
        lab_c[:, :, 2] = lab_c[:, :, 2] * 0.74 + lab_s[:, :, 2] * 0.26

        l_u8 = np.clip(lab_c[:, :, 0], 0, 255).astype(np.uint8)
        l_bg = cv2.LUT(l_u8, self.cel_lut_bg).astype(np.float32)
        l_sk = cv2.LUT(l_u8, self.cel_lut_skin).astype(np.float32)
        lab_c[:, :, 0] = l_bg * (1.0 - skin_soft) + l_sk * skin_soft

        l_norm = lab_c[:, :, 0] / 255.0
        mid_w = np.clip(1.0 - np.abs(l_norm - 0.54) * 1.45, 0.28, 1.0)
        sat_boost = (0.34 * (1.0 - skin_soft) + 0.14 * skin_soft) * mid_w
        lab_c[:, :, 1] = np.clip(128.0 + (lab_c[:, :, 1] - 128.0) * (1.0 + sat_boost), 0, 255)
        lab_c[:, :, 2] = np.clip(128.0 + (lab_c[:, :, 2] - 128.0) * (1.0 + sat_boost * 0.90), 0, 255)
        lab_c[:, :, 2] = np.clip(lab_c[:, :, 2] + (l_norm - 0.44) * 4.5, 0, 255)
        cel_bgr = cv2.cvtColor(np.clip(lab_c, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

        # Vintage 1960s robin's-egg turquoise sky + olive-emerald gouache foliage
        hsv = cv2.cvtColor(cel_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        sky_mask = (
            np.clip((val - 150.0) / 55.0, 0.0, 1.0)
            * np.clip(1.0 - np.abs(hue - 108.0) / 18.0, 0.0, 1.0)
            * np.clip((sat - 16.0) / 34.0, 0.0, 1.0)
        )
        sky_mask = cv2.GaussianBlur(sky_mask, (9, 9), 0)
        hue = np.where(sky_mask > 0.04, hue * (1.0 - 0.62 * sky_mask) + 93.0 * (0.62 * sky_mask), hue)
        sat = np.clip(sat + sky_mask * 36.0, 0, 255)

        green_mask = np.clip(1.0 - np.abs(hue - 48.0) / 22.0, 0.0, 1.0) * np.clip((sat - 28.0) / 40.0, 0.0, 1.0)
        hue = hue - green_mask * 3.5
        hsv[:, :, 0] = np.mod(hue, 180.0)
        hsv[:, :, 1] = np.clip(sat * (1.07 * (1.0 - skin_soft) + 1.02 * skin_soft), 0, 255)
        hsv[:, :, 2] = np.clip(val * 1.01, 0, 255)
        cel_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # 6. Dual-weight warm espresso-black Hanna-Barbera xerography ink
        fg_gray = cv2.cvtColor(cel_flat, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        g1 = cv2.GaussianBlur(fg_gray, (0, 0), 0.85)
        g2 = cv2.GaussianBlur(fg_gray, (0, 0), 1.45)
        dog = (1.0 + 16.0) * g1 - 16.0 * g2
        xdog = np.where(dog >= 0.032, 0.0, 1.0 - (1.0 + np.tanh(13.0 * (dog - 0.032)))).astype(np.float32)
        xdog = np.clip(xdog, 0.0, 1.0)

        gx = cv2.Scharr(fg_gray, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(fg_gray, cv2.CV_32F, 0, 1)
        gmag_l = np.sqrt(gx * gx + gy * gy)

        lab_fl = cv2.cvtColor(cel_flat, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
        gmag_c = (
            np.sqrt(
                cv2.Scharr(lab_fl[:, :, 1], cv2.CV_32F, 1, 0) ** 2
                + cv2.Scharr(lab_fl[:, :, 1], cv2.CV_32F, 0, 1) ** 2
                + cv2.Scharr(lab_fl[:, :, 2], cv2.CV_32F, 1, 0) ** 2
                + cv2.Scharr(lab_fl[:, :, 2], cv2.CV_32F, 0, 1) ** 2
            )
            * 1.45
        )
        grad_gate = np.clip((np.maximum(gmag_l, gmag_c) - 0.34) / 0.48, 0.0, 1.0)
        comb = np.clip(xdog * 0.48 + grad_gate * 0.72, 0.0, 1.0)

        strong = (comb > 0.62).astype(np.uint8)
        weak = (comb > 0.38).astype(np.uint8)
        recon = cv2.bitwise_and(cv2.dilate(strong, self._k3, iterations=1), weak)

        num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(recon, connectivity=8)
        clean_outer = np.zeros_like(recon)
        for lbl in range(1, num_l):
            if stats[lbl, cv2.CC_STAT_AREA] >= 30:
                clean_outer[lbls == lbl] = 255

        outer_soft = cv2.GaussianBlur(clean_outer.astype(np.float32) / 255.0, (3, 3), 0.55)
        outer_ink = outer_soft * comb * fg_focus * (1.0 - skin_inner * 0.85)

        # Delicate crisp facial ink ONLY on dark high-contrast eyes/brows/glasses/mouth
        sg = cv2.cvtColor(src_sm, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        fg1 = cv2.GaussianBlur(sg, (0, 0), 0.75)
        fg2 = cv2.GaussianBlur(sg, (0, 0), 1.35)
        dark_ridge = np.clip((fg2 - fg1 - 0.025) * 14.0, 0.0, 1.0)
        fgrad = np.clip(
            (np.sqrt(cv2.Scharr(sg, cv2.CV_32F, 1, 0) ** 2 + cv2.Scharr(sg, cv2.CV_32F, 0, 1) ** 2) - 0.38) / 0.45,
            0.0,
            1.0,
        )
        face_bin = ((dark_ridge * 0.65 + fgrad * 0.55) > 0.58).astype(np.uint8)
        nf, fl, fs, _ = cv2.connectedComponentsWithStats(face_bin, connectivity=8)
        clean_face = np.zeros_like(face_bin)
        for lbl in range(1, nf):
            if fs[lbl, cv2.CC_STAT_AREA] >= 12:
                clean_face[fl == lbl] = 255
        face_ink = cv2.GaussianBlur(clean_face.astype(np.float32) / 255.0, (3, 3), 0.45) * skin_inner

        outer_w = float(np.clip(line_weight, 0.2, 0.85))
        face_w = outer_w * 0.62
        ink_alpha = np.clip(outer_ink * outer_w + face_ink * face_w, 0.0, 0.82)[:, :, None]
        ink_color = np.array([20.0, 22.0, 34.0], dtype=np.float32).reshape((1, 1, 3))
        out = cel_bgr.astype(np.float32) * (1.0 - ink_alpha) + ink_color * ink_alpha
        return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Tier 2 Engine: High-Craft Deterministic 2D Cel-Animation Pipeline (Zero-Model)
# ---------------------------------------------------------------------------
def _build_scene_locked_cel_lut(levels: int = 4, steepness: float = 11.0) -> np.ndarray:
    """Build globally locked smooth sigmoid-stepped tonal LUT for 0% flicker cel-shading."""
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    # 4 smooth cel bands: deep shadow, core shadow, clean midtone, specular highlight
    centers = np.linspace(0.18, 0.84, levels - 1)
    y = np.zeros_like(x)
    step_h = 1.0 / levels
    for c in centers:
        y += step_h / (1.0 + np.exp(-steepness * (x - c)))
    # Blend soft-stepped cel banding with gentle continuous ramp so faces never posterize harshly
    y_norm = (y - y.min()) / max(1e-6, y.max() - y.min())
    blended = 0.62 * y_norm + 0.38 * x
    # Lift shadows slightly and crisp highlights
    blended = np.clip(0.04 + 0.94 * blended, 0.0, 1.0)
    return np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8)


class DeterministicCel2DStylizer:
    """Tier 2 multi-scale edge-preserving cel-shading + XDoG ink engine."""

    def __init__(self) -> None:
        self.cel_lut = _build_scene_locked_cel_lut(levels=4, steepness=10.5)

    def stylize_frame(self, bgr: np.ndarray, *, line_weight: float = 0.42) -> np.ndarray:
        # 1. Multi-scale edge-preserving surface flattening
        flat = cv2.edgePreservingFilter(bgr, flags=cv2.RECURS_FILTER, sigma_s=45, sigma_r=0.35)
        flat = cv2.bilateralFilter(flat, d=7, sigmaColor=38, sigmaSpace=38)

        # 2. Scene-locked CIE Lab cel-shading quantization & cartoon color grading
        lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.LUT(lab[:, :, 0], self.cel_lut)
        lab_f = lab.astype(np.float32)
        l_norm = lab_f[:, :, 0] / 255.0
        mid_w = np.clip(1.0 - np.abs(l_norm - 0.52) * 1.5, 0.25, 1.0)
        lab_f[:, :, 1] = np.clip(128.0 + (lab_f[:, :, 1] - 128.0) * (1.0 + 0.22 * mid_w), 0, 255)
        lab_f[:, :, 2] = np.clip(128.0 + (lab_f[:, :, 2] - 128.0) * (1.0 + 0.20 * mid_w) + (l_norm - 0.45) * 4.5, 0, 255)
        cel_bgr = cv2.cvtColor(lab_f.astype(np.uint8), cv2.COLOR_LAB2BGR)

        # 3. Coherent XDoG + Scharr ink lineart
        ink = extract_coherent_ink_mask(bgr, min_component_area=20)
        return composite_ink_lineart(cel_bgr, ink, line_weight=line_weight)


# ---------------------------------------------------------------------------
# Dense Optical-Flow Temporal Stabilization & Bidirectional Keyframe Synthesis
# ---------------------------------------------------------------------------
def _warp_with_flow(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp `img` using backward optical flow `flow` (target pixel -> source offset)."""
    h, w = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[:, :, 0]
    map_y = grid_y + flow[:, :, 1]
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _compute_occlusion_confidence(
    src_curr: np.ndarray,
    src_other: np.ndarray,
    flow_curr_to_other: np.ndarray,
    flow_other_to_curr: np.ndarray,
) -> np.ndarray:
    """Build [0..1] non-occlusion mask combining forward-backward flow consistency + photometric error."""
    warped_back = _warp_with_flow(flow_other_to_curr, flow_curr_to_other)
    fb_err = np.linalg.norm(flow_curr_to_other + warped_back, axis=2)
    flow_mag = np.linalg.norm(flow_curr_to_other, axis=2)
    fb_thresh = 1.2 + 0.05 * flow_mag
    fb_conf = np.exp(-np.maximum(0.0, fb_err - fb_thresh) * 0.85)

    warped_src = _warp_with_flow(src_other, flow_curr_to_other)
    photo_err = np.mean(np.abs(src_curr.astype(np.float32) - warped_src.astype(np.float32)), axis=2)
    photo_conf = np.exp(-np.maximum(0.0, photo_err - 7.5) * 0.14)

    conf = np.clip(fb_conf * photo_conf, 0.0, 1.0).astype(np.float32)
    return cv2.GaussianBlur(conf, (5, 5), 0)


def stylize_sequence_temporally(
    frames: list[np.ndarray],
    stylizer: Any,
    *,
    line_weight: float = 0.22,
    temporal_strength: float = 0.32,
    keyframe_stride: int = 2,
    preserve_static_footer_y: int | None = None,
    log_prefix: str = "",
) -> list[np.ndarray]:
    """Stylize a frame sequence with shot-cut resets, bidirectional DIS optical flow, and anti-flicker blending."""
    n = len(frames)
    if n == 0:
        return []

    cuts, mads = detect_shot_cuts_and_motion(frames)
    logger.info("%sDetected %d shot cut boundary(ies) across %d frames.", log_prefix, len(cuts), n)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    # Decide which frames receive direct stylizer inference:
    # Always stylize shot cuts, frames adjacent to shot cuts, last frame, high-motion peaks, and every `stride` frame
    stride = max(1, int(keyframe_stride))
    key_indices: set[int] = {0, n - 1}
    for i in range(n):
        if i % stride == 0 or i in cuts or (i + 1) in cuts or mads[i] > 11.5:
            key_indices.add(i)

    sorted_keys = sorted(key_indices)
    logger.info(
        "%sRunning stylizer on %d/%d keyframes (stride=%d) + bidirectional DIS flow synthesis...",
        log_prefix,
        len(sorted_keys),
        n,
        stride,
    )

    raw_styled: dict[int, np.ndarray] = {}
    t0 = time.time()
    for pos, idx in enumerate(sorted_keys):
        raw_styled[idx] = stylizer.stylize_frame(frames[idx], line_weight=line_weight)
        if (pos + 1) % 40 == 0 or pos == len(sorted_keys) - 1:
            elapsed = time.time() - t0
            logger.info(
                "%s  Stylized keyframe %d/%d (%.2f key/s, %.1fs)",
                log_prefix,
                pos + 1,
                len(sorted_keys),
                (pos + 1) / max(0.1, elapsed),
                elapsed,
            )

    # Synthesize any intermediate non-keyframe via bidirectional DIS optical flow warping
    for i in range(n):
        if i in raw_styled:
            continue
        # Find nearest previous & next stylized keyframes within the SAME shot
        prev_k = i - 1
        while prev_k > 0 and prev_k not in raw_styled:
            prev_k -= 1
        next_k = i + 1
        while next_k < n - 1 and next_k not in raw_styled:
            next_k += 1

        # Flow from current frame `i` to `prev_k` and `next_k`
        f_to_prev = dis.calc(grays[i], grays[prev_k], None)
        f_from_prev = dis.calc(grays[prev_k], grays[i], None)
        w_prev = _warp_with_flow(raw_styled[prev_k], f_to_prev)
        c_prev = _compute_occlusion_confidence(frames[i], frames[prev_k], f_to_prev, f_from_prev)

        f_to_next = dis.calc(grays[i], grays[next_k], None)
        f_from_next = dis.calc(grays[next_k], grays[i], None)
        w_next = _warp_with_flow(raw_styled[next_k], f_to_next)
        c_next = _compute_occlusion_confidence(frames[i], frames[next_k], f_to_next, f_from_next)

        # Time-distance bias combined with occlusion confidence
        dt_prev = max(1.0, float(i - prev_k))
        dt_next = max(1.0, float(next_k - i))
        wt_prev = (c_prev / dt_prev) + 1e-4
        wt_next = (c_next / dt_next) + 1e-4
        denom = (wt_prev + wt_next)[:, :, None]
        synth = (w_prev.astype(np.float32) * wt_prev[:, :, None] + w_next.astype(np.float32) * wt_next[:, :, None]) / denom
        raw_styled[i] = np.clip(synth, 0, 255).astype(np.uint8)

    # Dense optical-flow temporal stabilization pass (anti-flicker core)
    stabilized: list[np.ndarray] = [raw_styled[0]]
    alpha_max = float(np.clip(temporal_strength, 0.0, 0.55))

    for i in range(1, n):
        cur_s = raw_styled[i]
        if i in cuts or alpha_max <= 0.0:
            stabilized.append(cur_s)
            continue

        flow_t_to_prev = dis.calc(grays[i], grays[i - 1], None)
        flow_prev_to_t = dis.calc(grays[i - 1], grays[i], None)
        warped_prev = _warp_with_flow(stabilized[i - 1], flow_t_to_prev)
        conf = _compute_occlusion_confidence(frames[i], frames[i - 1], flow_t_to_prev, flow_prev_to_t)

        # Blend warped stylized history with current stylized frame in non-occluded regions
        blend_w = (conf * alpha_max)[:, :, None]
        out_f = cur_s.astype(np.float32) * (1.0 - blend_w) + warped_prev.astype(np.float32) * blend_w
        stabilized.append(np.clip(out_f, 0, 255).astype(np.uint8))

    # Optional crisp preservation for clean white graphic footer banners (strictly on live-action frames)
    if preserve_static_footer_y is not None:
        fy = int(preserve_static_footer_y)
        h_f = frames[0].shape[0]
        if 0 < fy < h_f:
            ramp = np.linspace(0.0, 1.0, 8, dtype=np.float32)[:, None, None]
            for i in range(n):
                footer_roi = frames[i][fy + 10 :, :]
                upper_roi = frames[i][120:600, :]
                if float(footer_roi.mean()) > 215.0 and float(upper_roi.mean()) < 215.0:
                    blended = stabilized[i].copy()
                    s_foot = frames[i][fy:, :].astype(np.float32)
                    c_foot = stabilized[i][fy:, :].astype(np.float32)
                    mix = c_foot * 0.35 + s_foot * 0.65
                    mix[:8] = c_foot[:8] * (1.0 - ramp) + mix[:8] * ramp
                    blended[fy:, :] = np.clip(mix, 0, 255).astype(np.uint8)
                    stabilized[i] = blended

    return stabilized


# ---------------------------------------------------------------------------
# Encoding, QA Artifacts & Final Master Verification
# ---------------------------------------------------------------------------
def write_video_frames(
    frames: list[np.ndarray],
    output_video_path: Path,
    *,
    fps: float,
    crf: int = 15,
    preset: str = "fast",
) -> Path:
    """Pipe BGR frames directly into FFmpeg H.264 MP4."""
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
        "-i", "pipe:0",
        "-c:v", "libx264", "-profile:v", "high",
        "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p",
        str(output_video_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg pipe encode failed:\n{err}")
    return output_video_path


def finalize_master_with_audio(
    raw_cartoon_video: Path,
    original_audio_source: Path,
    final_output: Path,
    *,
    use_deflicker: bool = True,
) -> MediaInfo:
    """Apply subtle finishing deflicker + edge polish, mux exact original audio, and encode master."""
    final_output.parent.mkdir(parents=True, exist_ok=True)
    vf_parts = []
    if use_deflicker:
        vf_parts.append("deflicker=mode=pm:size=5")
    vf_parts.append("unsharp=3:3:0.30:3:3:0.0")
    vf_parts.append("format=yuv420p")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(raw_cartoon_video),
        "-i", str(original_audio_source),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264", "-profile:v", "high",
        "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(final_output),
    ]
    run_cmd(cmd)
    return probe_media(final_output)


def build_qa_artifacts(
    orig_frames: list[np.ndarray],
    cart_frames: list[np.ndarray],
    qa_dir: Path,
    *,
    fps: float = 30.0,
    start_offset: int = 0,
) -> tuple[Path, Path]:
    """Generate qa_side_by_side.png (6 pairs) and qa_consecutive_frames.png (4 consecutive crops)."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    n = min(len(orig_frames), len(cart_frames))
    sample_positions = [int(round(k * (n - 1) / 5.0)) for k in range(6)]

    # 1. Side-by-side 6-panel comparison grid (2 cols x 3 rows of [Orig | Cartoon] pairs)
    pair_tiles = []
    for pos in sample_positions:
        o = orig_frames[pos].copy()
        c = cart_frames[pos].copy()
        ts = (start_offset + pos) / fps
        cv2.rectangle(o, (6, 6), (220, 38), (0, 0, 0), -1)
        cv2.putText(o, f"ORIG {ts:05.2f}s", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(c, (6, 6), (255, 38), (0, 0, 0), -1)
        cv2.putText(c, f"CARTOON {ts:05.2f}s", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        pair = np.hstack([
            cv2.resize(o, (240, 426), interpolation=cv2.INTER_AREA),
            cv2.resize(c, (240, 426), interpolation=cv2.INTER_AREA),
        ])
        pair_tiles.append(pair)

    grid_sbs = np.vstack([
        np.hstack([pair_tiles[0], pair_tiles[1]]),
        np.hstack([pair_tiles[2], pair_tiles[3]]),
        np.hstack([pair_tiles[4], pair_tiles[5]]),
    ])
    sbs_path = qa_dir / "qa_side_by_side.png"
    cv2.imwrite(str(sbs_path), grid_sbs)

    # 2. 4 consecutive cartoon frames cropped tightly on central subject/face region
    mid = max(0, min(n - 4, n // 2))
    h, w = cart_frames[0].shape[:2]
    y0, y1 = int(h * 0.16), int(h * 0.62)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    consec_tiles = []
    for k in range(4):
        crop = cart_frames[mid + k][y0:y1, x0:x1].copy()
        cv2.rectangle(crop, (6, 6), (170, 36), (0, 0, 0), -1)
        cv2.putText(crop, f"t+{k} (f={start_offset + mid + k})", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        consec_tiles.append(crop)

    consec_path = qa_dir / "qa_consecutive_frames.png"
    cv2.imwrite(str(consec_path), np.hstack(consec_tiles))
    return sbs_path, consec_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cinema-grade temporally coherent 2D cartoon animation pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", required=True, type=str, help="Input video file path.")
    parser.add_argument("-o", "--output", required=True, type=str, help="Final cartoon MP4 output path.")
    parser.add_argument(
        "--style-preset",
        choices=["hayao", "shinkai", "hanna_barbera", "cel2d"],
        default="hayao",
        help="Stylization engine preset (hayao/shinkai/hanna_barbera = Tier 1 ONNX; cel2d = Tier 2 deterministic).",
    )
    parser.add_argument(
        "--line-weight",
        type=float,
        default=None,
        help="Ink lineart overlay strength (0.0-0.85; defaults per preset: hayao/shinkai=0.14, hanna_barbera=0.72, cel2d=0.42).",
    )
    parser.add_argument(
        "--temporal-strength",
        type=float,
        default=0.32,
        help="Optical-flow temporal stabilization blend alpha (0.0-0.55).",
    )
    parser.add_argument(
        "--infer-scale",
        type=float,
        default=0.80,
        help="Relative neural inference resolution scale for Tier 1 ONNX (0.65-1.0).",
    )
    parser.add_argument(
        "--keyframe-stride",
        type=int,
        default=2,
        help="Neural keyframe interval (1 = every frame, 2 = 15Hz keyframes + bidirectional DIS flow).",
    )
    parser.add_argument(
        "--preserve-footer-y",
        type=int,
        default=None,
        help="Optional Y coordinate below which clean bright graphic footers preserve crisp text.",
    )
    parser.add_argument("--normalized-cache", type=str, default=None, help="Reuse existing normalized CFR intermediate.")
    parser.add_argument("--start-frame", type=int, default=0, help="Inclusive start frame index (for preview/chunking).")
    parser.add_argument("--end-frame", type=int, default=-1, help="Exclusive end frame index (-1 = all).")
    parser.add_argument("--chunk-out", type=str, default=None, help="Write raw stylized video chunk only (skip final mux).")
    parser.add_argument("--qa-dir", type=str, default=None, help="If set, export qa_side_by_side.png & qa_consecutive_frames.png.")
    parser.add_argument("--cleanup-work", action="store_true", help="Remove temporary files created during run.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose debug logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    setup_logging(verbose=args.verbose)

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        logger.error("Input video not found: %s", input_path)
        return 1

    t_start = time.time()

    # Step 1: Normalize source to CFR + gentle deblocking (or reuse cache)
    if args.normalized_cache and Path(args.normalized_cache).exists():
        norm_path = Path(args.normalized_cache)
        norm_info = probe_media(norm_path)
        logger.info("Reusing normalized intermediate '%s' (%.3ffps, %.3fs).", norm_path, norm_info.fps, norm_info.duration)
    else:
        norm_path = Path(args.normalized_cache) if args.normalized_cache else (WORK_DIR / "source_normalized.mp4")
        norm_path, norm_info = normalize_source_video(input_path, norm_path)

    # Step 2: Initialize selected Tier 1 or Tier 2 stylizer
    default_line_weights = {
        "hayao": 0.14,
        "shinkai": 0.14,
        "hanna_barbera": 0.72,
        "cel2d": 0.42,
    }
    line_weight = default_line_weights[args.style_preset] if args.line_weight is None else float(args.line_weight)

    if args.style_preset == "hanna_barbera" and ONNX_MODELS["hayao"].exists():
        stylizer: Any = HannaBarberaStylizer(infer_scale=args.infer_scale)
        tier_label = "Tier 1 (Hanna-Barbera 1960s Cel-Gouache + AnimeGANv3 ONNX)"
    elif args.style_preset in ONNX_MODELS and ONNX_MODELS[args.style_preset].exists():
        stylizer = AnimeGANv3Stylizer(preset=args.style_preset, infer_scale=args.infer_scale)
        tier_label = f"Tier 1 (AnimeGANv3-{args.style_preset} ONNX)"
    else:
        stylizer = DeterministicCel2DStylizer()
        tier_label = "Tier 2 (Deterministic 2D Cel-Animation)"
        args.keyframe_stride = 1

    # Step 3: Load requested frame slice and stylize with optical-flow temporal coherence
    frames = load_frames_range(norm_path, start_idx=args.start_frame, end_idx=args.end_frame)
    logger.info("Loaded %d frame(s) [%d..%d) using %s.", len(frames), args.start_frame, args.start_frame + len(frames), tier_label)

    styled_frames = stylize_sequence_temporally(
        frames,
        stylizer,
        line_weight=line_weight,
        temporal_strength=args.temporal_strength,
        keyframe_stride=args.keyframe_stride,
        preserve_static_footer_y=args.preserve_footer_y,
    )

    # Step 4: Export QA artifacts if requested
    if args.qa_dir:
        sbs_p, consec_p = build_qa_artifacts(
            frames,
            styled_frames,
            Path(args.qa_dir),
            fps=norm_info.fps or 30.0,
            start_offset=args.start_frame,
        )
        logger.info("QA artifacts written: '%s', '%s'", sbs_p, consec_p)

    # Step 5: Write chunk OR full finalized master with exact synchronized original audio
    if args.chunk_out:
        out_chunk = Path(args.chunk_out)
        write_video_frames(styled_frames, out_chunk, fps=norm_info.fps or 30.0, crf=14, preset="fast")
        logger.info("Chunk '%s' completed in %.1fs.", out_chunk, time.time() - t_start)
        return 0

    raw_styled_mp4 = WORK_DIR / f"{output_path.stem}_raw_styled.mp4"
    write_video_frames(styled_frames, raw_styled_mp4, fps=norm_info.fps or 30.0, crf=14, preset="fast")

    # If rendering a preview slice, slice audio to match exact preview timestamps!
    if args.start_frame > 0 or args.end_frame > 0:
        start_sec = args.start_frame / (norm_info.fps or 30.0)
        dur_sec = len(styled_frames) / (norm_info.fps or 30.0)
        audio_slice = WORK_DIR / f"{output_path.stem}_audio_slice.m4a"
        run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-ss", f"{start_sec:.6f}", "-t", f"{dur_sec:.6f}",
            "-i", str(input_path),
            "-vn", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            str(audio_slice),
        ])
        out_info = finalize_master_with_audio(raw_styled_mp4, audio_slice, output_path)
        audio_slice.unlink(missing_ok=True)
    else:
        out_info = finalize_master_with_audio(raw_styled_mp4, input_path, output_path)

    if args.cleanup_work:
        raw_styled_mp4.unlink(missing_ok=True)

    summary = {
        "status": "ok",
        "engine": tier_label,
        "input": str(input_path),
        "output": str(output_path),
        "elapsed_sec": round(time.time() - t_start, 2),
        "output_probe": out_info.to_dict(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
