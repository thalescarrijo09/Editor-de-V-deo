#!/usr/bin/env python3
"""Precision TikTok watermark remover with automatic 2-position tracking,
tight glyph-masked hybrid inpainting (Telea + Navier-Stokes), pure-black credits fill,
and shot-cut-aware optical-flow temporal stabilization inside the masked ROI.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


def expand_glyph_mask(m_bin: np.ndarray, *, radius_top: int = 4, radius_bot: int = 3, split_y: int | None = None) -> np.ndarray:
    """Tightly expand glyph strokes to cover drop shadow and H.264 4:2:0 chroma halo."""
    h, w = m_bin.shape[:2]
    k_top = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius_top * 2 + 1, radius_top * 2 + 1))
    k_bot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius_bot * 2 + 1, radius_bot * 2 + 1))

    if split_y is not None and 0 < split_y < h:
        out = np.zeros_like(m_bin)
        out[:split_y] = cv2.dilate(m_bin[:split_y], k_top, iterations=1)
        out[split_y:] = cv2.dilate(m_bin[split_y:], k_bot, iterations=1)
    else:
        out = cv2.dilate(m_bin, k_top, iterations=1)

    # Cover subtle (+2, +2) drop shadow
    M_sh = np.float32([[1, 0, 2], [0, 1, 2]])
    out = cv2.bitwise_or(out, cv2.warpAffine(out, M_sh, (w, h)))
    # Close tiny interior glyph holes ('o', 'a', 'e', '@') to prevent bright leftover islands
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, k_close)


def extract_templates_and_masks(norm_video: Path) -> dict[str, object]:
    """Extract exact pixel-locked Pos A (left-aligned) & Pos B (right-aligned) glyph masks from pure-black end frame."""
    cap = cv2.VideoCapture(str(norm_video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_vid = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 35))
    ok, f_end = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read reference pure-black frame near end of video.")

    bx0, by0, bw, bh = 396, 709, 170, 80
    gray_b = cv2.cvtColor(f_end[by0 : by0 + bh, bx0 : bx0 + bw], cv2.COLOR_BGR2GRAY)
    raw_b = (gray_b > 12).astype(np.uint8) * 255

    split_r = 50
    top_bin = raw_b[:split_r, 32:164]  # 50 x 132 ('♪ TikTok')
    bot_bin = raw_b[split_r:, 4:166]   # 30 x 162 ('@virahomeporra')

    # Full-frame Pos B mask (right-aligned)
    raw_full_b = np.zeros((h_vid, w_vid), dtype=np.uint8)
    raw_full_b[by0 : by0 + bh, bx0 : bx0 + bw] = raw_b
    mask_b = expand_glyph_mask(raw_full_b, radius_top=4, radius_bot=3, split_y=by0 + split_r)

    # Full-frame Pos A mask (left-aligned: top at (19, 466), bot at (15, 515))
    raw_full_a = np.zeros((h_vid, w_vid), dtype=np.uint8)
    raw_full_a[466 : 466 + 50, 19 : 19 + 132] = top_bin
    raw_full_a[515 : 515 + 30, 15 : 15 + 162] = bot_bin
    mask_a = expand_glyph_mask(raw_full_a, radius_top=4, radius_bot=3, split_y=515)

    # Templates for automatic per-frame Pos A vs Pos B detection
    tmpl_a = gray_b[:split_r, 32:164].copy()
    tmpl_b = gray_b.copy()

    return {
        "width": w_vid,
        "height": h_vid,
        "total_frames": total,
        "mask_a": mask_a,
        "mask_b": mask_b,
        "box_a": (0, 448, 212, 566),
        "box_b": (376, 690, w_vid, 808),
        "tmpl_top": tmpl_a,
        "tmpl_b": tmpl_b,
    }


def _warp_roi(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[:, :, 0], gy + flow[:, :, 1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def remove_watermark_video(input_path: Path, output_path: Path, work_dir: Path, qa_grid_path: Path | None = None) -> dict[str, object]:
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Normalize VFR WhatsApp video to exact CFR 30fps lossless-like intermediate (guarantees zero A/V drift!)
    norm_cfr = work_dir / "wm_norm_cfr.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(input_path),
        "-vf", "fps=30,format=yuv420p",
        "-fps_mode", "cfr",
        "-c:v", "libx264", "-crf", "13", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-an",
        str(norm_cfr),
    ], check=True)

    meta = extract_templates_and_masks(norm_cfr)
    w_vid: int = meta["width"]          # type: ignore[assignment]
    h_vid: int = meta["height"]         # type: ignore[assignment]
    total_frames: int = meta["total_frames"]  # type: ignore[assignment]
    mask_a: np.ndarray = meta["mask_a"]       # type: ignore[assignment]
    mask_b: np.ndarray = meta["mask_b"]       # type: ignore[assignment]
    box_a: tuple[int, int, int, int] = meta["box_a"]  # type: ignore[assignment]
    box_b: tuple[int, int, int, int] = meta["box_b"]  # type: ignore[assignment]
    tmpl_top: np.ndarray = meta["tmpl_top"]   # type: ignore[assignment]

    # Precompute feathered soft masks & surrounding rings for Pos A and Pos B
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    roi_cache = {}
    for key, mf, box in [("A", mask_a, box_a), ("B", mask_b, box_b)]:
        x0, y0, x1, y1 = box
        m = mf[y0:y1, x0:x1]
        ring = cv2.dilate(m, k_ring) - m
        m_soft = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (3, 3), 0.7)[:, :, None]
        roi_cache[key] = (box, m, ring, m_soft)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    # Stream directly to final H.264 + exact copied original AAC audio!
    ff_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{w_vid}x{h_vid}", "-r", "30",
        "-i", "pipe:0",
        "-i", str(input_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-profile:v", "high",
        "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    cap = cv2.VideoCapture(str(norm_cfr))
    prev_clean_roi: dict[str, np.ndarray | None] = {"A": None, "B": None}
    prev_gray_roi: dict[str, np.ndarray | None] = {"A": None, "B": None}
    counts = {"A": 0, "B": 0}
    qa_samples: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
    qa_indices = {15, 148, 155, 525, 1545, 2055, 2565, max(0, total_frames - 35)}

    # Track exact switch frame dynamically (starts at Pos A, permanently switches to Pos B once score_B >> score_A)
    active_pos = "A"
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Detect Pos A -> Pos B transition cleanly in frames 120..180 (once switched, stays on B)
        if active_pos == "A" and 130 <= idx <= 185:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Check exact known top-logo slot for A (19, 466) vs B (428, 709)
            sc_a = float(cv2.matchTemplate(g[464:518, 17:153], tmpl_top, cv2.TM_CCOEFF_NORMED).max())
            sc_b = float(cv2.matchTemplate(g[707:761, 426:562], tmpl_top, cv2.TM_CCOEFF_NORMED).max())
            if sc_b > 0.50 and sc_b > sc_a + 0.15:
                active_pos = "B"
                print(f"Detected exact Pos A -> Pos B switch at CFR frame {idx} ({idx/30.0:.2f}s) [sc_a={sc_a:.2f}, sc_b={sc_b:.2f}]")

        counts[active_pos] += 1
        (x0, y0, x1, y1), m, ring, m_soft = roi_cache[active_pos]
        roi = frame[y0:y1, x0:x1]
        ring_px = roi[ring > 0]

        if len(ring_px) > 0 and float(ring_px.mean()) < 10.0 and float(ring_px.std()) < 6.0:
            # Pure-black credits card: exact median black fill
            clean_r = roi.copy()
            clean_r[m > 0] = np.median(ring_px, axis=0).astype(np.uint8)
            prev_clean_roi[active_pos] = None
            prev_gray_roi[active_pos] = None
        else:
            inp_t = cv2.inpaint(roi, m, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
            inp_n = cv2.inpaint(roi, m, inpaintRadius=4, flags=cv2.INPAINT_NS)
            inp = cv2.addWeighted(inp_t, 0.55, inp_n, 0.45, 0)
            clean_r = np.clip(roi.astype(np.float32) * (1.0 - m_soft) + inp.astype(np.float32) * m_soft, 0, 255).astype(np.uint8)

            # Shot-cut-aware local optical-flow temporal stabilization ONLY inside glyph mask (prevents shimmer!)
            cur_g = cv2.cvtColor(clean_r, cv2.COLOR_BGR2GRAY)
            pg = prev_gray_roi[active_pos]
            pc = prev_clean_roi[active_pos]
            if pg is not None and pc is not None:
                mad = float(np.mean(np.abs(cur_g.astype(np.float32) - pg.astype(np.float32))))
                if mad < 14.0:
                    flow = dis.calc(cur_g, pg, None)
                    warped_prev = _warp_roi(pc, flow)
                    # Blend 35% temporally warped history strictly inside the inpainted glyph strokes
                    t_alpha = m_soft * 0.35
                    clean_r = np.clip(clean_r.astype(np.float32) * (1.0 - t_alpha) + warped_prev.astype(np.float32) * t_alpha, 0, 255).astype(np.uint8)
            prev_clean_roi[active_pos] = clean_r
            prev_gray_roi[active_pos] = cur_g

        out_frame = frame.copy()
        out_frame[y0:y1, x0:x1] = clean_r
        proc.stdin.write(out_frame.tobytes())

        if idx in qa_indices:
            qa_samples[idx] = (frame.copy(), out_frame.copy(), active_pos)
        idx += 1

    cap.release()
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg encode failed:\n{err}")

    if qa_grid_path and qa_samples:
        tiles = []
        for k_idx in sorted(qa_samples.keys()):
            _, after, pos_tag = qa_samples[k_idx]
            im = cv2.resize(after, (288, 512), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (4, 4), (210, 32), (0, 0, 0), -1)
            cv2.putText(im, f"f={k_idx} ({k_idx/30.0:.1f}s) [{pos_tag}]", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 160), 1, cv2.LINE_AA)
            tiles.append(im)
        while len(tiles) < 8:
            tiles.append(np.zeros((512, 288, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
        cv2.imwrite(str(qa_grid_path), grid)

    return {
        "frames_processed": idx,
        "pos_a_frames": counts["A"],
        "pos_b_frames": counts["B"],
        "elapsed_sec": round(time.time() - t0, 2),
        "output": str(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove TikTok watermark cleanly with glyph-masked temporal inpainting.")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--qa-grid", default="work/wm_final_qa.png")
    args = parser.parse_args()
    res = remove_watermark_video(Path(args.input), Path(args.output), Path("work"), Path(args.qa_grid))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
