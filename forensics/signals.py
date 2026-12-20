"""Classical image forensic signals: ELA, 2D FFT spectrum, SRM noise residuals, chroma & sharpness."""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.stats import kurtosis, skew

# Classic SRM-inspired high-pass residual kernels
_KERNEL_H1 = np.array(
    [[0, 0, 0], [-1, 2, -1], [0, 0, 0]], dtype=np.float32
) / 2.0
_KERNEL_V1 = np.array(
    [[0, -1, 0], [0, 2, 0], [0, -1, 0]], dtype=np.float32
) / 2.0
_KERNEL_LAP3 = np.array(
    [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32
) / 8.0
_KERNEL_EDGE5 = np.array(
    [
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ],
    dtype=np.float32,
) / 12.0


def _safe_stats(arr: np.ndarray) -> Tuple[float, float, float, float, float]:
    flat = arr.reshape(-1).astype(np.float32)
    if flat.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    m = float(np.mean(flat))
    s = float(np.std(flat))
    p90 = float(np.percentile(flat, 90))
    p99 = float(np.percentile(flat, 99))
    mx = float(np.max(flat))
    return m, s, p90, p99, mx


def _safe_skew_kurt(arr: np.ndarray) -> Tuple[float, float]:
    flat = arr.reshape(-1).astype(np.float64)
    if flat.size < 16 or np.std(flat) < 1e-8:
        return 0.0, 0.0
    sk = float(skew(flat))
    ku = float(kurtosis(flat, fisher=True))
    return float(np.clip(sk, -15.0, 15.0)), float(np.clip(ku, -15.0, 50.0))


def _compute_ela_map(bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return np.zeros(bgr.shape[:2], dtype=np.float32)
    recomp = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if recomp is None or recomp.shape != bgr.shape:
        return np.zeros(bgr.shape[:2], dtype=np.float32)
    diff = np.abs(bgr.astype(np.float32) - recomp.astype(np.float32))
    # Mean absolute error across BGR channels
    return np.mean(diff, axis=2)


def _compute_fft_radial_profile(gray: np.ndarray, num_bands: int = 16) -> Tuple[np.ndarray, float, float, float]:
    g = gray.astype(np.float32) - float(np.mean(gray))
    h, w = g.shape
    # Apply Hann window to reduce edge leakage
    win_y = np.hanning(h).astype(np.float32)
    win_x = np.hanning(w).astype(np.float32)
    windowed = g * np.outer(win_y, win_x)
    fft_shift = np.fft.fftshift(np.fft.fft2(windowed))
    mag = np.log1p(np.abs(fft_shift)).astype(np.float32)

    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = max(1.0, min(cy, cx))
    norm_r = rr / max_r

    bands = np.zeros(num_bands, dtype=np.float32)
    edges = np.linspace(0.0, 1.0, num_bands + 1)
    for i in range(num_bands):
        mask = (norm_r >= edges[i]) & (norm_r < edges[i + 1])
        if np.any(mask):
            bands[i] = float(np.mean(mag[mask]))
    # Normalize radial profile to reduce global exposure bias
    b_mean = float(np.mean(bands))
    b_std = float(np.std(bands)) + 1e-6
    bands_norm = (bands - b_mean) / b_std

    low_e = float(np.mean(bands[:4])) + 1e-6
    mid_e = float(np.mean(bands[4:10]))
    high_e = float(np.mean(bands[10:]))
    high_to_low = float(high_e / low_e)
    mid_to_low = float(mid_e / low_e)

    # Log-linear spectral slope
    xs = np.arange(1, num_bands + 1, dtype=np.float32)
    slope = float(np.polyfit(np.log(xs), bands, 1)[0])
    return bands_norm, high_to_low, mid_to_low, slope


def _region_ratio(map_2d: np.ndarray, face_box: Optional[Tuple[int, int, int, int]]) -> float:
    if face_box is None:
        return 1.0
    h, w = map_2d.shape[:2]
    x, y, bw, bh = face_box
    x1 = max(0, min(w - 1, int(x)))
    y1 = max(0, min(h - 1, int(y)))
    x2 = max(x1 + 1, min(w, int(x + bw)))
    y2 = max(y1 + 1, min(h, int(y + bh)))
    mask = np.zeros((h, w), dtype=bool)
    mask[y1:y2, x1:x2] = True
    fg = map_2d[mask]
    bg = map_2d[~mask]
    if fg.size < 16 or bg.size < 16:
        return 1.0
    ratio = float((np.mean(fg) + 1e-4) / (np.mean(bg) + 1e-4))
    return float(np.clip(ratio, 0.05, 20.0))


def _make_annotated_image(bgr: np.ndarray, face_box: Optional[Tuple[int, int, int, int]], context_box: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 220)))
    if face_box is not None:
        if context_box is not None:
            cx, cy, cw, ch = context_box
            cv2.rectangle(canvas, (cx, cy), (cx + cw, cy + ch), (250, 139, 167), max(1, thickness - 1))
        x, y, bw, bh = face_box
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (106, 243, 197), thickness)
        label = "FACE ROI + CONTEXT"
        font_scale = max(0.45, min(0.8, w / 900.0))
        cv2.rectangle(canvas, (x, max(0, y - 24)), (min(w, x + 190), y), (20, 22, 26), -1)
        cv2.putText(canvas, label, (x + 6, max(16, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (106, 243, 197), max(1, thickness - 1), cv2.LINE_AA)
    else:
        pad = max(8, int(min(h, w) * 0.03))
        cv2.rectangle(canvas, (pad, pad), (w - pad, h - pad), (250, 139, 167), thickness)
        font_scale = max(0.5, min(0.9, w / 800.0))
        cv2.rectangle(canvas, (pad, pad), (min(w - pad, pad + 210), pad + 28), (20, 22, 26), -1)
        cv2.putText(canvas, "FULL-IMAGE SCAN MODE", (pad + 8, pad + 20), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (250, 139, 167), max(1, thickness - 1), cv2.LINE_AA)
    return canvas


def _colorize_map(arr: np.ndarray, colormap: int, clip_percentile: float = 99.0) -> np.ndarray:
    a = arr.astype(np.float32)
    hi = float(np.percentile(a, clip_percentile))
    if hi < 1e-6:
        hi = 1.0
    norm = np.clip(a / hi, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    return cv2.applyColorMap(u8, colormap)


FORENSIC_FEATURE_DIM = 68


def extract_forensic_features(
    bgr_image: np.ndarray,
    face_box: Optional[Tuple[int, int, int, int]] = None,
    context_box: Optional[Tuple[int, int, int, int]] = None,
    return_visuals: bool = False,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, np.ndarray]]:
    """
    Extract 68-dim classical forensic feature vector (ELA + FFT + SRM noise + chroma + sharpness).
    Works at a standardized 224x224 analysis scale for speed and resolution consistency.
    """
    # Standardize to 224x224 for fast, consistent feature statistics
    orig_h, orig_w = bgr_image.shape[:2]
    if (orig_w, orig_h) != (224, 224):
        interp = cv2.INTER_AREA if max(orig_w, orig_h) > 224 else cv2.INTER_CUBIC
        work_bgr = cv2.resize(bgr_image, (224, 224), interpolation=interp)
        scaled_box = None
        if face_box is not None:
            sx, sy = 224.0 / max(1, orig_w), 224.0 / max(1, orig_h)
            scaled_box = (
                int(round(face_box[0] * sx)),
                int(round(face_box[1] * sy)),
                max(4, int(round(face_box[2] * sx))),
                max(4, int(round(face_box[3] * sy))),
            )
    else:
        work_bgr = bgr_image
        scaled_box = face_box

    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    feats = []

    # 1. ELA at Q=90 and Q=75 (2 * 6 + 2 ratios = 14 dims)
    ela90 = _compute_ela_map(work_bgr, 90)
    ela75 = _compute_ela_map(work_bgr, 75)
    ela90_stats = _safe_stats(ela90)
    ela90_sk, _ = _safe_skew_kurt(ela90)
    ela75_stats = _safe_stats(ela75)
    ela75_sk, _ = _safe_skew_kurt(ela75)
    ela_ratio = _region_ratio(ela90, scaled_box)
    ela_q_ratio = float((ela75_stats[0] + 1e-4) / (ela90_stats[0] + 1e-4))
    feats.extend([*ela90_stats, ela90_sk, *ela75_stats, ela75_sk, ela_ratio, np.clip(ela_q_ratio, 0.1, 10.0)])

    # 2. 2D FFT radial power spectrum (16 + 3 = 19 dims)
    radial, high_to_low, mid_to_low, spec_slope = _compute_fft_radial_profile(gray, num_bands=16)
    feats.extend(radial.tolist())
    feats.extend([np.clip(high_to_low, -10.0, 10.0), np.clip(mid_to_low, -10.0, 10.0), np.clip(spec_slope, -10.0, 10.0)])

    # 3. SRM-inspired high-pass noise residuals (4 kernels * 4 stats + 1 ratio = 17 dims)
    res_h = cv2.filter2D(gray_f, cv2.CV_32F, _KERNEL_H1)
    res_v = cv2.filter2D(gray_f, cv2.CV_32F, _KERNEL_V1)
    res_lap = cv2.filter2D(gray_f, cv2.CV_32F, _KERNEL_LAP3)
    res_edge5 = cv2.filter2D(gray_f, cv2.CV_32F, _KERNEL_EDGE5)
    noise_combined = np.sqrt(res_h ** 2 + res_v ** 2 + res_lap ** 2)
    for res in (res_h, res_v, res_lap, res_edge5):
        abs_r = np.abs(res)
        _, ku = _safe_skew_kurt(res)
        feats.extend([
            float(np.mean(abs_r)),
            float(np.std(res)),
            float(np.percentile(abs_r, 95)),
            ku,
        ])
    noise_ratio = _region_ratio(noise_combined, scaled_box)
    feats.append(noise_ratio)

    # 4. Color / Chroma / Sharpness / Exposure forensics (18 dims)
    ycrcb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cb_lap = float(np.var(cv2.Laplacian(ycrcb[:, :, 2], cv2.CV_32F)))
    cr_lap = float(np.var(cv2.Laplacian(ycrcb[:, :, 1], cv2.CV_32F)))
    y_lap_map = cv2.Laplacian(gray_f, cv2.CV_32F)
    sharp_full = float(np.log1p(np.var(y_lap_map)))
    if scaled_box is not None:
        fx, fy, fw, fh = scaled_box
        face_lap = y_lap_map[fy : fy + fh, fx : fx + fw]
        sharp_face = float(np.log1p(np.var(face_lap))) if face_lap.size >= 16 else sharp_full
    else:
        sharp_face = sharp_full
    sharp_ratio = float(np.clip((sharp_face + 1e-4) / (sharp_full + 1e-4), 0.1, 10.0))

    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # RGB channel inter-correlation & channel stds
    b_ch, g_ch, r_ch = work_bgr[:, :, 0].astype(np.float32), work_bgr[:, :, 1].astype(np.float32), work_bgr[:, :, 2].astype(np.float32)
    def _corr(a, b):
        af, bf = a.reshape(-1), b.reshape(-1)
        if np.std(af) < 1e-6 or np.std(bf) < 1e-6:
            return 0.0
        return float(np.corrcoef(af, bf)[0, 1])

    # Local block variance (8x8 grid JPEG blocking artifact proxy)
    gx = np.abs(np.diff(gray_f, axis=1))
    gy = np.abs(np.diff(gray_f, axis=0))
    blk_x = float(np.mean(gx[:, 7::8]) / (np.mean(gx) + 1e-4))
    blk_y = float(np.mean(gy[7::8, :]) / (np.mean(gy) + 1e-4))

    feats.extend([
        float(np.log1p(cb_lap)),
        float(np.log1p(cr_lap)),
        sharp_full,
        sharp_face,
        sharp_ratio,
        float(np.mean(sat) / 255.0),
        float(np.std(sat) / 255.0),
        float(np.mean(val) / 255.0),
        float(np.std(val) / 255.0),
        float(np.mean(ycrcb[:, :, 1]) / 255.0),
        float(np.std(ycrcb[:, :, 1]) / 255.0),
        float(np.mean(ycrcb[:, :, 2]) / 255.0),
        float(np.std(ycrcb[:, :, 2]) / 255.0),
        _corr(r_ch, g_ch),
        _corr(g_ch, b_ch),
        _corr(r_ch, b_ch),
        float(np.clip(blk_x, 0.0, 5.0)),
        float(np.clip(blk_y, 0.0, 5.0)),
    ])

    vec = np.asarray(feats, dtype=np.float32)
    assert vec.shape == (FORENSIC_FEATURE_DIM,), f"Expected {FORENSIC_FEATURE_DIM}, got {vec.shape}"
    vec = np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0)
    vec = np.clip(vec, -50.0, 50.0)

    metrics = {
        "ela_mean_q90": round(float(ela90_stats[0]), 3),
        "ela_p99_q90": round(float(ela90_stats[3]), 3),
        "ela_face_bg_ratio": round(float(ela_ratio), 3),
        "noise_level": round(float(np.mean(noise_combined)), 3),
        "noise_face_bg_ratio": round(float(noise_ratio), 3),
        "fft_high_low_ratio": round(float(high_to_low), 3),
        "fft_spectral_slope": round(float(spec_slope), 3),
        "sharpness_score": round(float(sharp_full), 3),
        "sharpness_face_ratio": round(float(sharp_ratio), 3),
        "jpeg_block_index": round(float((blk_x + blk_y) / 2.0), 3),
    }

    visual_maps: Dict[str, np.ndarray] = {}
    if return_visuals:
        # Compute higher-resolution visual maps for crisp UI display (capped at 640px max side)
        scale = min(1.0, 640.0 / float(max(orig_h, orig_w)))
        disp_w = max(64, int(round(orig_w * scale)))
        disp_h = max(64, int(round(orig_h * scale)))
        disp_bgr = cv2.resize(bgr_image, (disp_w, disp_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

        d_face = tuple(int(round(v * scale)) for v in face_box) if face_box is not None else None
        d_ctx = tuple(int(round(v * scale)) for v in context_box) if context_box is not None else None

        disp_ela = _compute_ela_map(disp_bgr, 90)
        disp_gray = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dr_h = cv2.filter2D(disp_gray, cv2.CV_32F, _KERNEL_H1)
        dr_v = cv2.filter2D(disp_gray, cv2.CV_32F, _KERNEL_V1)
        dr_l = cv2.filter2D(disp_gray, cv2.CV_32F, _KERNEL_LAP3)
        disp_noise = np.sqrt(dr_h ** 2 + dr_v ** 2 + dr_l ** 2)

        visual_maps = {
            "annotated_image": _make_annotated_image(disp_bgr, d_face, d_ctx),
            "ela_heatmap": _colorize_map(disp_ela, cv2.COLORMAP_INFERNO, clip_percentile=98.5),
            "noise_map": _colorize_map(disp_noise, cv2.COLORMAP_VIRIDIS, clip_percentile=98.5),
        }

    return vec, metrics, visual_maps
