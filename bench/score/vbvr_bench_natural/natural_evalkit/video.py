"""Frame loading and colour-space helpers shared by the natural evaluators."""

from __future__ import annotations

import os
from typing import List, Optional

import cv2
import numpy as np

WORK_SIZE = 512
"""Side of the square working resolution every frame is analysed at."""

MAX_FRAMES = 100
"""Same evenly spaced sampling cap the EvalKit uses (`get_video_frames`)."""


def read_frames(path: str, max_frames: int = MAX_FRAMES) -> List[np.ndarray]:
    """Read a video's frames as BGR uint8 arrays, evenly sampled like the EvalKit.

    Args:
        path: Video file.
        max_frames: If the clip has more frames than this, sample this many
            evenly spaced frames (first and last always included).

    Returns:
        The frames in temporal order. Empty if the file cannot be opened.
    """
    if not os.path.exists(path):
        return []
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if total <= 0:
        total = len(frames)
    if max_frames and len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames).astype(int)
        frames = [frames[i] for i in idx]
    return frames


def frame_count(path: str) -> int:
    """Return the container's frame count for a video (0 if unreadable)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def to_work(frame: np.ndarray, size: int = WORK_SIZE) -> np.ndarray:
    """Resize a BGR frame to the square working resolution."""
    if frame.shape[0] == size and frame.shape[1] == size:
        return frame
    interp = cv2.INTER_AREA if frame.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(frame, (size, size), interpolation=interp)


def to_lab(frame_bgr: np.ndarray, blur: int = 3) -> np.ndarray:
    """Convert a BGR uint8 frame to a float32 Lab image on OpenCV's 0-255 scale.

    A light blur removes codec ringing and Cycles sampling noise before any
    per-pixel difference is taken.
    """
    if blur and blur > 1:
        frame_bgr = cv2.GaussianBlur(frame_bgr, (blur, blur), 0)
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab


def align_luminance(
    lab: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """Match each Lab channel's median and spread to a reference frame.

    Generated videos drift in exposure and colour rendering. A robust per-channel
    affine map (median / MAD, gain clipped to 0.8-1.25) fitted where the task is
    known to leave the frame alone (``mask``) removes that nuisance, so a
    brightness or saturation change is not mistaken for a task change. This is
    the "relative, calibrated colour" rule: nothing absolute, everything against
    the item's own render. An already-aligned frame is returned untouched.
    """
    out = lab.copy()
    if mask is not None and mask.sum() > 64:
        sel = mask
    else:
        sel = np.ones(lab.shape[:2], dtype=bool)
    sel = sel[::2, ::2]
    for c in range(3):
        src = lab[..., c]
        dst = ref[..., c]
        s_vals = src[::2, ::2][sel]
        d_vals = dst[::2, ::2][sel]
        s_med = float(np.median(s_vals))
        d_med = float(np.median(d_vals))
        s_mad = float(np.median(np.abs(s_vals - s_med))) + 1e-3
        d_mad = float(np.median(np.abs(d_vals - d_med))) + 1e-3
        gain = float(np.clip(d_mad / s_mad, 0.8, 1.25))
        if abs(gain - 1.0) < 0.02 and abs(d_med - s_med) < 0.5:
            continue
        out[..., c] = (src - s_med) * gain + d_med
    return out


def delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel Euclidean distance between two OpenCV-scale Lab images."""
    d = a - b
    return np.sqrt((d * d).sum(axis=-1))


def ssim_gray(a_bgr: np.ndarray, b_bgr: np.ndarray) -> float:
    """Global SSIM between two BGR frames (grayscale, 7x7 Gaussian window)."""
    a = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)
    s_aa = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a * mu_a
    s_bb = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b * mu_b
    s_ab = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * s_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (s_aa + s_bb + c2)
    return float(np.mean(num / den))


def resample_indices(n_src: int, n_dst: int) -> np.ndarray:
    """Indices that map ``n_dst`` evenly spaced time points onto ``n_src`` frames."""
    if n_src <= 0:
        return np.zeros(n_dst, dtype=int)
    return np.linspace(0, n_src - 1, n_dst).round().astype(int)


def load_image(path: str) -> Optional[np.ndarray]:
    """Load a BGR image or return ``None`` when the file is missing."""
    if not path or not os.path.exists(path):
        return None
    img = cv2.imread(path)
    return img
