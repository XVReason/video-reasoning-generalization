"""Tiny cv2-based frame extraction helpers shared by eval_all.py.

Kept separate from the official VisionCentric/visual_puzzles evaluator code
(which we import and call as-is) -- this file only turns an mp4 into the PNG
frame(s) those evaluators expect as their "candidate image" argument.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import cv2


def extract_last_frame(video_path, out_png) -> Path:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    last = None
    ok, frame = cap.read()
    while ok:
        last = frame
        ok, frame = cap.read()
    cap.release()
    if last is None:
        raise RuntimeError(f"no frames read from video: {video_path}")
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), last)
    return out_png


def extract_stride_frame_paths(video_path, out_dir, stride: int = 5) -> List[Path]:
    """Write every `stride`-th frame to out_dir/frame_%04d.png, return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    paths: List[Path] = []
    idx = 0
    ok, frame = cap.read()
    while ok:
        if idx % stride == 0:
            p = out_dir / f"frame_{idx:04d}.png"
            cv2.imwrite(str(p), frame)
            paths.append(p)
        idx += 1
        ok, frame = cap.read()
    cap.release()
    return paths
