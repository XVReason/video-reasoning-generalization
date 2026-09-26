
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "work/selected-renders/input/O-47"
ABSTRACT = sorted(glob.glob(str(ROOT / "data/VBVR-Bench-Data/*/O-47_*")))[0]
TILE_BLUE = np.array([70, 143, 223])
GOAL = [[1, 2, 3], [4, 5, 6], [7, 8, 0]]
REST = 0.01


def frames_of(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame[..., ::-1].astype(np.float32))  # RGB
    cap.release()
    return np.stack(out)


def runs(v: np.ndarray, floor: int) -> List[Tuple[int, int]]:
    out, s = [], None
    for i, on in enumerate(v > floor):
        if on and s is None:
            s = i
        if not on and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(v) - 1))
    return out


def lattice(first: np.ndarray) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Column and row pixel spans of the 3x3 board, measured from tile-blue coverage."""
    blue = np.abs(first - TILE_BLUE).max(axis=2) < 40
    cols = [r for r in runs(blue.sum(0), 20) if r[1] - r[0] > 40]
    rows = [r for r in runs(blue.sum(1), 20) if r[1] - r[0] > 40]
    if len(cols) != 3 or len(rows) != 3:
        raise ValueError(f"lattice not 3x3: cols={cols} rows={rows}")
    return cols, rows


def opacity(F: np.ndarray, cols, rows) -> np.ndarray:
    """(frames, 3, 3) tile opacity: red-channel blue coverage outside the numeral."""
    white, blue = 251.0, float(TILE_BLUE[0])
    out = np.zeros((len(F), 3, 3))
    for r, (y0, y1) in enumerate(rows):
        for c, (x0, x1) in enumerate(cols):
            reg = F[:, y0 + 8 : y1 - 7, x0 + 8 : x1 - 7, 0]
            h, w = reg.shape[1:]
            mask = np.ones((h, w), bool)
            mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = False
            out[:, r, c] = (white - reg[:, mask].mean(1)) / (white - blue)
    return out


GLYPH = 18
SHIFT = 2


def glyph(frame: np.ndarray, cols, rows, r: int, c: int, pad: int = 0) -> np.ndarray:
    """Native-resolution red channel around the cell centre (white numeral on blue)."""
    (x0, x1), (y0, y1) = cols[c], rows[r]
    mx, my = (x0 + x1 + 1) // 2, (y0 + y1 + 1) // 2
    h = GLYPH + pad
    return frame[my - h : my + h, mx - h : mx + h, 0] / 255.0


def match(frame, cols, rows, r: int, c: int, t: np.ndarray) -> float:
    """Mean abs difference to a template, minimised over +-SHIFT px of registration."""
    g = glyph(frame, cols, rows, r, c, pad=SHIFT)
    n = 2 * GLYPH
    return min(
        float(np.abs(g[dy : dy + n, dx : dx + n] - t).mean())
        for dy in range(2 * SHIFT + 1)
        for dx in range(2 * SHIFT + 1)
    )


def read_numerals(frame, cols, rows, templates: Dict[int, List[np.ndarray]], occupied) -> tuple:
    """3x3 numerals (0 = empty) by best template match, plus the worst best/second margin."""
    lay, margin = [[0] * 3 for _ in range(3)], 1.0
    for r in range(3):
        for c in range(3):
            if not occupied[r][c]:
                continue
            score = {
                n: min(match(frame, cols, rows, r, c, t) for t in ts) for n, ts in templates.items()
            }
            best = sorted(score.values())
            lay[r][c] = min(score, key=score.get)
            margin = min(margin, (best[1] - best[0]) / max(best[1], 1e-6))
    return lay, round(margin, 3)


def cell_of(xy, centres_x, centres_y) -> Tuple[int, int]:
    c = int(np.argmin([abs(xy[0] - x) for x in centres_x]))
    r = int(np.argmin([abs(xy[1] - y) for y in centres_y]))
    return r, c


def recover(sample: str, templates, scale: float) -> Tuple[dict, dict]:
    P = json.loads((INPUTS / sample / "input.json").read_text())
    F = frames_of(f"{ABSTRACT}/{sample}/ground_truth.mp4")
    n = len(F)
    cols, rows = lattice(F[0])
    cx = [(a + b + 1) / 2 * scale for a, b in cols]  # canvas px, pixel-edge convention
    cy = [(a + b + 1) / 2 * scale for a, b in rows]
    cell = float(np.mean([b - a + 1 for a, b in cols + rows]) * scale)
    A = opacity(F, cols, rows)
    full = float(np.median(A[0][A[0] > 0.5]))
    empty0 = float(np.median(A[0][A[0] <= 0.5]))
    A = np.clip((A - empty0) / max(full - empty0, 1e-6), 0.0, 1.0)
    occ0 = (A[0] > 0.5).tolist()
    occ1 = (A[-1] > 0.5).tolist()
    first, margin0 = read_numerals(F[0], cols, rows, templates, occ0)
    last, margin1 = read_numerals(F[-1], cols, rows, templates, occ1)
    checks: Dict[str, object] = {}
    # Recorded tile numbers at their recorded start/end cells.
    rec_first = [[0] * 3 for _ in range(3)]
    rec_last = [[0] * 3 for _ in range(3)]
    for t in P["tiles"]:
        r, c = cell_of(t["path"][0], cx, cy)
        rec_first[r][c] = t["number"]
        r, c = cell_of(t["path"][-1], cx, cy)
        rec_last[r][c] = t["number"]
    checks["numerals_first_match_record"] = first == rec_first
    checks["numerals_last_match_record"] = last == rec_last
    checks["last_frame_is_goal"] = last == GOAL
    checks["numeral_margin_ok"] = min(margin0, margin1) > 0.3
    if not (checks["numerals_first_match_record"] and checks["numerals_last_match_record"]):
        return P, dict(sample=sample, first=first, recorded=rec_first, checks=checks, ok=False)
    empty = [next((r, c) for r in range(3) for c in range(3) if not occ0[r][c])]
    for f in range(1, n):
        r, c = empty[-1]
        if A[f, r, c] > 0.5:
            flat = [
                (A[f, rr, cc], (rr, cc)) for rr in range(3) for cc in range(3) if (rr, cc) != (r, c)
            ]
            empty.append(min(flat)[1])
    lay = [row[:] for row in first]
    moves, cursor = [], 0
    for k in range(len(empty) - 1):
        dst, src = empty[k], empty[k + 1]
        tile = lay[src[0]][src[1]]
        adjacent = abs(dst[0] - src[0]) + abs(dst[1] - src[1]) == 1
        prog = np.clip(((1 - A[:, src[0], src[1]]) + A[:, dst[0], dst[1]]) / 2, 0, 1)
        start = next(f for f in range(cursor, n) if prog[f] > REST) - 1
        end = next(f for f in range(start + 1, n) if prog[f] >= 1 - REST)
        p = np.zeros(n)
        p[start : end + 1] = np.maximum.accumulate(prog[start : end + 1])
        p[start], p[end + 1 :] = 0.0, 1.0
        p[end] = 1.0
        moves.append(
            dict(
                tile=int(tile),
                source_cell=list(src),
                dest_cell=list(dst),
                adjacent=adjacent,
                start_frame=int(start),
                end_frame=int(end),
                progress=[round(float(v), 4) for v in p[start : end + 1]],
            )
        )
        lay[dst[0]][dst[1]], lay[src[0]][src[1]] = tile, 0
        cursor = end
    want = re.search(r"exactly (\d+) moves?", P.get("source_prompt", ""))
    checks["moves_all_adjacent"] = all(m["adjacent"] for m in moves)
    checks["replayed_final_is_last_frame"] = lay == last
    checks["replayed_final_matches_record"] = lay == rec_last
    checks["move_count_matches_prompt"] = bool(want) and int(want.group(1)) == len(moves)
    checks["moves_do_not_overlap"] = all(
        moves[i]["end_frame"] <= moves[i + 1]["start_frame"] for i in range(len(moves) - 1)
    )
    # The step-function jump recorded before must fall inside the measured window.
    jumps_ok = True
    for mv in moves:
        t = next(t for t in P["tiles"] if t["number"] == mv["tile"])
        path = t.get("path_step_v1") or t["path"]
        js = [f for f in range(1, len(path)) if path[f] != path[f - 1]]
        jumps_ok &= any(mv["start_frame"] < j <= mv["end_frame"] for j in js)
    checks["step_jumps_inside_windows"] = bool(jumps_ok)
    # Tile paths: rest on cell centres, straight slide by measured progress.
    paths = {}
    pos = {first[r][c]: (r, c) for r in range(3) for c in range(3) if first[r][c]}
    for num, (r, c) in pos.items():
        paths[num] = [[round(cx[c], 3), round(cy[r], 3)] for _ in range(n)]
    for mv in moves:
        (sr, sc), (dr, dc) = mv["source_cell"], mv["dest_cell"]
        s, d = np.array([cx[sc], cy[sr]]), np.array([cx[dc], cy[dr]])
        track = paths[mv["tile"]]
        for f in range(mv["start_frame"], n):
            q = mv["progress"][f - mv["start_frame"]] if f <= mv["end_frame"] else 1.0
            track[f] = [round(float(v), 3) for v in s + (d - s) * q]
    board = dict(
        native_cols=[list(x) for x in cols],
        native_rows=[list(x) for x in rows],
        cell_centres_x=[round(v, 3) for v in cx],
        cell_centres_y=[round(v, 3) for v in cy],
        cell_size=round(cell, 3),
        numeral_margin=min(margin0, margin1),
        initial_layout=first,
        final_layout=lay,
        empty_initial=list(empty[0]),
        empty_final=list(empty[-1]),
    )
    report = dict(sample=sample, board=board, moves=moves, checks=checks, ok=all(checks.values()))
    for t in P["tiles"]:
        t.setdefault("path_step_v1", t["path"])
        t["path"] = paths[t["number"]]
        t.setdefault("size_v1", t.get("size"))
        t["size"] = [round(cell, 3), round(cell, 3)]
        t["center"] = paths[t["number"]][0]
    P["o47_board"] = board
    P["o47_moves"] = moves
    P["o47_recovery"] = dict(
        method="cell opacity + empty-bay hysteresis + numeral-state replay (recover_o47_slides.py)",
        abstract=f"{Path(ABSTRACT).name}/{sample}/ground_truth.mp4",
        checks=checks,
    )
    return P, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    samples = sorted(p.name for p in INPUTS.iterdir() if (p / "input.json").exists())
    scale = json.loads((INPUTS / samples[0] / "input.json").read_text())["normalization"]["scale"]
    finals = {}
    for s in samples:
        F = frames_of(f"{ABSTRACT}/{s}/ground_truth.mp4")
        cols, rows = lattice(F[0])
        finals[s] = {
            GOAL[r][c]: glyph(F[-1], cols, rows, r, c).copy()
            for r in range(3)
            for c in range(3)
            if GOAL[r][c]
        }
    reports = []
    for s in samples:
        templates = {k: [finals[o][k] for o in samples if o != s] for k in range(1, 9)}
        P, rep = recover(s, templates, scale)
        reports.append(rep)
        print(
            s,
            "OK" if rep["ok"] else "REFUSED",
            [(m["tile"], m["start_frame"], m["end_frame"]) for m in rep["moves"]],
            {k: v for k, v in rep["checks"].items() if not v},
        )
        if rep["ok"] and not args.dry_run:
            (INPUTS / s / "input.json").write_text(json.dumps(P, indent=1))
    if args.report:
        args.report.write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
