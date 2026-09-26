
from __future__ import annotations

import bpy
import kits as K
import render_designs as b

BAY_TAPE = (226, 182, 38)  # floor-marking yellow, as the warehouse's own lane line
NUMERAL = (244, 244, 238)  # white stencil paint


def prepare(P: dict) -> dict:
    """Replace the per-cell blobs with the eight numbered tiles (recovered tracks)."""
    if not P.get("o47_moves"):
        raise ValueError("O-47 input lacks o47_moves: run recover_o47_slides.py first")
    tiles = sorted(P["tiles"], key=lambda t: t["number"])
    objs = []
    for t in tiles:
        w, h = t["size"]
        cx, cy = t["path"][0]
        objs.append(
            dict(
                id=f"tile{t['number']}",
                number=t["number"],
                rgb=t["rgb"],
                shape="square",
                size=[w, h],
                center=[cx, cy],
                polygon=[
                    [cx - w / 2, cy - h / 2],
                    [cx + w / 2, cy - h / 2],
                    [cx + w / 2, cy + h / 2],
                    [cx - w / 2, cy + h / 2],
                ],
                path=t["path"],
            )
        )
    P = dict(P)
    P["objects_cells_v1"] = P.get("objects")
    P["objects"] = objs
    return P


def bind(P: dict, card: dict, m: dict, RA) -> list:
    """Numbers on the pallet lids and the nine taped bays."""
    made = []
    board = P["o47_board"]
    xs, ys = board["cell_centres_x"], board["cell_centres_y"]
    pitch = ((xs[2] - xs[0]) / 2 + (ys[2] - ys[0]) / 2) / 2 * RA.S
    for cy in ys:
        for cx in xs:
            x, y = RA.px([cx, cy])
            made += K.tape_square(x, y, pitch * 0.95, pitch * 0.045, BAY_TAPE, name="Bay tape")
    paint = b.mat("Pallet number paint", NUMERAL, 0.42)
    for i, o in enumerate(P["objects"]):
        root = bpy.data.objects.get(f"Element {i}")
        if root is None:
            raise RuntimeError(f"O-47: pallet root Element {i} was not built")
        w, h = RA.footprint(o, 0)
        d = max(w, h)
        num = b.text(
            f"Pallet number {o['number']}",
            str(o["number"]),
            (0.0, -h * 0.15, d * 0.47 + 0.004),
            d * 0.44,
            paint,
            parent=root,
        )
        num.data.offset = d * 0.012  # thicker stroke, as stencilled paint
        made.append(num)
    return made
