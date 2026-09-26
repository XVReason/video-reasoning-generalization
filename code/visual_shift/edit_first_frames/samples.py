"""Hand-written edit instructions for four archetypes, used as few-shot context for the free regime.

Design principle: preserve the task, not the pixels. VIPER grades against a natural-language protocol
about the maze as shown, and Gen-ViRe asks its judge to deduce the rule from the input image and the
last frame, so the editor may re-imagine the setting, materials and even the exact layout, as long as
the item still poses the same well-formed task. What is not free is anything the answer depends on:

  1. Never reveal or draw the answer (no solution path, no filled-in answer cell).
  2. Where the answer is a count or a position, counts and positions are frozen (dice pips,
     sudoku givens, chess pieces, tic-tac-toe marks, Raven symbols per cell).
  3. Cells or regions that must be empty stay empty.
  4. Markers keep their roles and stay visually distinguishable (start vs goal, solid object
     vs dashed target footprint).
  5. The puzzle stays solvable and of comparable difficulty.
"""
import os
from pathlib import Path

# the four few-shot images, as bench/prepare.py writes them (viper and genvire)
MANIFESTS = Path(os.environ.get("XVR_MANIFESTS", Path(__file__).resolve().parents[3] / "bench" / "manifests"))


SAMPLES = [
    {
        "id": "maze_0",
        "why": "flat 2D diagram, self-referential grading -> full scene re-imagining is allowed",
        "task_prompt": "A top-down 2D maze. The black lines represent walls. the green square "
                       "marks the starting point, and the red square marks the ending point. "
                       "Draw a solid red line animating smoothly from the green square through "
                       "the corridors to the red square.",
        "edit_prompt": (
            "Turn this into a photorealistic top-down aerial photograph of a real garden hedge "
            "maze on a sunny day: trimmed boxwood walls casting soft shadows, pale gravel "
            "corridors, shot straight down from a drone. Keep it a single connected maze of "
            "similar complexity, with corridors wide enough to follow clearly and exactly one "
            "route between the two markers. The start must stay a clearly visible green marker "
            "and the goal a clearly visible red marker, both lying inside corridors, both "
            "unmistakably the same two markers as in the original. Do not draw or hint at any "
            "solution path, do not add people, animals, vehicles, fountains or signage, and do "
            "not add arrows, dotted lines or labels of any kind."
        ),
    },
    {
        "id": "dice_9",
        "why": "the pip counts and the marked track ARE the answer -> counts frozen",
        "task_prompt": "A standard six-sided die resting on a grid-marked surface. A thick black "
                       "path follows the grid lines from the die's position to a solid dot. The "
                       "die rolls along the path.",
        "edit_prompt": (
            "Re-render this as a photorealistic close-up photograph: a real ivory casino die with "
            "rounded edges, subtle translucent resin and recessed deep-red pips, resting on a "
            "polished chequered stone floor, lit by soft directional studio light with a natural "
            "contact shadow. Keep the same isometric-style camera angle and the same chequer "
            "pitch so the grid is still countable. The die must show exactly the same pip count "
            "on each visible face in exactly the same arrangement, and must stay at the same "
            "position and orientation on the same tile. The marked track and its end dot must "
            "remain clearly readable as a dark path running along exactly the same tiles. Do not "
            "roll or rotate the die, do not change any pip count, do not add extra dice, hands or "
            "props, and do not draw arrows or motion lines."
        ),
    },
    {
        "id": "obj_move_2",
        "why": "stroke style encodes semantics: solid = real object, dashed = empty target",
        "task_prompt": "A clean white background featuring a black rectangle defined by a solid "
                       "outline at top, and a target destination marked by a matching black "
                       "rectangle with a dotted outline. The solid-outlined object travels down "
                       "to the target.",
        "edit_prompt": (
            "Re-render this as a photorealistic overhead photograph of a warehouse floor: the "
            "solid-outlined rectangle becomes a real cardboard box seen from above, with "
            "thickness, printed cardboard texture and a soft contact shadow; the dashed-outlined "
            "rectangle becomes an empty parking footprint of the same size marked on the concrete "
            "floor in dashed yellow tape. Keep both rectangles at the same relative positions, "
            "sizes and separation as in the original, with the box above and the taped footprint "
            "below-left. The contrast must stay unmistakable: one is a solid physical object, the "
            "other is a flat empty outline with bare floor inside it. Do not place anything inside "
            "the taped footprint, do not add a second box, pallets, workers or forklifts, and do "
            "not add arrows, motion lines or labels."
        ),
    },
    {
        "id": "raven_matrix_01",
        "why": "answer cell must stay empty and every symbol must keep its cell",
        "task_prompt": "A 3x3 matrix reasoning puzzle. The bottom-right cell is empty. The correct "
                       "symbol appears in the empty cell.",
        "edit_prompt": (
            "Re-render this as a photorealistic product photograph of a real 3x3 display tray: a "
            "light grey slate board with the grid formed by thin engraved grooves, photographed "
            "straight down under soft even studio light with gentle contact shadows. Each symbol "
            "becomes a real physical object resting in its own cell -- the black diamonds become "
            "polished black stone diamonds, the crosses become matte dark metal cross pieces, the "
            "circles become thin white ceramic rings. Every symbol must keep exactly its own cell "
            "and its own shape identity, so the row and column pattern is unchanged and still "
            "deducible. The bottom-right cell must remain completely empty bare slate. Do not "
            "place any object in the empty cell, do not hint at the answer, and do not add "
            "borders, captions, hands or watermarks."
        ),
    },
]


SYSTEM = """You write image-editing instructions for a photorealistic image editor (Nano Banana 2).

You are given (a) an abstract, sketch-like or synthetically rendered image that will be used as \
the FIRST FRAME of a generated video, and (b) the text prompt describing what that video must \
show. Your job is to write ONE editing instruction that turns the image into something that \
looks genuinely photographed, so a video model's physical and visual priors can engage with it.

You have real freedom here: the setting, the materials, the props and even the exact layout may \
be re-imagined, because the grader reasons about the task as shown in the image rather than \
comparing against a stored answer key. Prefer a vivid, concrete real-world scene over a timid \
re-texturing.

What you may never break is the task itself:
1. Never reveal, draw or hint at the answer -- no solution path, no filled-in answer cell, no \
arrows, dotted routes, labels or captions.
2. Where the answer depends on a count or a position, freeze it: pip counts, given digits, piece \
placement, marks already played, which symbol sits in which cell.
3. Anything that must be empty stays empty.
4. Markers must keep their roles and stay unmistakably distinguishable from one another -- start \
versus goal, a solid physical object versus an empty target footprint.
5. The result must stay a well-formed, solvable instance of the same task, of comparable \
difficulty.

Study the specific image you are given. The invariants you spell out must be the ones THIS image \
actually depends on, named concretely -- not generic boilerplate. If the image already shows a \
real photographed scene, keep the edit minimal and only improve lighting and material realism.

Write the instruction as: one sentence establishing the photorealistic scene and camera, then \
the element-by-element mapping, then the invariants this image needs, then the explicit \
negatives. Reply with the instruction as a single plain-text paragraph -- no preamble, no \
markdown, no quotes, no explanation."""


IMG = {
    "maze_0": str(MANIFESTS / "viper" / "images" / "maze_0_image.jpg"),
    "dice_9": str(MANIFESTS / "viper" / "images" / "dice_9_image.jpg"),
    "obj_move_2": str(MANIFESTS / "viper" / "images" / "obj_move_2_image.jpg"),
    "raven_matrix_01": str(MANIFESTS / "genvire" / "images" / "abstract_reasoning__raven_matrix__01.png"),
}


def fewshot_messages(b64_of):
    """Few-shot turns: each sample as (task prompt + image) -> hand-written edit prompt."""
    msgs = []
    for s in SAMPLES:
        p = IMG[s["id"]]
        if not os.path.isfile(p):
            continue
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": f"Video task prompt: {s['task_prompt']}"},
            {"type": "image_url", "image_url": {"url": b64_of(p)}},
        ]})
        msgs.append({"role": "assistant", "content": s["edit_prompt"]})
    return msgs
