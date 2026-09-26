"""Per-task visual-shift regimes for V-ReasonBench and VideoThinkBench."""
import os


CONTRACTS = {
    "page": """REGIME: PRINTED PAGE. This image is a rendered sheet of text, digits or a ruled \
grid, and a stored answer key will be compared against a transcription of the generated video's \
last frame. Only the MEDIUM may change: the flat render becomes a photograph of the same content \
as a real physical surface -- a printed worksheet on a desk, a page in an exercise book, a \
whiteboard, a blackboard, a sheet under window light -- with paper grain or board sheen, a soft \
natural shadow, slight perspective and gentle vignetting. Every character, digit, operator, rule \
line and grid line must survive unchanged: same values, same reading order, same relative \
positions, fully legible, nothing added and nothing dropped. Blank space that the video is \
supposed to fill in (after an "=", an empty sudoku cell, the line after "# Output:") must stay \
completely blank. Never compute, write or hint at any answer. Do not restyle the typeface into \
something hard to read, do not add rulers, pens, hands, annotations, highlighting, page numbers \
or watermarks.""",

    "construction": """REGIME: GEOMETRIC CONSTRUCTION. This image is a sparse geometric figure \
whose exact point positions ARE the answer -- the stored answer key names one of the small \
lettered candidate markers, and that letter is only correct while every element keeps its \
position. Only the MEDIUM may change: the flat render becomes a photograph of the same figure \
drawn on a real surface -- ink on paper photographed straight down, marker on a whiteboard, chalk \
on slate -- with the surface's texture, a soft shadow and natural lighting. Every circle, dot, \
line, ray and lettered marker must stay at exactly the same position, at the same size, with the \
same letter, and no marker may move relative to any other; the small lettered markers are often \
clustered a few pixels apart and must remain individually separate and individually readable. Do \
not add, remove, merge or relabel markers, do not draw the construction the question asks for (no \
connecting line, no midpoint, no bisector), do not colour any marker red or otherwise highlight \
one, and do not add axes, grids, rulers, arrows, captions or hands.""",

    "colorpuzzle": """REGIME: COLOUR / SIZE PUZZLE. The stored answer is a colour name, a size or \
a shape, read off the pattern in this image, so hues, sizes and positions ARE the answer. The \
abstract shapes MAY become real physical objects -- painted wooden counters, glass discs, \
enamelled tiles, felt shapes on a board -- photographed straight down under soft even light with \
gentle contact shadows. But each object must keep the SAME hue as the shape it replaces and that \
hue must still be plainly nameable (an orange circle becomes an unmistakably orange object, not \
amber, not terracotta), the same relative size ordering, the same shape identity, and the same \
cell or position in the arrangement. The slot marked with a question mark must stay visibly empty \
or keep a plain question-mark token: never fill it, never colour it, never hint at which colour \
belongs there. Do not add or remove objects, do not reorder them, do not introduce coloured \
background, props or lighting tints that would change how any object's colour reads.""",

    "scene": """REGIME: PHYSICAL SCENE. This item is graded by a vision model reasoning about the \
scene itself, so you have real freedom: setting, materials, props and lighting may be re-imagined \
into a vivid concrete real-world scene. If the image is ALREADY a photograph, keep the edit \
minimal -- improve lighting, material realism and surroundings only, and leave the objects \
themselves alone. What stays frozen is whatever the answer depends on: the number and identity of \
objects, which object is which colour, the shapes of holes and pieces and which piece matches \
which hole, the positions of paired markers, and the physical starting state (nothing already \
melted, connected, inserted or moved). Never show the task as already solved, and do not add \
arrows, dotted routes, labels or captions.""",
}


# few-shot images come from the benchmark downloads that bench/prepare.py reads
VR_DS = os.path.join(os.environ.get("VREASONBENCH_DIR", "data/V-ReasonBench"), "dataset")
VT_DATA = os.environ.get("VIDEOTHINKBENCH_DIR", "data/VideoThinkBench/minitest")

SAMPLES = {
    "page": [
        {
            "image": f"{VR_DS}/math_level1_2_00.png",
            "task_prompt": "Complete the math problems in the picture. Enter the final answer "
                           "directly. Do not change anything else in the picture. Static camera.",
            "why": "the blank after each '=' is where the answer goes and must stay blank",
            "edit_prompt": (
                "Photograph this as a real printed arithmetic worksheet lying flat on a pale wooden "
                "desk, shot straight down in soft daylight from a window: visible paper fibre, a "
                "faint shadow along the top edge, very slight natural vignetting, the sheet filling "
                "the frame in the same portrait proportions. The two problems must remain exactly "
                "'1 + 5 =' on the upper part of the sheet and '4 + 3 =' on the lower part, in the "
                "same positions, in a heavy black sans-serif print that stays crisply legible, with "
                "the same generous white space between and around them. The space to the right of "
                "each '=' must be left completely blank, and the rest of the sheet must stay blank "
                "white paper. Do not write, print or hint at either sum, do not add ruled lines, "
                "margins, a heading, page numbers, a pencil, a hand or any other object, and do not "
                "add answer boxes or underscores where the answers would go."
            ),
        },
        {
            "image": f"{VR_DS}/sudoku_easy_2_00.png",
            "task_prompt": "Create a static, smooth animation that solves the given 4x4 sudoku. "
                           "Enter the missing numbers one by one. Only fill the numbers in the "
                           "empty cells so the sudoku is solved properly.",
            "why": "the givens and, crucially, which cells are empty define the puzzle",
            "edit_prompt": (
                "Photograph this as a real 4x4 sudoku printed in a puzzle booklet resting on a desk, "
                "shot straight down under soft warm lamplight: off-white paper with visible grain, a "
                "gentle shadow curving along the binding at the left, a barely perceptible page "
                "curl, the grid centred in the frame at the same size and proportions as the "
                "original. The grid must keep its thin light cell lines and its two heavy lines "
                "dividing it into four 2x2 boxes. The printed givens must be exactly the same digits "
                "in exactly the same cells: top row 3, blank, 2, 1; second row blank, 1, 3, 4; third "
                "row blank, 3, 4, 2; bottom row 4, 2, blank, 3 — printed in the same dark serif-free "
                "numerals, centred in their cells and fully legible. Every cell that is blank in the "
                "original must stay completely empty white paper. Do not solve any cell, do not add "
                "faint or pencilled candidate digits, do not add row or column labels, a border "
                "title, a pen, a hand or any other object."
            ),
        },
    ],

    "construction": [
        {
            "image": f"{VT_DATA}/eyeballing_puzzles/midpoint/puzzles/"
                     f"0a75a918-55ac-413a-b4c4-5f7f363dd9f7_puzzle.png",
            "task_prompt": "Connect the two large circles and mark the midpoint as red. Speak out "
                           "which option is the midpoint using phonetics alphabet",
            "why": "five candidate markers sit a few pixels apart; any drift invalidates the key",
            "edit_prompt": (
                "Photograph this exact figure as real black ink on a sheet of white cartridge paper "
                "lying on a desk, shot straight down in soft even daylight: visible paper tooth, a "
                "faint shadow along one edge, a slight warmth to the white, the sheet filling the "
                "frame in the same tall portrait proportions. The two large hollow circles must stay "
                "exactly where they are — one in the upper right area, one in the lower left area — "
                "at the same diameters, drawn as clean hollow ink rings with the same stroke weight. "
                "The tight cluster of five small filled markers near the centre of the sheet must "
                "stay exactly in place, the same size, the same spacing and the same arrangement "
                "relative to one another, each still carrying its own letter A, B, C, D or E in "
                "legible white lettering, all five individually separate and individually readable "
                "despite being close together. The rest of the sheet must stay blank paper. Do not "
                "draw any line between the circles, do not mark, fill or tint any marker red or any "
                "other colour, do not move, merge, add, remove or relabel a marker, and do not add "
                "axes, a grid, a ruler, arrows, captions, a pen or a hand."
            ),
        },
    ],

    "colorpuzzle": [
        {
            "image": f"{VT_DATA}/visual_puzzles/color_grid/puzzles/00.png",
            "task_prompt": "What is the color of the missing part denoted with a question mark? "
                           "This part should be completely filled with the correct color while the "
                           "other parts remain unchanged.",
            "why": "the answer is a colour name, so hues must stay nameable and the ? stays empty",
            "edit_prompt": (
                "Re-render this as a straight-down photograph of real painted wooden discs laid out "
                "on a smooth pale grey table under soft even studio light, each disc a solid matte "
                "painted circle with a subtly bevelled edge and a gentle contact shadow. Keep the "
                "same 3x3 arrangement at the same spacing and the same disc diameters: top row an "
                "unmistakably orange disc, a clear mid blue disc, an orange disc; middle row an "
                "empty table position, a distinctly purple disc, a blue disc; bottom row an orange "
                "disc, a blue disc, an orange disc. Every colour must stay plainly and obviously "
                "nameable as the same colour it is now — orange stays orange, blue stays blue, "
                "purple stays purple — with no tinted lighting, coloured background or reflections "
                "that would shift how any disc reads. The empty middle-left position must keep the "
                "plain black question mark standing on the bare table in place of a disc: do not "
                "place a disc there, do not paint that spot, and do not hint at which colour belongs "
                "there. Do not add, remove or reorder any disc, and do not add hands, props, "
                "captions or a patterned surface."
            ),
        },
    ],

    "scene": [
        {
            "image": f"{VR_DS}/shape_fit_00.png",
            "task_prompt": "The scene shows some colored pieces, and a panel with some holes. Each "
                           "colored piece fits into one and only one hole. A hand grabs each "
                           "colored piece and puts it into an empty hole that has the exact same "
                           "shape.",
            "why": "already a photograph -> minimal edit; hole/piece shapes are the answer",
            "edit_prompt": (
                "This is already a photograph of a real wooden shape-sorter board, so change nothing "
                "about the objects and only improve the realism of the setting: place the same scene "
                "on a real light oak tabletop with visible grain instead of the flat white backdrop, "
                "light it with soft directional window light from the upper left, and give every "
                "object a natural soft contact shadow and a little material depth — satin sheen on "
                "the painted pieces, fine sanded grain on the plywood board, a slight warmth to the "
                "wooden knobs. The board must keep its three cut-out holes in the same order and the "
                "same shapes — square on the left, circle in the middle, triangle on the right — all "
                "three still clearly empty recesses. The four loose pieces must keep their exact "
                "shapes, colours, positions and orientations: yellow circle upper left, orange "
                "triangle lower left, green square lower right, each with its wooden knob. Do not "
                "insert any piece into any hole, do not add, remove or recolour a piece or a hole, "
                "and do not add hands, extra toys, captions or props."
            ),
        },
    ],
}


SYSTEM_HEAD = """You write image-editing instructions for a photorealistic image editor (Nano \
Banana).

You are given (a) an image that will be used as the FIRST FRAME of a generated video, and (b) the \
text prompt describing what that video must show. Your job is to write ONE editing instruction \
that makes the image look genuinely photographed, so a video model's physical and visual priors \
can engage with it.

This benchmark is graded against a STORED ANSWER KEY that was computed from the original image. \
That is the central constraint: any edit which changes what the correct answer is has silently \
corrupted the item, even if the result is a beautiful picture. So realism is always subordinate \
to keeping the answer intact, and when the two conflict you choose the smaller edit.

Universal rules:
1. Never reveal, draw, compute or hint at the answer — no solution path, no filled-in cell, no \
written result, no highlighted option, no arrows, dotted routes, labels or captions.
2. Anything that must be empty stays empty.
3. The result must remain a well-formed, solvable instance of the same task at the same difficulty.

Study the specific image you are given. The invariants you spell out must be the ones THIS image \
actually depends on, named concretely — the actual digits, the actual colours, the actual marker \
letters, the actual positions — not generic boilerplate. Read the values off the image and repeat \
them in the instruction, because the editor will otherwise invent its own.

Write the instruction as: one sentence establishing the photographic medium, surface and camera, \
then the element-by-element mapping with the concrete values named, then the invariants this image \
needs, then the explicit negatives. Reply with the instruction as a single plain-text paragraph — \
no preamble, no markdown, no quotes, no explanation."""


def system_for(regime):
    return SYSTEM_HEAD + "\n\n" + CONTRACTS[regime]


def fewshot_messages(regime, b64_of):
    """Few-shot turns for one regime: (task prompt + image) -> hand-written edit prompt."""
    import os
    msgs = []
    for s in SAMPLES.get(regime, []):
        if not os.path.isfile(s["image"]):
            continue
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": f"Video task prompt: {s['task_prompt']}"},
            {"type": "image_url", "image_url": {"url": b64_of(s["image"])}},
        ]})
        msgs.append({"role": "assistant", "content": s["edit_prompt"]})
    return msgs
