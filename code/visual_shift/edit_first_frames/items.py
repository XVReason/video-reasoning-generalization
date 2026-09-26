"""Visual-shift items: the prepared benchmark manifest, restricted to the visual-shift ID list."""
import json, os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MANIFESTS = Path(os.environ.get("XVR_MANIFESTS", REPO / "bench" / "manifests"))
IDS = REPO / "bench" / "ids" / "visual_shift"

# V-ReasonBench task and VideoThinkBench family -> edit regime (see regimes.py); VIPER and Gen-ViRe
# items use the free regime with the few-shot samples of samples.py.
VREASON_REGIME = {"math": "page", "sudoku": "page", "code": "page",
                  "shape_fit": "scene", "color_connect": "scene", "temperature": "scene"}
VIDEOTHINK_REGIME = {"eyeballing": "construction", "visual_puzzle": "colorpuzzle"}


def _regime(bench, item_id):
    if bench == "vreasonbench":
        task = next(t for t in sorted(VREASON_REGIME, key=len, reverse=True) if item_id.startswith(t + "_"))
        return task, VREASON_REGIME[task]
    if bench == "videothinkbench":
        family, typ = item_id.split("/")[:2]
        return f"{family}/{typ}", VIDEOTHINK_REGIME[family]
    return "/".join(item_id.split("/")[:2]) if bench == "genvire" else item_id.rsplit("_", 1)[0], "free"


def load_items(bench):
    """-> [{id, image, prompt, task, regime, bench}] for the items of bench/ids/visual_shift/<bench>.txt.

    Run `python bench/prepare.py <bench> --src <download>` first; it writes bench/manifests/<bench>.json.
    """
    manifest = MANIFESTS / f"{bench}.json"
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found: run bench/prepare.py {bench} --src <download> first")
    by_id = {it["id"]: it for it in json.loads(manifest.read_text())}
    keep = [l.strip() for l in open(IDS / f"{bench}.txt") if l.strip()]
    missing = [i for i in keep if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} visual-shift ids are not in {manifest}, e.g. {missing[:3]}")
    items = []
    for i in keep:
        task, regime = _regime(bench, i)
        it = by_id[i]
        items.append({"id": i, "image": it["image"], "prompt": it["prompt"], "task": task,
                      "regime": regime, "bench": bench})
    return items
