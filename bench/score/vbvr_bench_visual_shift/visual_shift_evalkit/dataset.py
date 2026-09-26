"""Load VBVR-Bench Blender (``vbvr_bench_visual_shift/`` of Zane-QIU/XVReason-VisualShift) as evaluation items.

The Hub snapshot carries, per clip, the Blender video, the Blender prompt, the
camera block and the SHA of the abstract source clip. The recovered abstract
state (``input.json``) ships inside the frozen rendering bundles and can be passed
as ``state_root``; the abstract bench twin is VBVR-Bench itself (``abstract_root``).
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional

from .specs import FAMILY_SPECS, split_of

SPLIT_DIRS = {"In_Domain": "In-Domain_50", "Out_of_Domain": "Out-of-Domain_50"}


@dataclass
class BlenderItem:
    """One VBVR-Bench visual shift clip and everything an evaluator may consult."""

    family: str
    sample: str
    video_path: str
    prompt: str
    source_prompt: str
    fps: float
    frames: int
    video_sha256: str
    source_sha256: str
    camera: Dict[str, object] = field(default_factory=dict)
    render_flags: List[Dict[str, str]] = field(default_factory=list)
    state_path: Optional[str] = None
    abstract_dir: Optional[str] = None
    task_name: Optional[str] = None

    @property
    def key(self) -> str:
        """``"<family>/<sample>"``."""
        return f"{self.family}/{self.sample}"

    @property
    def split(self) -> str:
        """``"In_Domain"`` or ``"Out_of_Domain"``."""
        return split_of(self.family)

    @property
    def index(self) -> int:
        """Integer sample index (``"00003"`` -> 3)."""
        return int(self.sample)

    def state(self) -> Optional[Dict[str, object]]:
        """The recovered abstract state, or ``None`` when no file is known."""
        if not self.state_path or not os.path.exists(self.state_path):
            return None
        return _load_json(self.state_path)

    def is_dynamic(self) -> Optional[bool]:
        """Whether any recovered object changes position (``None`` if unknown)."""
        state = self.state()
        if not state:
            return None
        objects = state.get("objects") or []
        for obj in objects:
            path = obj.get("path") if isinstance(obj, dict) else None
            if path and len({tuple(p) for p in path}) > 1:
                return True
        return False

    def eval_info(self) -> Dict[str, object]:
        """The EvalKit-shaped ``eval_info`` dictionary for this item's ground truth."""
        info: Dict[str, object] = {
            "task_name": self.task_name or self.family,
            "family": self.family,
            "sample": self.sample,
            "gt_video_path": self.video_path,
            "gt_first_frame": None,
            "gt_final_frame": None,
            "prompt": self.prompt,
            "state_path": self.state_path,
            "dynamic": self.is_dynamic(),
        }
        if self.abstract_dir:
            info["abstract_dir"] = self.abstract_dir
        return info


@lru_cache(maxsize=1024)
def _load_json(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _abstract_task_dirs(abstract_root: Optional[str]) -> Dict[str, str]:
    """Map family id -> EvalKit task directory name, from the abstract bench tree."""
    out: Dict[str, str] = {}
    if not abstract_root or not os.path.isdir(abstract_root):
        return out
    for split_dir in SPLIT_DIRS.values():
        base = os.path.join(abstract_root, split_dir)
        if not os.path.isdir(base):
            continue
        for name in os.listdir(base):
            fam = name.split("_", 1)[0]
            if os.path.isdir(os.path.join(base, name)):
                out[fam] = name
    return out


class BlenderBench:
    """The published VBVR-Bench visual shift set, indexed by family and sample."""

    def __init__(
        self,
        root: str,
        state_root: Optional[str] = None,
        abstract_root: Optional[str] = None,
    ) -> None:
        """Index the snapshot.

        Args:
            root: Local snapshot of the Hub dataset (``metadata.csv``, ``meta/``, ``videos/``).
            state_root: Directory holding ``<family>/<sample>/input.json`` recovered states.
            abstract_root: The abstract VBVR-Bench tree (``In-Domain_50/``, ``Out-of-Domain_50/``).
        """
        self.root = root
        self.state_root = state_root
        self.abstract_root = abstract_root
        self._items: Dict[str, BlenderItem] = {}
        task_dirs = _abstract_task_dirs(abstract_root)
        meta = self._read_meta()
        with open(os.path.join(root, "metadata.csv"), newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                fam, sid = row["family"], row["sample"]
                m = meta.get((fam, sid), {})
                state_path = None
                if state_root:
                    cand = os.path.join(state_root, fam, sid, "input.json")
                    state_path = cand if os.path.exists(cand) else None
                abstract_dir = None
                task_name = task_dirs.get(fam)
                if abstract_root and task_name:
                    cand = os.path.join(abstract_root, SPLIT_DIRS[split_of(fam)], task_name, sid)
                    abstract_dir = cand if os.path.isdir(cand) else None
                item = BlenderItem(
                    family=fam,
                    sample=sid,
                    video_path=os.path.join(root, row["video"]),
                    prompt=row.get("prompt", ""),
                    source_prompt=row.get("source_prompt", ""),
                    fps=float(row.get("fps") or 0.0),
                    frames=int(float(row.get("frames") or 0)),
                    video_sha256=row.get("video_sha256", ""),
                    source_sha256=row.get("source_sha256", ""),
                    camera=dict((m.get("provenance") or {}).get("camera") or {}),
                    render_flags=list(m.get("render_flags") or []),
                    state_path=state_path,
                    abstract_dir=abstract_dir,
                    task_name=task_name,
                )
                self._items[item.key] = item

    def _read_meta(self) -> Dict[tuple, Dict[str, object]]:
        out: Dict[tuple, Dict[str, object]] = {}
        meta_dir = os.path.join(self.root, "meta")
        if not os.path.isdir(meta_dir):
            return out
        for name in os.listdir(meta_dir):
            if not name.endswith(".jsonl"):
                continue
            with open(os.path.join(meta_dir, name), "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    out[(row["family"], row["sample"])] = row
        return out

    def items(self, families: Optional[Iterable[str]] = None) -> List[BlenderItem]:
        """All items, in family/sample order, optionally restricted to some families."""
        wanted = set(families) if families else None
        out = [it for it in self._items.values() if wanted is None or it.family in wanted]
        return sorted(out, key=lambda it: (it.family[0], int(it.family.split("-")[1]), it.sample))

    def get(self, family: str, sample: str) -> BlenderItem:
        """Look one item up by family and sample id."""
        return self._items[f"{family}/{sample}"]

    def families(self) -> List[str]:
        """Family ids present in the set, in the EvalKit registry's order."""
        present = {it.family for it in self._items.values()}
        return [f for f in FAMILY_SPECS if f in present]

    def __len__(self) -> int:
        return len(self._items)
