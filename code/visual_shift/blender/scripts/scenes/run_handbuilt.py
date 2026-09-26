
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
OUT = ROOT / "work/scenes"
INPUTS = ROOT / "work/selected-renders/input"
FAMILIES = ["G-3", "O-15", "O-22", "G-206", "G-158"]


def run(cmd: list[str], log: Path) -> int:
    with log.open("a") as fh:
        fh.write("$ " + " ".join(map(str, cmd)) + "\n")
        fh.flush()
        return subprocess.call([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT)


def strip(out: Path, frames: list[Path]) -> None:
    """First / middle / last frames side by side, 3 x 512."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for f in frames:
        cmd += ["-i", str(f)]
    cmd += [
        "-filter_complex",
        "".join(f"[{i}:v]scale=512:512[s{i}];" for i in range(3)) + "[s0][s1][s2]hstack=inputs=3",
        "-frames:v",
        "1",
        str(out / "strip.jpg"),
    ]
    subprocess.check_call(cmd)


def encode(out: Path, fps: float) -> None:
    frames = out / "frames" / "frame_%04d.png"
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frames),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "video.mp4"),
        ]
    )
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(out / "video.mp4"),
            "-vf",
            "scale=768:768:flags=lanczos",
            "-c:v",
            "libx264",
            "-crf",
            "26",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(out / "web.mp4"),
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["all"])
    ap.add_argument("--samples", nargs="+", default=["00000"])
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--samples-per-pixel", type=int, default=40)
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()
    families = FAMILIES if args.families == ["all"] else args.families
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "run.log"
    for fam in families:
        samples = (
            sorted(p.name for p in (INPUTS / fam).iterdir())
            if args.samples == ["all"]
            else args.samples
        )
        for smp in samples:
            out = OUT / fam / smp
            if not args.probe and (out / "video.mp4").exists():
                print(f"skip {fam}/{smp}: video exists")
                continue
            t0 = time.time()
            cmd = [
                BLENDER,
                "-b",
                "--python-exit-code",
                "1",
                "--python",
                ROOT / "scripts/scenes/render_handbuilt.py",
                "--",
                "--family",
                fam,
                "--sample",
                smp,
                "--out",
                out,
                "--samples",
                args.samples_per_pixel,
                "--size",
                args.size,
            ]
            if args.probe:
                cmd.append("--probe")
            rc = run(cmd, log)
            if rc:
                print(f"FAILED {fam}/{smp} (rc {rc}) — see {log}")
                continue
            frames = sorted((out / "frames").glob("frame_*.png"))
            strip(out, [frames[0], frames[len(frames) // 2], frames[-1]])
            if not args.probe:
                rep = json.loads((out / "render.json").read_text())
                encode(out, rep["fps"])
                rep["status"] = "complete"
                (out / "render.json").write_text(json.dumps(rep, indent=2))
            print(f"done {fam}/{smp} in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
