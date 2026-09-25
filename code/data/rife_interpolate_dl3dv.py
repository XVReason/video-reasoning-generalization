"""Interpolate the 8 fps DL3DV-10K clips of the Simulation split up to 16 fps with RIFE v4.26.

Run after fetch_simulation.py, on the tree it wrote. DL3DV is the only Simulation source
below 16 fps (verified: 200/200 sampled clips at exactly 8.0 fps); everything else is >= 23 fps and only needs subsampling, which the training
dataloader already does. Interpolation inserts one synthesized frame between every adjacent
pair (N -> 2N-1 frames) and re-encodes at 16 fps, so wall-clock duration is preserved.

By default the 16 fps clips replace the 8 fps ones in place (the originals are kept as
`<clip>.8fps.mp4`), so the tree is ready for training as-is; pass --output_dir to write a
separate tree instead. Already-finished outputs are skipped, so the script is resumable and shardable across GPUs via --shard/--num_shards.

RIFE v4.26: clone https://github.com/hzwer/Practical-RIFE, put the v4.26 `train_log/` in it,
and point RIFE_DIR at the clone.

Pick the GPU with CUDA_VISIBLE_DEVICES, not a device index: the vendored RIFE code
(model/warplayer.py, train_log/IFNet_HDv3.py) hardcodes a module-level `cuda:0`, so any
other index makes the warp grid land on the wrong device.

  CUDA_VISIBLE_DEVICES=0 RIFE_DIR=./Practical-RIFE \
      python code/data/rife_interpolate_dl3dv.py --root ./simulation --shard 0 --num_shards 8
"""
import argparse
import json
import os
import sys

import imageio
import numpy as np
import torch
import torch.nn.functional as F

RIFE_DIR = os.environ.get("RIFE_DIR", "./Practical-RIFE")
DL3DV_PREFIX = "realcam/DL3DV-10K"


def load_rife(device):
    sys.path.insert(0, RIFE_DIR)
    from train_log.IFNet_HDv3 import IFNet

    flownet = IFNet()
    state = torch.load(os.path.join(RIFE_DIR, "train_log", "flownet.pkl"), map_location="cpu")
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = flownet.load_state_dict(state, strict=False)
    if any(not k.startswith("caltime") for k in missing):
        raise RuntimeError(f"RIFE weights do not match the architecture: missing={missing[:5]}")
    flownet.eval().to(device)
    return flownet


@torch.no_grad()
def interpolate_pair(flownet, frame0, frame1, device):
    """Synthesize the midpoint frame between two uint8 HWC frames."""
    h, w = frame0.shape[:2]
    # RIFE's pyramid needs both sides divisible by 64.
    ph, pw = ((h - 1) // 64 + 1) * 64, ((w - 1) // 64 + 1) * 64

    def to_tensor(frame):
        t = torch.from_numpy(frame).to(device).permute(2, 0, 1).float()[None] / 255.0
        return F.pad(t, (0, pw - w, 0, ph - h), mode="replicate")

    imgs = torch.cat((to_tensor(frame0), to_tensor(frame1)), 1)
    _, _, merged = flownet(imgs, timestep=0.5, scale_list=[16, 8, 4, 2, 1])
    out = merged[-1][0, :, :h, :w]
    return (out.clamp(0, 1) * 255.0).byte().permute(1, 2, 0).cpu().numpy()


def process_clip(flownet, src, dst, device, target_fps):
    reader = imageio.get_reader(src)
    meta = reader.get_meta_data()
    frames = [f for f in reader]
    reader.close()
    if len(frames) < 2:
        raise ValueError(f"{src}: only {len(frames)} frames")

    out_frames = []
    for i in range(len(frames) - 1):
        out_frames.append(frames[i])
        out_frames.append(interpolate_pair(flownet, frames[i], frames[i + 1], device))
    out_frames.append(frames[-1])

    tmp = dst + ".partial.mp4"
    writer = imageio.get_writer(tmp, fps=target_fps, codec="libx264",
                               quality=8, macro_block_size=1)
    for frame in out_frames:
        writer.append_data(np.asarray(frame))
    writer.close()
    os.replace(tmp, dst)          # atomic: a half-written file is never seen as done
    return len(frames), len(out_frames), meta.get("fps")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="the tree fetch_simulation.py wrote")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="write a separate tree here instead of replacing clips in place")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Leave as 'cuda' and select the GPU with CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--target_fps", type=int, default=16)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Process at most N clips (smoke test).")
    args = parser.parse_args()

    with open(os.path.join(args.root, "prompts.jsonl")) as f:
        paths = [json.loads(line)["video_path"] for line in f]
    paths = [p for p in paths if p.startswith(DL3DV_PREFIX)][args.shard::args.num_shards]
    if args.limit:
        paths = paths[:args.limit]

    device = torch.device(args.device)
    flownet = load_rife(device)
    print(f"[shard {args.shard}/{args.num_shards}] {len(paths)} DL3DV clips on {device}", flush=True)

    done = failed = 0
    for n, rel in enumerate(paths):
        src = os.path.join(args.root, rel)
        if args.output_dir:
            dst = os.path.join(args.output_dir, rel)
            if os.path.exists(dst):
                done += 1
                continue
        else:
            dst, orig = src, src[:-len(".mp4")] + ".8fps.mp4"
            if os.path.exists(orig):              # already interpolated in place
                done += 1
                continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            if args.output_dir:
                n_in, n_out, fps = process_clip(flownet, src, dst, device, args.target_fps)
            else:
                tmp = src + ".16fps.mp4"
                n_in, n_out, fps = process_clip(flownet, src, tmp, device, args.target_fps)
                os.replace(src, orig)
                os.replace(tmp, src)
            done += 1
            if n % 200 == 0:
                print(f"  [{n}/{len(paths)}] {rel}: {n_in}@{fps} -> {n_out}@{args.target_fps}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"  FAILED {rel}: {exc}", flush=True)
    print(f"[shard {args.shard}] done={done} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
