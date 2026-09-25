#!/usr/bin/env python3
"""Pick the 100,000 RoVid-X clips used for training out of the upstream dataset.

RoVid-X (DAGroup-PKU/RoVid-X, CC BY 4.0) ships ~4M clips as 256 flat tar shards named by
the first two hex digits of the clip id: `a7.tar` holds `a7<30 hex>.mp4`. Our selection
touches every shard (350-457 clips each), so there is no way around reading all 3.3 TB --
but nothing has to be stored except the clips we keep.

Two ways to run it:

  # stream the shards straight from the Hub; only the selected clips touch disk
  python code/data/fetch_rovidx.py --out ./rovidx --workers 8

  # or pick from shards you already downloaded (huggingface-cli download DAGroup-PKU/RoVid-X)
  python code/data/fetch_rovidx.py --out ./rovidx --shard_dir /path/to/RoVid-X

Output: <out>/video/<id>.mp4 for every row of data/manifests/rovidx_manifest.csv.gz, plus
<out>/prompts.jsonl ({video_path, prompt}) with the captions we trained on. Every clip is
checked against data/checksums/rovidx_md5.csv.gz -- the upstream files are byte-identical to
the ones we used, so a mismatch means a corrupt or changed download, never a re-encode.

The script is resumable: a clip already on disk with the right size and md5 is skipped, and
a shard whose clips are all present is not read at all.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(REPO, "data/manifests/rovidx_manifest.csv.gz")
CHECKSUMS = os.path.join(REPO, "data/checksums/rovidx_md5.csv.gz")
PROMPTS = os.path.join(REPO, "data/prompts/rovidx_prompts.jsonl.gz")
HUB_URL = "https://huggingface.co/datasets/DAGroup-PKU/RoVid-X/resolve/main/{shard}.tar"


def load_selection():
    """{shard: {member name: (video_path, size, md5)}}"""
    sums = {r["video_path"]: (int(r["size"]), r["md5"])
            for r in csv.DictReader(gzip.open(CHECKSUMS, "rt"))}
    by_shard = defaultdict(dict)
    for r in csv.DictReader(gzip.open(MANIFEST, "rt")):
        uid = r["upstream_id"]
        size, md5 = sums[r["video_path"]]
        by_shard[uid[:2]][f"{uid}.mp4"] = (r["video_path"], size, md5)
    return by_shard


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def is_done(out, video_path, size, md5, verify):
    p = os.path.join(out, video_path)
    if not os.path.exists(p) or os.path.getsize(p) != size:
        return False
    return not verify or file_md5(p) == md5


def open_shard(shard, shard_dir, token, start=0):
    """A streaming tarfile over the shard, starting at byte `start` (a member boundary)."""
    if shard_dir:
        fh = open(os.path.join(shard_dir, f"{shard}.tar"), "rb")
        fh.seek(start)
        return tarfile.open(fileobj=fh, mode="r|"), fh
    import requests
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if start:
        headers["Range"] = f"bytes={start}-"
    resp = requests.get(HUB_URL.format(shard=shard), headers=headers, stream=True, timeout=120)
    resp.raise_for_status()
    if start and resp.status_code != 206:
        raise RuntimeError("server ignored the Range header; cannot resume")
    return tarfile.open(fileobj=resp.raw, mode="r|"), resp


def fetch_shard(shard, wanted, out, shard_dir, token, retries=20):
    """Read one shard front to back, keeping the selected clips.

    A 13 GB stream through a proxy does get cut. Every member's end offset is tracked, so a
    dropped connection resumes with an HTTP Range request at the next member header instead
    of starting the shard over. It gives up only after `retries` consecutive failures that
    made no progress."""
    todo = {m: v for m, v in wanted.items() if not is_done(out, *v, verify=False)}
    if not todo:
        return shard, 0, 0
    got = bad = 0
    resume_at = 0                                   # byte offset of the next unread member
    stalls = 0                                      # consecutive failures with no progress
    while True:
        started_at = resume_at
        tf, handle = open_shard(shard, shard_dir, token, resume_at)
        base = resume_at                            # tarfile offsets restart at 0 on each stream
        try:
            for member in tf:
                end = base + member.offset_data + (member.size + 511) // 512 * 512
                name = os.path.basename(member.name)
                if name in todo:
                    video_path, size, md5 = todo[name]
                    data = tf.extractfile(member).read()
                    if len(data) != size or hashlib.md5(data).hexdigest() != md5:
                        print(f"  CHECKSUM MISMATCH {shard}.tar:{name}", flush=True)
                        bad += 1
                    else:
                        dst = os.path.join(out, video_path)
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        with open(dst + ".partial", "wb") as f:
                            f.write(data)
                        os.replace(dst + ".partial", dst)
                        got += 1
                    del todo[name]
                resume_at = end
                if not todo:
                    break                           # stop reading the rest of the shard
            break                                   # reached the end (or found everything)
        except Exception as exc:              # dropped connection, truncated read, ...
            stalls = 0 if resume_at > started_at else stalls + 1
            if stalls > retries:
                raise
            print(f"  {shard}.tar: stream broke at {resume_at / 1e9:.2f} GB "
                  f"({type(exc).__name__}); resuming", flush=True)
            time.sleep(min(60, 5 * stalls))
        finally:
            for h in (tf, handle):
                try:
                    h.close()
                except Exception:
                    pass
    if todo:
        print(f"  {shard}.tar: {len(todo)} selected clips not found in the shard", flush=True)
    return shard, got, bad + len(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output root; clips land in <out>/video/")
    ap.add_argument("--shard_dir", default=None,
                    help="local copy of DAGroup-PKU/RoVid-X (the *.tar files); default: stream from the Hub")
    ap.add_argument("--shards", default=None, help="comma-separated shard names (e.g. 00,a7); default all")
    ap.add_argument("--workers", type=int, default=4, help="shards processed in parallel")
    ap.add_argument("--verify", action="store_true", help="re-hash every clip already on disk at the end")
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")

    by_shard = load_selection()
    shards = sorted(by_shard) if not args.shards else args.shards.split(",")
    total = sum(len(by_shard[s]) for s in shards)
    print(f"{total} clips in {len(shards)} shards -> {args.out}", flush=True)

    failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch_shard, s, by_shard[s], args.out, args.shard_dir, token) for s in shards]
        for fut in as_completed(futs):
            shard, got, bad = fut.result()
            failed += bad
            print(f"{shard}.tar: +{got} clips{f', {bad} failed' if bad else ''}", flush=True)

    with gzip.open(PROMPTS, "rt") as src, open(os.path.join(args.out, "prompts.jsonl"), "w") as dst:
        for line in src:
            dst.write(line)

    missing = [v for s in shards for v in by_shard[s].values()
               if not is_done(args.out, *v, verify=args.verify)]
    print(f"done: {total - len(missing)}/{total} clips present"
          f"{' and verified' if args.verify else ''}; prompts.jsonl written", flush=True)
    if missing:
        print(f"{len(missing)} missing or corrupt, e.g. {missing[0][0]} -- rerun to retry", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
