#!/usr/bin/env python3
"""Pick the 62,446 Simulation clips out of SpatialVID-HQ and RealCam-Vid.

Every row of data/manifests/simulation_manifest.csv.gz names its upstream file, and the
output tree reproduces our `video_path` exactly, so the captions in
Zane-QIU/XVReason-Simulation/prompts.jsonl line up without any remapping:

  source          clips   upstream file                                   member
  spatialvid-hq   33,058  SpatialVID/SpatialVID-HQ  videos/<group>.tar.gz  <uuid>.mp4
  realestate10k   25,259  MuteApo/RealCam-Vid       zip/RealEstate10K/<youtube id>.zip
                                                     RealEstate10K/<split>/<youtube id>/<clip>.mp4
  dl3dv-10k        4,129  MuteApo/RealCam-Vid       zip/DL3DV-10K/<nK>.zip
                                                     DL3DV-10K/<nK>/<scene hash>_<k>.mp4

Both upstreams are gated or licence-bound: accept SpatialVID-HQ's terms on the Hub and the
DL3DV-10K Term of Use first, then export HF_TOKEN. RealCam-Vid zips are read with HTTP range
requests, so only the selected members are downloaded (not the 8 GB DL3DV zips).

  python code/data/fetch_simulation.py --out ./simulation --workers 16
  python code/data/fetch_simulation.py --out ./simulation --sources dl3dv-10k
  # with local copies of the upstream repos instead of the Hub:
  python code/data/fetch_simulation.py --out ./simulation \
      --spatialvid_dir /data/SpatialVID-HQ --realcam_dir /data/RealCam-Vid

Then interpolate the 8 fps DL3DV clips to 16 fps (the only source below the training rate):

  CUDA_VISIBLE_DEVICES=0 python code/data/rife_interpolate_dl3dv.py --root ./simulation

Clips are checked against data/checksums/simulation_md5.csv.gz. RealCam-Vid members are
byte-identical to the files we trained on (verified), so a mismatch there is a bad download.
For SpatialVID-HQ, a mismatch is reported but the clip is kept: its tars could not be
re-checked against upstream after release, and a re-packed upstream would change bytes
without changing content.
"""
import argparse
import csv
import gzip
import hashlib
import io
import os
import sys
import tarfile
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(REPO, "data/manifests/simulation_manifest.csv.gz")
CHECKSUMS = os.path.join(REPO, "data/checksums/simulation_md5.csv.gz")
HUB = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
SPATIALVID_REPO = "SpatialVID/SpatialVID-HQ"
REALCAM_REPO = "MuteApo/RealCam-Vid"
PROMPTS_REPO = "Zane-QIU/XVReason-Simulation"
SOURCES = ("spatialvid-hq", "realestate10k", "dl3dv-10k")


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file over HTTP range requests (for zipfile)."""

    def __init__(self, session, url):
        self.session, self.pos = session, 0
        head = session.head(url, allow_redirects=True, timeout=120)
        head.raise_for_status()
        self.url, self.size = head.url, int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"},
                             timeout=300)
        r.raise_for_status()
        buf[:len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


def session():
    import requests
    s = requests.Session()
    if os.environ.get("HF_TOKEN"):
        s.headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    return s


def load_jobs(sources):
    """{(source, container): {member name: (video_path, size, md5)}}"""
    sums = {r["video_path"]: (int(r["size"]), r["md5"])
            for r in csv.DictReader(gzip.open(CHECKSUMS, "rt"))}
    jobs = defaultdict(dict)
    for r in csv.DictReader(gzip.open(MANIFEST, "rt")):
        src, vp = r["upstream"], r["video_path"]
        if src not in sources:
            continue
        if src == "spatialvid-hq":
            container = f"videos/{r['upstream_extra']}.tar.gz"
            member = f"{r['upstream_id']}.mp4"                  # matched by basename
        elif src == "realestate10k":
            container = f"zip/RealEstate10K/{r['upstream_id']}.zip"
            member = vp[len("realcam/"):]
        else:
            container = f"zip/DL3DV-10K/{r['upstream_extra'].split('/')[0]}.zip"
            member = vp[len("realcam/"):]
        jobs[(src, container)][member] = (vp,) + sums[vp]
    return jobs


def present(out, video_path, size):
    p = os.path.join(out, video_path)
    orig = p[:-len(".mp4")] + ".8fps.mp4"          # DL3DV after in-place RIFE interpolation
    if os.path.exists(orig):
        p = orig
    return os.path.exists(p) and os.path.getsize(p) == size


def write(out, video_path, data):
    dst = os.path.join(out, video_path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".partial", "wb") as f:
        f.write(data)
    os.replace(dst + ".partial", dst)


def check(src, member, data, size, md5, strict):
    if len(data) == size and hashlib.md5(data).hexdigest() == md5:
        return True
    print(f"  checksum mismatch ({src}) {member}{'' if strict else ' -- kept'}", flush=True)
    return not strict


def fetch_zip(job, wanted, out, realcam_dir):
    src, container = job
    local = os.path.join(realcam_dir, container) if realcam_dir else None
    fh = open(local, "rb") if local else io.BufferedReader(
        RangeFile(session(), HUB.format(repo=REALCAM_REPO, path=container)), 1 << 20)
    got = bad = 0
    with zipfile.ZipFile(fh) as z:
        names = set(z.namelist())
        for member, (vp, size, md5) in wanted.items():
            if member not in names:
                print(f"  not in {container}: {member}", flush=True)
                bad += 1
                continue
            data = z.read(member)
            if check(src, member, data, size, md5, strict=True):
                write(out, vp, data)
                got += 1
            else:
                bad += 1
    return got, bad


def fetch_tar(job, wanted, out, spatialvid_dir):
    src, container = job
    by_name = {os.path.basename(m): v for m, v in wanted.items()}
    if spatialvid_dir:
        group_dir = os.path.join(spatialvid_dir, container[:-len(".tar.gz")])
        if os.path.isdir(group_dir):                  # already extracted
            got = 0
            for name, (vp, size, md5) in by_name.items():
                p = os.path.join(group_dir, name)
                if os.path.exists(p):
                    data = open(p, "rb").read()
                    check(src, name, data, size, md5, strict=False)
                    write(out, vp, data)
                    got += 1
            return got, len(by_name) - got
        tf, resp = tarfile.open(os.path.join(spatialvid_dir, container), mode="r|gz"), None
    else:
        resp = session().get(HUB.format(repo=SPATIALVID_REPO, path=container), stream=True, timeout=300)
        resp.raise_for_status()
        tf = tarfile.open(fileobj=resp.raw, mode="r|gz")
    got = 0
    try:
        for m in tf:
            name = os.path.basename(m.name)
            if name in by_name:
                vp, size, md5 = by_name.pop(name)
                data = tf.extractfile(m).read()
                check(src, name, data, size, md5, strict=False)
                write(out, vp, data)
                got += 1
                if not by_name:
                    break
    finally:
        tf.close()
        if resp is not None:
            resp.close()
    for name in by_name:
        print(f"  not in {container}: {name}", flush=True)
    return got, len(by_name)


def with_retries(fn, job, wanted, out, local_dir, tries=5):
    """A read timeout on one upstream file should not cost a whole rerun: retry it, keeping
    whatever members already landed (present() skips them on the next attempt)."""
    import time
    for attempt in range(tries):
        try:
            return fn(job, wanted, out, local_dir)
        except Exception as exc:
            if attempt == tries - 1:
                raise
            print(f"  {job[1]}: {type(exc).__name__}; retry {attempt + 1}/{tries - 1}", flush=True)
            time.sleep(10 * (attempt + 1))
            wanted = {m: v for m, v in wanted.items() if not present(out, v[0], v[1])}


def fetch_prompts(out):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(PROMPTS_REPO, "prompts.jsonl", repo_type="dataset")
    with open(p) as s, open(os.path.join(out, "prompts.jsonl"), "w") as d:
        d.write(s.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default=",".join(SOURCES), help=f"subset of {','.join(SOURCES)}")
    ap.add_argument("--spatialvid_dir", default=None, help="local SpatialVID-HQ (videos/*.tar.gz or extracted)")
    ap.add_argument("--realcam_dir", default=None, help="local RealCam-Vid (zip/...)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N upstream files (smoke test)")
    args = ap.parse_args()

    sources = args.sources.split(",")
    jobs = load_jobs(sources)
    total = sum(len(w) for w in jobs.values())
    todo = {j: {m: v for m, v in w.items() if not present(args.out, v[0], v[1])} for j, w in jobs.items()}
    todo = {j: w for j, w in todo.items() if w}
    if args.limit:
        todo = dict(list(todo.items())[:args.limit])
        jobs = {j: jobs[j] for j in todo}
        total = sum(len(w) for w in jobs.values())
    print(f"{total} clips selected, {sum(len(w) for w in todo.values())} to fetch "
          f"from {len(todo)} upstream files", flush=True)

    failed = done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(with_retries, fetch_tar if j[0] == "spatialvid-hq" else fetch_zip, j, w, args.out,
                          args.spatialvid_dir if j[0] == "spatialvid-hq" else args.realcam_dir): j
                for j, w in todo.items()}
        for fut in as_completed(futs):
            try:
                got, bad = fut.result()
            except Exception as exc:              # keep going; a rerun retries this file
                got, bad = 0, len(todo[futs[fut]])
                print(f"  FAILED {futs[fut][1]}: {exc}", flush=True)
            failed += bad
            done += 1
            if done % 100 == 0 or done == len(futs):
                print(f"[{done}/{len(futs)}] upstream files processed", flush=True)

    fetch_prompts(args.out)
    missing = sum(1 for w in jobs.values() for v in w.values() if not present(args.out, v[0], v[1]))
    print(f"done: {total - missing}/{total} clips present; prompts.jsonl written", flush=True)
    if "dl3dv-10k" in sources:
        print("next: interpolate DL3DV to 16 fps with code/data/rife_interpolate_dl3dv.py", flush=True)
    if missing:
        print(f"{missing} clips missing -- rerun to retry", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
