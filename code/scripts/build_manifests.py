"""Emit a per-clip manifest for every XVReason subset, carrying the UPSTREAM identifier.

A manifest is what lets us release the parts of the dataset whose pixels we are not allowed
to redistribute: the user re-downloads the source from its owner and re-runs our scripts.
Every row therefore has to name the upstream artifact precisely enough to fetch it -- a COCO
image id, a YouTube video id, a DL3DV scene hash, an HM3D scene id, a DROID episode path.

Point XVREASON_ROOT at a directory holding the subset folders; only their prompts.jsonl
files are read, so this runs without a local copy of the video.
"""
import argparse, collections, csv, json, os, random, re

XV = os.environ.get("XVREASON_ROOT", "./XVReason")
COCO_LIC = os.environ.get("COCO_LICENSE_CSV", "./image_licenses.csv")
OUT = os.environ.get("MANIFEST_OUT", "./manifests")

# COCO license ids -> can the pixels be re-hosted by us?
#   3 = CC BY-NC-ND, 6 = CC BY-ND  -> NoDerivatives: our clips ARE derivatives, so no.
#   1,2 = NC        -> may be re-hosted for non-commercial use only.
#   5   = CC BY-SA  -> re-hostable, but the SA term propagates to whatever contains it.
#   4,7,8           -> re-hostable with attribution.
# Release decision (2026-08-28): no COCO pixels are published at all. Users rebuild every
# perception clip from their own COCO download plus the per-sample parameters in
# perception/*/samples.jsonl, which is exact for 5 of 6 tasks (see RELEASE_CHECKLIST.md).
# This column therefore records only whether a clip would ALSO be safe to mirror as video,
# should a convenience bundle be added later.
#   3 = CC BY-NC-ND, 6 = CC BY-ND -> NoDerivatives, and our clips are derivatives.
#   1,2 = NonCommercial. 5 = ShareAlike, which would propagate to the bundle.
POLICY = {"1": "manifest-only", "2": "manifest-only", "3": "manifest-only",
          "4": "manifest-only+mirrorable", "5": "manifest-only",
          "6": "manifest-only", "7": "manifest-only+mirrorable",
          "8": "manifest-only+mirrorable"}


def rows(subset):
    with open(os.path.join(XV, subset, "prompts.jsonl")) as f:
        for i, line in enumerate(f):
            yield i, json.loads(line)["video_path"]


def perception():
    lic = {}
    for r in csv.DictReader(open(COCO_LIC)):
        lic[int(r["image_id"])] = r
    out = []
    for i, vp in rows("perception"):
        task = vp.split("/")[1]
        m = re.search(r"(\d{12})", vp)
        # Every perception clip is a degradation of exactly one COCO image; an unmatched row
        # would be a clip we cannot attribute, which is a release blocker, not a warning.
        if not m:
            raise SystemExit(f"perception line {i}: no COCO image id in {vp}")
        iid = int(m.group(1))
        r = lic.get(iid)
        if r is None:
            raise SystemExit(f"perception line {i}: COCO image {iid} not in the license map")
        out.append(dict(idx=i, video_path=vp, task=task, upstream="coco2017",
                        upstream_id=iid, upstream_split=r["split"],
                        license_id=r["license_id"], license_name=r["license_name"],
                        source_url=r["flickr_url"], policy=POLICY[r["license_id"]]))
    return out, ["idx", "video_path", "task", "upstream", "upstream_id", "upstream_split",
                 "license_id", "license_name", "source_url", "policy"]


def simulation():
    """The paper's "Simulation" domain. On disk this subset is called `worldsim`;
    the HM3D/MP3D tree also called `simulation` is NOT released (its rows were dropped
    from the paper), so the release name is free and matching the paper is the clearer choice."""
    out = []
    for i, vp in rows("worldsim"):
        p = vp.split("/")
        if p[0] == "spatialvid":
            # spatialvid/videos/group_0050/<uuid>.mp4
            src, uid, extra = "spatialvid-hq", p[3][:-4], p[2]
        elif p[1] == "RealEstate10K":
            # realcam/RealEstate10K/<split>/<youtube_id>/<clip>.mp4 -- Google ships URLs only,
            # so the YouTube id IS the deliverable.
            src, uid, extra = "realestate10k", p[3], f"{p[2]}/{p[4][:-4]}"
        elif p[1] == "DL3DV-10K":
            # realcam/DL3DV-10K/<subset>/<scene_hash>_<n>.mp4
            stem = p[3][:-4]
            src, uid, extra = "dl3dv-10k", stem.rsplit("_", 1)[0], f"{p[2]}/{stem}"
        else:
            raise SystemExit(f"worldsim line {i}: unrecognised source in {vp}")
        out.append(dict(idx=i, video_path=vp, upstream=src, upstream_id=uid, upstream_extra=extra,
                        policy="manifest-only"))
    return out, ["idx", "video_path", "upstream", "upstream_id", "upstream_extra", "policy"]


ROVIDX_SAMPLE = 100_000
ROVIDX_SEED = 42


def rovidx():
    """RoVid-X, id list only -- a random 100k draw from the 500k quality-filtered pool.

    The paper trains on a random sample of this size, so any seeded draw is a faithful
    instance of what it describes; recording the seed is what makes the published list itself
    reproducible rather than an arbitrary artifact. The idiom matches how every other subset
    in this project was sampled (build_vbvr_embodied_rovidx_mix.py).

    The ids are RoVid-X's own filenames, so one row is enough to fetch the clip upstream.
    """
    entries = []
    path = os.environ.get("ROVIDX_PROMPTS", "./RoVidX_filtered/prompts.jsonl")
    with open(path) as f:
        for i, line in enumerate(f):
            entries.append((i, json.loads(line)["video_path"]))
    n = int(os.environ.get("ROVIDX_SAMPLE", ROVIDX_SAMPLE))
    seed = os.environ.get("ROVIDX_SEED", str(ROVIDX_SEED))
    if n > len(entries):
        raise SystemExit(f"rovidx: asked for {n} but the pool holds {len(entries)}")
    # Sorted after sampling so the CSV diffs cleanly; the draw is the sampled set, not its order.
    drawn = sorted(random.Random(f"{seed}:rovidx").sample(entries, n))
    return ([dict(idx=i, video_path=vp, upstream="rovid-x",
                  upstream_id=vp.split("/")[-1][:-4], policy="id-list-only",
                  pool_size=len(entries), seed=seed)
             for i, vp in drawn],
            ["idx", "video_path", "upstream", "upstream_id", "policy", "pool_size", "seed"])


def embodied():
    out = []
    for i, vp in rows("embodied"):
        p = vp.split("/")
        if p[0] == "droid":
            # droid/<lab>/<uuid>/<timestamp>/<episode>.mp4
            out.append(dict(idx=i, video_path=vp, upstream="droid", upstream_id="/".join(p[1:]),
                            group=p[1], policy="redistributable"))
        elif p[0] == "robotwin":
            # robotwin/<task>/<embodiment_config>/video/<episode>.mp4
            out.append(dict(idx=i, video_path=vp, upstream="robotwin2", upstream_id="/".join(p[1:]),
                            group=p[1], policy="redistributable"))
        else:
            raise SystemExit(f"embodied line {i}: unrecognised source in {vp}")
    return out, ["idx", "video_path", "upstream", "upstream_id", "group", "policy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="*",
                    default=["perception", "simulation", "embodied", "rovidx"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    builders = dict(perception=perception, simulation=simulation,
                    embodied=embodied, rovidx=rovidx)
    for name in args.subsets:
        data, cols = builders[name]()
        path = os.path.join(OUT, f"{name}_manifest.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
        pol = collections.Counter(r["policy"] for r in data)
        up = collections.Counter(r["upstream"] for r in data)
        print(f"{name}: {len(data)} clips -> {path}")
        print("   upstream:", dict(up))
        print("   policy  :", dict(pol))


if __name__ == "__main__":
    main()
