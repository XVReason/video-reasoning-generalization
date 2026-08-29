#!/usr/bin/env python3
"""Merge two Wan2.2 LoRA adapters offline into a single adapter file.

Wan2.2-I2V-A14B is a dual-expert MoE: every merge has to be done twice, once for the
high_noise DiT and once for the low_noise DiT, and both halves must use identical settings
or the two experts disagree about what the merged skill is.

Why merge offline at all: the existing 3:7 "blend" is done at load time by calling
load_lora twice with different alphas, which computes W0 + a1*B1A1 + a2*B2A2 -- i.e. exactly
task arithmetic. LoRA-LEGO and RobustMerge cannot be expressed that way; they rebuild the A
and B factors themselves, so they need a real merged .safetensors that is then loaded with
alpha=1.0.

Methods
  concat  Exact, lossless: A=[a1*A1; a2*A2], B=[B1, B2]. Reproduces the load-time blend
          bit-for-bit at rank r1+r2. Not a research baseline -- it is the correctness
          reference used by verify_merge.py, and the upper bound the low-rank methods
          approximate.
  lego / robustmerge -- see the module docstrings; implemented against their reference code.
"""
import argparse, json, os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

A_SUF = ".lora_A.default.weight"
B_SUF = ".lora_B.default.weight"


def module_names(sd):
    names = sorted(k[: -len(A_SUF)] for k in sd if k.endswith(A_SUF))
    missing = [n for n in names if n + B_SUF not in sd]
    if missing:
        raise ValueError(f"{len(missing)} modules have lora_A but no lora_B, e.g. {missing[:3]}")
    return names


def load_pair(p1, p2):
    sd1, sd2 = load_file(p1), load_file(p2)
    n1, n2 = module_names(sd1), module_names(sd2)
    if n1 != n2:
        only1, only2 = set(n1) - set(n2), set(n2) - set(n1)
        raise ValueError(f"module sets differ: {len(only1)} only in A, {len(only2)} only in B")
    return sd1, sd2, n1


def merge_concat(A1, B1, A2, B2, s1, s2, **kw):
    return torch.cat([s1 * A1, s2 * A2], dim=0), torch.cat([B1, B2], dim=1)


def merge_lego(A1, B1, A2, B2, s1, s2, rank=None, seed=0, **kw):
    """LoRA-LEGO (Zhao et al., ICLR 2025), arXiv 2409.16167.

    Per the paper: (1) every rank of every LoRA becomes a Minimal Semantic Unit
    s_i = [a_i, b_i] -- row i of A concatenated with column i of B; (2) K-means the pooled
    MSUs into k clusters, k being the merged rank; (3) rebuild A'/B' from the centroids.

    Two scalings from Sec 3.2, both required (the ablation shows either alone is worse than
    both):
      * parameter reweighting -- a centroid is shorter than its members (triangle
        inequality), so rescale it to the members' mean norm. The paper specifies the
        INFINITY norm here, not L2.
      * output reweighting by sqrt(r)/sqrt(k) -- merged rank k inflates output variance
        (Thm 3.1). Folded into A' so the adapter stays a plain LoRA at load time.

    Target rank: the paper's default is k = 2r, but that default was set while merging
    p ~ 7-8 LoRAs, where the pool holds p*r MSUs and k = 2r still forces real clustering.
    Here p = 2, so the pool holds exactly 2r = 64 MSUs and k = 2r = 64 would give every MSU
    its own cluster -- no clustering, centroids equal to their single member, parameter
    reweighting a no-op, and the whole method degenerating into concatenation rescaled by
    sqrt(r/2r). So k defaults to r here: it is the smallest k that actually clusters, and it
    keeps the merged adapter at the same rank (and inference cost) as every other row in the
    comparison. Pass --rank 64 to reproduce the degenerate paper default.
    """
    r, din = A1.shape
    dout = B1.shape[0]
    k = rank or r

    # MSU pool: 2r units of dimension din+dout. s1/s2 default to 1.0 for this method --
    # LEGO's own reweighting sets the output scale, so pre-scaling the sources would
    # double-count it.
    pool = torch.cat([
        torch.cat([s1 * A1, (s1 * B1).T], dim=1),
        torch.cat([s2 * A2, (s2 * B2).T], dim=1),
    ], dim=0)

    from sklearn.cluster import KMeans
    lab = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(pool.numpy())
    lab = torch.from_numpy(lab)

    cent = torch.zeros(k, pool.shape[1], dtype=pool.dtype)
    member_inf = pool.abs().amax(dim=1)                     # ||s_i||_inf
    for c in range(k):
        m = lab == c
        if not m.any():                                     # KMeans can strand a cluster
            continue
        mu = pool[m].mean(dim=0)
        n_mu = mu.abs().amax()
        if n_mu > 0:
            mu = mu * (member_inf[m].mean() / n_mu)         # parameter reweighting
        cent[c] = mu

    A = cent[:, :din].contiguous()
    B = cent[:, din:].T.contiguous()
    return A * (r ** 0.5 / k ** 0.5), B                     # output reweighting


def _trim(W, mask_ratio):
    """Keep the top `mask_ratio` fraction of entries of each task's tensor by magnitude."""
    T, d1, d2 = W.shape
    flat = W.reshape(T, d1 * d2)
    kth, _ = flat.abs().kthvalue(int(d1 * d2 * (1 - mask_ratio)), dim=1, keepdim=True)
    mask = (flat.abs() >= kth).reshape(T, d1, d2)
    return mask * W


def merge_robustmerge(A1, B1, A2, B2, s1, s2, mask_ratio=0.2, att_ratio=0.2,
                      fuse_weight=2.0, **kw):
    """RobustMerge (Zeng et al., NeurIPS 2025 Spotlight), arXiv 2502.17159.

    Transcribed from the official implementation, llava/model/builder.py L245-274. Per
    module: trim each task's A and B to their top-20% entries by magnitude, then derive a
    PER-RANK scaling coefficient from how much absolute mass the trim removed from A --

        s = sum|A| / sum|trim(A)|   (per rank, so large s == a diffuse, small-singular-value
                                     direction that is fragile under merging)

    and floor the bottom 80% of those coefficients at the 80th-percentile value (their
    quantile-based `clamp(s, 1-att_ratio, 0)`). A is summed with a flat weight; B is
    combined weighted by s and normalised by sum(s) -- this is the "complementary parameter
    adaptation" that compensates the gap between stark singular values.

    Hyperparameters are the reference defaults. NOTE they were tuned for T=8 tasks; here
    T=2, and fuse_weight is a constant 2.0 in the reference regardless of T, so the merged
    delta is NOT automatically scale-matched to a 0.5/0.5 average. verify_merge.py reports
    the resulting magnitude -- read it rather than assuming.
    """
    A = torch.stack([s1 * A1, s2 * A2], dim=0)              # (T, r, din)
    B = torch.stack([s1 * B1, s2 * B2], dim=0)              # (T, dout, r)

    trim_A, trim_B = _trim(A, mask_ratio), _trim(B, mask_ratio)

    s_vec = A.abs().sum(dim=-1) / trim_A.abs().sum(dim=-1).clamp_min(1e-12)   # (T, r)
    # reference `clamp`: quantile floor along the rank dim, ceiling = max (a no-op)
    srt, _ = torch.sort(s_vec, dim=1)
    lo = srt[:, int(s_vec.shape[1] * (1 - att_ratio))].unsqueeze(1)
    hi = srt[:, -1].unsqueeze(1)
    scale = torch.clamp(s_vec, lo, hi)                       # (T, r)

    A_m = (fuse_weight * trim_A).sum(dim=0)
    w = scale.unsqueeze(1)                                   # (T, 1, r)
    B_m = (fuse_weight * w * trim_B).sum(dim=0) / w.sum(dim=0).clamp_min(1e-12)
    return A_m, B_m


METHODS = {"concat": merge_concat, "lego": merge_lego, "robustmerge": merge_robustmerge}

# concat reproduces the load-time 0.5/0.5 blend, so it needs those scales. The two research
# methods set their own output scale internally (LEGO via its dual reweighting, RobustMerge
# via fuse_weight/sum(scale)), so feeding them pre-halved adapters would apply the averaging
# twice.
DEFAULT_SCALES = {"concat": (0.5, 0.5), "lego": (1.0, 1.0), "robustmerge": (1.0, 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--lora1", required=True, help="first adapter (.safetensors)")
    ap.add_argument("--lora2", required=True)
    ap.add_argument("--out", required=True)
    # Scales exist even for the "ratio-free" methods: two adapters summed at 1.0 each give a
    # delta twice the magnitude of the 0.5/0.5 blend they are being compared against, which
    # would confound the merging algorithm with a plain strength change. Default to the
    # averaging convention (0.5/0.5) that the existing blend* configs use.
    ap.add_argument("--scale1", type=float, default=None)
    ap.add_argument("--scale2", type=float, default=None)
    ap.add_argument("--rank", type=int, default=None, help="target rank for low-rank methods")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="modules merged concurrently")
    args = ap.parse_args()

    d1, d2 = DEFAULT_SCALES[args.method]
    if args.scale1 is None:
        args.scale1 = d1
    if args.scale2 is None:
        args.scale2 = d2

    torch.manual_seed(args.seed)
    sd1, sd2, names = load_pair(args.lora1, args.lora2)
    fn = METHODS[args.method]

    # Modules are independent, and LEGO runs a k-means per module (n_init=10 on 2r points in
    # d_in+d_out dims), which dominates wall-clock at ~2 s/module single-process. Results are
    # unchanged by the parallelism: KMeans gets a fixed random_state, so each module's output
    # depends only on its own inputs and the seed.
    def one(n):
        A1, B1 = sd1[n + A_SUF].float(), sd1[n + B_SUF].float()
        A2, B2 = sd2[n + A_SUF].float(), sd2[n + B_SUF].float()
        return fn(A1, B1, A2, B2, args.scale1, args.scale2, rank=args.rank, seed=args.seed)

    out = {}
    ranks = set()
    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(one, names))
    else:
        results = [one(n) for n in names]
    for n, (A, B) in zip(names, results):
        ranks.add(A.shape[0])
        out[n + A_SUF] = A.to(sd1[n + A_SUF].dtype).contiguous()
        out[n + B_SUF] = B.to(sd1[n + B_SUF].dtype).contiguous()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    meta = {"merge_method": args.method, "lora1": args.lora1, "lora2": args.lora2,
            "scale1": str(args.scale1), "scale2": str(args.scale2),
            "target_rank": str(args.rank), "seed": str(args.seed),
            "n_modules": str(len(names)), "out_ranks": json.dumps(sorted(ranks))}
    save_file(out, args.out, metadata=meta)
    print(f"{args.method}: {len(names)} modules, rank(s) {sorted(ranks)} -> {args.out}")


if __name__ == "__main__":
    main()
