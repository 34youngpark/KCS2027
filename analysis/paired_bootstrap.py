#!/usr/bin/env python3
"""
Paired shot-level uncertainty for hardware LER differences
==========================================================
All decoders were scored on the same shots, so a difference in LER is a
paired comparison. For every decoder (and every model's checkpoint
average) against a reference (default MWPM) this script reports

  * the LER difference and its 95% paired bootstrap interval over shots
    (within a run), and over PUB blocks / runs (between runs),
  * McNemar's exact-ish test on the discordant shots
    (b = ref right & decoder wrong, c = ref wrong & decoder right).

Input: the .npz files written by `run_hw.py analyze --save-preds`.

  python analysis/paired_bootstrap.py results/hardware/preds/ibm_yonsei_rotatedSurface_*.npz
  python analysis/paired_bootstrap.py results/hardware/preds/*heavyhex*.npz --ref "MWPM" --n-boot 20000

Output: results/hardware/paired_<stem>.csv (one per run) and
        results/hardware/paired_<code>_pooled.csv (all runs, PUB-block bootstrap).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from analysis.preds_io import load_preds, run_id   # noqa: E402

MODELS = ["CNN", "GRAPHTRANSFORMER", "GRAPHMAMBA", "GNN", "GCNII", "GAT",
          "APPNP", "GCN"]


def boot_diff(err_a, err_b, n_boot, rng, blocks=None):
    """95% percentile interval of mean(err_a) - mean(err_b).
    err_*: per-shot error indicator (float, may be fractional for
    checkpoint averages). blocks: list of (start, end) -> resample
    blocks instead of shots."""
    d = err_a - err_b
    n = d.shape[0]
    if blocks is None:
        # resample shots: use the sum of a multinomial draw, memory-light
        stats = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, n, n)
            stats[i] = d[idx].mean()
    else:
        bm = np.array([d[a:b].mean() for a, b in blocks])
        bw = np.array([b - a for a, b in blocks], dtype=float)
        k = len(blocks)
        stats = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, k, k)
            stats[i] = np.average(bm[idx], weights=bw[idx])
    return float(d.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def mcnemar(correct_ref, correct_dec):
    b = int(np.sum(correct_ref & ~correct_dec))   # only decoder wrong
    c = int(np.sum(~correct_ref & correct_dec))   # only ref wrong
    n = b + c
    p = binomtest(min(b, c), n, 0.5).pvalue if n else 1.0
    return b, c, p


def analyse_run(P, ref, n_boot, rng):
    ref_err = (~P.correct(ref)).astype(float)
    ref_ok = P.correct(ref)
    rows = []
    # (a) every single decoder label
    for k in P.labels(generic_only=False, hybrids=True):
        if k == ref:
            continue
        err = (~P.correct(k)).astype(float)
        diff, lo, hi = boot_diff(err, ref_err, n_boot, rng)
        b, c, p = mcnemar(ref_ok, P.correct(k))
        rows.append((k, P.ler(k), diff, lo, hi, b, c, p, "shots"))
    # (b) checkpoint-averaged models (the report's quantity)
    for m in MODELS:
        try:
            cm = P.model_correct(m)
        except KeyError:
            continue
        err = 1.0 - cm
        diff, lo, hi = boot_diff(err, ref_err, n_boot, rng)
        diff_b, lo_b, hi_b = boot_diff(err, ref_err, n_boot, rng, P.pub_bounds)
        rows.append((f"{m} [9-ckpt mean]", float(err.mean()), diff, lo, hi,
                     "", "", "", "shots"))
        rows.append((f"{m} [9-ckpt mean]", float(err.mean()), diff_b, lo_b,
                     hi_b, "", "", "", "PUB blocks"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+", help="preds .npz files (one code)")
    ap.add_argument("--ref", default="MWPM")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=str(_ROOT / "results" / "hardware"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    outdir = Path(args.outdir)
    hdr = ["decoder", "ler", "diff_vs_ref", "ci_lo", "ci_hi",
           "mcnemar_b_only_dec_wrong", "mcnemar_c_only_ref_wrong",
           "mcnemar_p", "resample_unit"]

    runs = [load_preds(f) for f in args.preds]
    for P in runs:
        rows = analyse_run(P, args.ref, args.n_boot, rng)
        out = outdir / f"paired_{P.path.stem}.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
        print(f"\n== {run_id(P.path)}  ref={args.ref} LER {P.ler(args.ref):.4f}")
        for r in rows:
            if r[-1] == "shots" and ("[9-ckpt" in r[0] or "(" not in r[0]):
                sig = "*" if (r[3] > 0 or r[4] < 0) else " "
                print(f"  {r[0]:<32} LER {r[1]:.4f}  diff {r[2]:+.4f} "
                      f"[{r[3]:+.4f}, {r[4]:+.4f}]{sig}")
        print(f"saved -> {out}")

    # pooled over runs: concatenate shots, resample PUB blocks (25 blocks
    # for 5 runs x 5 PUBs) so between-run variation enters the interval
    if len(runs) > 1:
        ref_err = np.concatenate([(~P.correct(args.ref)).astype(float) for P in runs])
        bounds, off = [], 0
        for P in runs:
            bounds += [(a + off, b + off) for a, b in P.pub_bounds]
            off += P.shots
        rows = []
        for m in MODELS:
            try:
                err = np.concatenate([1.0 - P.model_correct(m) for P in runs])
            except KeyError:
                continue
            diff, lo, hi = boot_diff(err, ref_err, args.n_boot, rng, bounds)
            # run-level: resample whole runs (k = number of runs)
            run_bounds, off = [], 0
            for P in runs:
                run_bounds.append((off, off + P.shots)); off += P.shots
            diff_r, lo_r, hi_r = boot_diff(err, ref_err, args.n_boot, rng, run_bounds)
            rows.append((f"{m} [9-ckpt mean]", float(err.mean()), diff, lo, hi,
                         "", "", "", "PUB blocks (all runs)"))
            rows.append((f"{m} [9-ckpt mean]", float(err.mean()), diff_r, lo_r,
                         hi_r, "", "", "", "runs"))
        stem = runs[0].path.stem.rsplit("_", 1)[0]
        out = outdir / f"paired_{stem}_pooled.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
        print(f"\n== pooled {len(runs)} runs  ref LER {ref_err.mean():.4f}")
        for r in rows:
            sig = "*" if (r[3] > 0 or r[4] < 0) else " "
            print(f"  {r[0]:<32} LER {r[1]:.4f}  diff {r[2]:+.4f} "
                  f"[{r[3]:+.4f}, {r[4]:+.4f}]{sig}  ({r[-1]})")
        print(f"saved -> {out}")


if __name__ == "__main__":
    main()
