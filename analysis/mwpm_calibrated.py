#!/usr/bin/env python3
"""
MWPM baselines with different matching weights on the hardware runs
===================================================================
The report's MWPM uses the DEM of one generic profile (A, p=0.005). A
reviewer's question is whether the neural decoders beat MWPM only
because that baseline is mis-weighted. This script re-decodes every
hardware run (raw.npz, no IBM access, CPU only) with matchings built
from each generic grid condition and from the device-calibration
profile, and reports the best achievable plain-MWPM LER per run.

  python analysis/mwpm_calibrated.py --code surface
  python analysis/mwpm_calibrated.py --code heavyhex --runs "hardware/runs/ibm_yonsei_20261205-*"

Output: results/hardware/mwpm_weights_<code>.csv (run, profile, p, ler)
and a printed table. It does not touch the existing hardware reports.
"""
import argparse
import csv
import glob
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from baseline.mwpm import build_matching, mwpm_ler_from_hardware   # noqa: E402
from dataset_generation.heavyhex33_stim import (                  # noqa: E402
    ALL_NOISE, ERROR_RATES, NOISE_PROFILES, noise_tag, is_qpu_profile)

SHORT = {"dp0.001_mf0.01_rf0.01_gd0.008": "A",
         "dp0.005_mf0.02_rf0.02_gd0.015": "B",
         "dp0.01_mf0.05_rf0.05_gd0.01": "C"}


def check_matrix(code, distance, syn, cycles):
    if code == "surface":
        from circuits.rotatedSurface import rotatedSurface as rs
        from dataset_generation import rotatedSurface_stim as rss
        return rss.check_matrix_from_dict_rotatedSurface(
            rs.check_values(syn, cycles, distance=distance), cycles, distance=distance)
    from circuits.heavyhex.heavyhex_depth7_opt_for_37q import check_values
    from dataset_generation.heavyhex33_stim import check_matrix_from_dict
    return check_matrix_from_dict(check_values(syn, cycles), cycles)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, choices=["surface", "heavyhex"])
    ap.add_argument("--runs", default=str(_ROOT / "hardware" / "runs" / "ibm_yonsei_2026*"),
                    help="glob of run folders (quote it)")
    ap.add_argument("--outdir", default=str(_ROOT / "results" / "hardware"))
    args = ap.parse_args()
    distance = 3 if args.code == "surface" else 33

    profiles = [n for n in ALL_NOISE if noise_tag(n) in SHORT]
    qpu = [k for k in NOISE_PROFILES if is_qpu_profile(k) and args.code in k and "avg5" in k]
    conds = [(n, p) for n in profiles + qpu for p in ERROR_RATES]
    label = lambda n, p: f"{SHORT.get(noise_tag(n), 'QPU')}/p{p}"

    runs = []
    for d in sorted(glob.glob(args.runs)):
        d = Path(d)
        if not (d / "raw.npz").exists() or not (d / "job.json").exists():
            continue
        meta = json.load(open(d / "job.json"))
        if meta.get("code", "heavyhex") != args.code:
            continue
        runs.append(d)
    if not runs:
        sys.exit(f"no {args.code} run with raw.npz under {args.runs}")

    cycles = int(np.load(runs[0] / "raw.npz")["cycles"])
    matchings = {}
    for n, p in conds:
        matchings[(n, p)] = build_matching(cycles, "X", p, n, args.code, distance)
    print(f"{len(runs)} runs, {len(conds)} matchings")

    rows, table = [], {}
    for d in runs:
        z = np.load(d / "raw.npz")
        syn, dat = z["syn"], z["dat"]
        cm = check_matrix(args.code, distance, syn, int(z["cycles"]))
        rid = d.name.split("_")[-1]
        for (n, p), m in matchings.items():
            ler = mwpm_ler_from_hardware(cm, dat, int(z["cycles"]), m, args.code, distance=distance)
            rows.append((rid, label(n, p), n, p, ler))
            table[(rid, label(n, p))] = ler
    out = Path(args.outdir) / f"mwpm_weights_{args.code}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "weights", "profile", "p", "ler"])
        for r in rows:
            w.writerow(list(r[:4]) + [f"{r[4]:.6f}"])

    labs = [label(n, p) for n, p in conds]
    rids = [d.name.split("_")[-1] for d in runs]
    print("\nweights      " + "  ".join(f"{r[4:]:>11}" for r in rids) + "       mean")
    means = {}
    for l in labs:
        v = [table[(r, l)] for r in rids]
        means[l] = float(np.mean(v))
        print(f"{l:<12} " + "  ".join(f"{x:11.4f}" for x in v) + f"   {means[l]:8.4f}")
    best = min(means, key=means.get)
    ref = "A/p0.005"
    print(f"\nreport baseline {ref}: {means[ref]:.4f}   best weights {best}: {means[best]:.4f} "
          f"({(means[best] / means[ref] - 1) * 100:+.1f}%)")
    print(f"per-run oracle (best weights chosen per run): "
          f"{np.mean([min(table[(r, l)] for l in labs) for r in rids]):.4f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
