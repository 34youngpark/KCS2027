#!/usr/bin/env python3
"""
Seed-to-seed spread of the simulated LER against the gaps between models
========================================================================
Reads the training summaries of the original (unseeded, "seed 0") runs in
results/train/summary and of the extra seeds in
results/train_seeds/s<seed>/summary (scripts/submit_seeds.sh), for one
code/distance and the 3x3 grid, and reports

  * per model: 9-condition mean LER of every seed, their mean and std
  * the gap between rank-adjacent models in units of the seed std
    (a gap below ~2 std is not a resolved ranking)
  * Spearman rho between the model rankings of every pair of seeds
  * per condition: the largest seed std over models

  python analysis/seed_spread.py --code surface --distance 3

Output: results/seed_spread_<code>_<dtag>.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from dataset_generation import distance_tag                      # noqa: E402
from model import MODEL_NAMES, model_prefix                      # noqa: E402

GRID = ("dp0.001_mf0.01_rf0.01_gd0.008", "dp0.005_mf0.02_rf0.02_gd0.015",
        "dp0.01_mf0.05_rf0.05_gd0.01")


def read_seed(summary_dir, code, dtag):
    """{model prefix: {(profile, p): ler}} from one summary folder."""
    out = defaultdict(dict)
    for f in sorted(Path(summary_dir).glob(f"*_{code}_{dtag}_*.csv")):
        prefix = f.name.split("_", 1)[0]
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["decoder"] != prefix:
                    continue
                prof = r["noise_profile"].split("/")[-1]
                if prof in GRID:
                    out[prefix][(prof, r["p"])] = float(r["ler"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="surface")
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--base", default=str(_ROOT / "results" / "train" / "summary"))
    ap.add_argument("--seeds-root", default=str(_ROOT / "results" / "train_seeds"))
    args = ap.parse_args()
    dtag = distance_tag(args.code, args.distance)

    seeds = {"s0": read_seed(args.base, args.code, dtag)}
    for d in sorted(Path(args.seeds_root).glob("s*")):
        if (d / "summary").is_dir():
            seeds[d.name] = read_seed(d / "summary", args.code, dtag)
    names = list(seeds)
    order = [model_prefix(m) for m in MODEL_NAMES if m != "appnp_kcs"]

    # models with the full 9 conditions in every seed
    complete = [m for m in order if all(len(seeds[s].get(m, {})) == 9 for s in names)]
    partial = {m: {s: len(seeds[s].get(m, {})) for s in names} for m in order if m not in complete}
    print(f"seeds: {names}   complete models: {complete}")
    if partial:
        print(f"incomplete (conditions per seed): {partial}")
    if len(names) < 2 or not complete:
        sys.exit("need at least two seeds with complete models")

    mean9 = {m: np.array([np.mean(list(seeds[s][m].values())) for s in names]) for m in complete}
    rows = []
    print(f"\n{'model':<18}" + "".join(f"{s:>9}" for s in names) + "     mean      std")
    ranked = sorted(complete, key=lambda m: mean9[m].mean())
    for m in ranked:
        v = mean9[m]
        print(f"{m:<18}" + "".join(f"{x:9.4f}" for x in v) + f"  {v.mean():7.4f}  {v.std(ddof=1):7.4f}")
        rows.append([m] + [f"{x:.5f}" for x in v] + [f"{v.mean():.5f}", f"{v.std(ddof=1):.5f}"])

    print("\nadjacent gaps (in units of the pooled seed std of the two models):")
    for a, b in zip(ranked, ranked[1:]):
        gap = mean9[b].mean() - mean9[a].mean()
        sd = np.sqrt((mean9[a].var(ddof=1) + mean9[b].var(ddof=1)) / 2)
        flips = sum(mean9[a][i] > mean9[b][i] for i in range(len(names)))
        print(f"  {a:<17} < {b:<17} gap {gap:.4f} = {gap / sd if sd else float('inf'):5.1f} std"
              f"   order reversed in {flips}/{len(names)} seeds")

    print("\nSpearman rho between seed rankings:")
    for s, t in combinations(range(len(names)), 2):
        rho = spearmanr([mean9[m][s] for m in complete], [mean9[m][t] for m in complete])[0]
        print(f"  {names[s]} vs {names[t]}: {rho:.3f}")

    conds = sorted(seeds[names[0]][complete[0]])
    worst = max(((np.std([seeds[s][m][c] for s in names], ddof=1), m, c)
                 for m in complete for c in conds))
    print(f"\nlargest per-condition seed std: {worst[0]:.4f} ({worst[1]}, {worst[2][0]} p={worst[2][1]})")

    out = _ROOT / "results" / f"seed_spread_{args.code}_{dtag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + names + ["mean", "std"])
        w.writerows(rows)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
