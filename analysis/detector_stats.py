#!/usr/bin/env python3
"""
Per-run detector statistics of the hardware data
================================================
Separates the two readings of the run-4/5 degradation (report §IV.B):
a change in syndrome extraction (ancilla measurement / gates around it)
versus a change in the data-qubit error structure. From the detector
tensor saved by `run_hw.py analyze --save-preds` it computes, per run:

  * event rate of every detector (check x cycle), and per ancilla
    averaged over cycles  -> which ancillas got worse
  * final-layer (data-readout) detector rates -> data-qubit control
  * pairwise detector correlation p_ij (Google-style estimator from the
    joint event probabilities), split into
      - time-like pairs: same check, consecutive cycles  (measurement
        errors show here)
      - space-like pairs: different checks sharing a data qubit, same
        cycle (data-qubit errors show here)
  * detector-weight histogram per shot (number of fired detectors)

  python analysis/detector_stats.py results/hardware/preds/ibm_yonsei_rotatedSurface_*.npz --code surface --distance 3

Outputs (results/hardware/detectors/):
  rates_<stem>.csv          detector, check, type, cycle, rate
  pairs_<stem>.csv          check_i, check_j, cycle_i, cycle_j, kind, p_ij
  summary_<code>.csv        one row per run: mean Z/X/final rates, mean
                            time-like and space-like p_ij, mean weight
  summary_<code>.png        the summary across runs
"""
import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from analysis.preds_io import load_preds, run_id     # noqa: E402
from model.graph import code_adapter                 # noqa: E402
from dataset_generation import normalize_distance    # noqa: E402


def detector_table(P, ad):
    """Return (names, D) with D (shots, n_det) uint8 and names a list of
    (check, type, cycle). Channel 2c = Z plane, 2c+1 = X plane; cycle-0 X
    plane is identically 0 (no previous cycle) and is dropped."""
    T = P.detectors
    C = T.shape[1] // 2
    names, cols = [], []
    for name in ad["check_at"]:
        r, c = ad["coord"][name]
        is_z = name in ad["z_names"]
        for cyc in range(C):
            ch = 2 * cyc + (0 if is_z else 1)
            if not is_z and cyc == 0:
                continue
            names.append((name, "Z" if is_z else "X", cyc))
            cols.append(T[:, ch, r, c])
    D = np.stack(cols, axis=1).astype(np.uint8)
    return names, D


def final_layer_rates(P, ad):
    """Final-Z detectors: Z-stabilizer parity of the measured final data
    bits (the last detector layer; the same quantity the models' extra
    input channel holds, up to the XOR with the last Z-check value)."""
    fb = P.final_bits
    out = {}
    for name in ad["check_at"]:
        if name in ad["z_names"]:
            out[name] = float(fb[:, ad["support_idx"][name]].sum(1).__mod__(2).mean())
    return out


def pij(D, i, j):
    """Correlated-error probability between detectors i and j from the
    joint event statistics (Chen et al. 2021 / Google QEC estimator):
    p_ij = 1/2 - 1/2 sqrt(1 - 4 (<xi xj> - <xi><xj>) / (1 - 2<xi> - 2<xj> + 4<xi xj>))."""
    xi, xj = D[:, i].astype(float), D[:, j].astype(float)
    mi, mj, mij = xi.mean(), xj.mean(), (xi * xj).mean()
    den = 1 - 2 * mi - 2 * mj + 4 * mij
    if den <= 0:
        return float("nan")
    arg = 1 - 4 * (mij - mi * mj) / den
    if arg < 0:
        return float("nan")
    return 0.5 - 0.5 * np.sqrt(arg)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--code", required=True, choices=["surface", "heavyhex", "color"])
    ap.add_argument("--distance", type=int, required=True)
    ap.add_argument("--outdir", default=str(_ROOT / "results" / "hardware" / "detectors"))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ad = code_adapter(args.code, args.distance)
    dist = normalize_distance(args.code, args.distance)

    # neighbour pairs: checks sharing at least one data qubit
    supp = {n: set(ad["support_idx"][n]) for n in ad["check_at"]}
    neigh = {(a, b) for a, b in combinations(ad["check_at"], 2) if supp[a] & supp[b]}

    summary = []
    for f in args.preds:
        P = load_preds(f)
        rid = run_id(P.path)
        names, D = detector_table(P, ad)
        rates = D.mean(0)
        idx = {n: k for k, n in enumerate(names)}
        fin = final_layer_rates(P, ad)
        with open(outdir / f"rates_{P.path.stem}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["detector", "check", "type", "cycle", "rate"])
            for (n, t, c), r in zip(names, rates):
                w.writerow([f"{n}@c{c}", n, t, c, f"{r:.5f}"])
            for n, r in fin.items():
                w.writerow([f"{n}@final", n, "Z", "final", f"{r:.5f}"])

        pairs = []
        for (n, t, c) in names:                       # time-like
            nxt = (n, t, c + 1)
            if nxt in idx:
                pairs.append((n, n, c, c + 1, "time", pij(D, idx[(n, t, c)], idx[nxt])))
        for (a, b) in neigh:                          # space-like
            ta = "Z" if a in ad["z_names"] else "X"
            tb = "Z" if b in ad["z_names"] else "X"
            for c in range(D.shape[1]):
                if (a, ta, c) in idx and (b, tb, c) in idx:
                    pairs.append((a, b, c, c, "space", pij(D, idx[(a, ta, c)], idx[(b, tb, c)])))
        with open(outdir / f"pairs_{P.path.stem}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["check_i", "check_j", "cycle_i", "cycle_j", "kind", "p_ij"])
            for r in pairs:
                w.writerow(list(r[:5]) + [f"{r[5]:.5f}"])

        z = [r for (n, t, c), r in zip(names, rates) if t == "Z"]
        x = [r for (n, t, c), r in zip(names, rates) if t == "X"]
        tl = [p[5] for p in pairs if p[4] == "time" and np.isfinite(p[5])]
        sl = [p[5] for p in pairs if p[4] == "space" and np.isfinite(p[5])]
        weight = D.sum(1)
        row = dict(run=rid, shots=P.shots, raw_ler=float(P.y.mean()),
                   mwpm_ler=P.ler("MWPM") if "MWPM" in P.preds else float("nan"),
                   z_rate=np.mean(z), x_rate=np.mean(x), final_rate=np.mean(list(fin.values())),
                   p_time=np.mean(tl), p_space=np.mean(sl),
                   mean_weight=float(weight.mean()), frac_zero_weight=float((weight == 0).mean()))
        summary.append(row)
        print(f"{rid}: raw {row['raw_ler']:.4f} MWPM {row['mwpm_ler']:.4f} | "
              f"Z {row['z_rate']:.4f} X {row['x_rate']:.4f} final {row['final_rate']:.4f} | "
              f"p_time {row['p_time']:.4f} p_space {row['p_space']:.4f} | "
              f"weight {row['mean_weight']:.2f}")
        # worst ancillas of this run
        per_anc = {}
        for (n, t, c), r in zip(names, rates):
            per_anc.setdefault(n, []).append(r)
        worst = sorted(((np.mean(v), n) for n, v in per_anc.items()), reverse=True)[:3]
        print("   worst checks:", ", ".join(f"{n} {v:.3f}" for v, n in worst))

    out = outdir / f"summary_{args.code}_d{dist}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        for r in summary:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"saved -> {out}")
    _plot(summary, outdir / f"summary_{args.code}_d{dist}.png")


def _plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [r["run"][-6:] for r in summary]
    keys = [("raw_ler", "raw LER"), ("mwpm_ler", "MWPM LER"),
            ("z_rate", "Z detector rate"), ("x_rate", "X detector rate"),
            ("final_rate", "final-layer rate"),
            ("p_time", "p_ij time-like"), ("p_space", "p_ij space-like")]
    fig, axes = plt.subplots(1, len(keys), figsize=(2.3 * len(keys), 3), dpi=140, sharex=True)
    for ax, (k, lab) in zip(axes, keys):
        ax.plot(runs, [r[k] for r in summary], "o-")
        ax.set_title(lab, fontsize=9); ax.tick_params(labelsize=7)
        ax.set_ylim(bottom=0)
    fig.suptitle("per-run detector statistics (x: run time hhmmss)", fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    main()
