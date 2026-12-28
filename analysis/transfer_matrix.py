#!/usr/bin/env python3
"""
Train-condition x evaluation-condition transfer matrix (simulation)
===================================================================
For one code/distance and a set of models, evaluate every trained
checkpoint (9 grid conditions: 3 profiles x 3 initial error rates) on
the held-out test split of every condition. The diagonal reproduces the
simulated LER of the report; the off-diagonal is new: how much a decoder
loses when the evaluation noise differs from the training noise, and in
which direction the mismatch is safe.

Inference only, CPU is fine (Graph Mamba needs CUDA for its kernels).

  python analysis/transfer_matrix.py --code surface --distance 3
  python analysis/transfer_matrix.py --code heavyhex --model cnn graph_transformer
  python analysis/transfer_matrix.py --code surface --distance 3 --hw-csv \
      results/hardware/ibm_yonsei_rotatedSurface_20261205-*.csv

Outputs (results/transfer/):
  transfer_<code>_<dtag>.csv         long format: model, train_cond, eval_cond, ler, n
  transfer_<code>_<dtag>_<MODEL>.png heat map per model (LER, diagonal boxed)
  transfer_<code>_<dtag>_summary.csv per model: diag mean, off-diag mean,
                                     worst mismatch, "harsh->mild" and
                                     "mild->harsh" penalties
  (with --hw-csv) rho_by_train_cond_<code>_<dtag>.csv: Spearman rho of
      the model ranking under each training condition against the
      hardware ranking, averaged over the given hardware reports
"""
import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from dataset_generation import distance_tag                         # noqa: E402
from dataset_generation.heavyhex33_stim import (                    # noqa: E402
    ALL_NOISE, ERROR_RATES, noise_tag)
from model import (get_model_module, get_model_class, MODEL_NAMES,   # noqa: E402
                   code_spec, model_prefix)
from model.data import load_split                                   # noqa: E402

SHORT = {"dp0.001_mf0.01_rf0.01_gd0.008": "A",
         "dp0.005_mf0.02_rf0.02_gd0.015": "B",
         "dp0.01_mf0.05_rf0.05_gd0.01": "C"}

# the report's 3x3 grid: the sweep's three profiles (config.json may
# register more realistic/ profiles than the sweep trains on)
GRID_NOISE = [n for n in ALL_NOISE if noise_tag(n) in SHORT] or ALL_NOISE[:3]


def cond_label(noise, p):
    return f"{SHORT.get(noise_tag(noise), noise_tag(noise))}/p{p}"


def ckpt_path(ckpt_dir, model, code, distance, cycles, p, noise):
    tag = f"{code}_{distance_tag(code, distance)}_c{cycles}_p{p}_{noise_tag(noise)}"
    return Path(ckpt_dir) / f"{model_prefix(model)}_{tag}.pt"


@torch.no_grad()
def head_ler(model, x, y_l, batch=8192):
    pred = []
    for i in range(0, x.shape[0], batch):
        _, ll = model(x[i:i + batch])
        pred.append((ll.float().cpu().numpy().ravel() > 0).astype(np.uint8))
    pred = np.concatenate(pred)
    return float((pred != y_l.cpu().numpy().ravel()).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="surface",
                    choices=["surface", "heavyhex", "color"])
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--model", nargs="+", default=None,
                    help=f"subset of {MODEL_NAMES} (default: all with a "
                         "complete set of checkpoints)")
    ap.add_argument("--data-dir", default=str(_ROOT / "dataset"))
    ap.add_argument("--ckpt-dir", default=str(_ROOT / "checkpoint"))
    ap.add_argument("--outdir", default=str(_ROOT / "results" / "transfer"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--max-shots", type=int, default=None,
                    help="evaluate on the first N test shots only (quick look)")
    ap.add_argument("--hw-csv", nargs="*", default=None,
                    help="hardware report CSVs: also compute rho(train cond)")
    ap.add_argument("--from-csv", action="store_true",
                    help="skip inference: rebuild the matrices from the saved "
                         "long CSV of this code/distance and only redo the "
                         "summary / heat maps / rho")
    args = ap.parse_args()

    code, d, c = args.code, args.distance, args.cycles
    dtag = distance_tag(code, d)
    conds = [(n, p) for n in GRID_NOISE for p in ERROR_RATES]
    models = args.model or [m for m in MODEL_NAMES if m != "appnp_kcs"]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    spec = code_spec(code, d)

    assert len(conds) == 9, f"expected the 3x3 grid, got {len(conds)} conditions: {conds}"
    # keep models whose 9 checkpoints all exist
    usable = []
    for m in models:
        missing = [cond_label(n, p) for n, p in conds
                   if not ckpt_path(args.ckpt_dir, m, code, d, c, p, n).exists()]
        if missing:
            print(f"skip {m}: missing checkpoints {missing}")
        else:
            usable.append(m)
    if not usable:
        sys.exit("no model with a complete checkpoint set")

    # evaluation data: load each test split once, prepare per model
    # family (prepare_features is identical for all graph models and
    # for CNN, but call it through the module to be safe)
    raw = {}
    for n, p in ([] if args.from_csv else conds):
        X, yq, yl = load_split(args.data_dir, code, n, "test", c, p, "X",
                               "cpu", d)
        if args.max_shots:
            X, yq, yl = X[:args.max_shots], yq[:args.max_shots], yl[:args.max_shots]
        raw[(n, p)] = (X, yq, yl)

    rows = []
    long_csv = outdir / f"transfer_{code}_{dtag}.csv"
    if args.from_csv:
        with open(long_csv, newline="") as f:
            for r in csv.DictReader(f):
                rows.append((r["model"], r["train_cond"], r["eval_cond"],
                             float(r["ler"]), int(r["n_shots"])))
        usable = [m for m in usable if model_prefix(m) in {r[0] for r in rows}]
        print(f"loaded {len(rows)} rows from {long_csv}")
    for m in ([] if args.from_csv else usable):
        mod = get_model_module(m)
        cls = get_model_class(m)
        prepared = {}
        for key, (X, yq, yl) in raw.items():
            x = mod.prepare_features(X, yq, code, d) if hasattr(
                mod, "prepare_features") else X
            prepared[key] = (torch.as_tensor(np.asarray(x)).to(args.device), yl)
        for (tn, tp) in conds:
            ck = torch.load(ckpt_path(args.ckpt_dir, m, code, d, c, tp, tn),
                            map_location="cpu", weights_only=False)
            model = cls(in_channels=2 * c, num_qubits=spec["num_qubits"],
                        code=code, distance=d)
            model.load_state_dict(ck["model_state_dict"])
            model.to(args.device).eval()
            for (en, ep) in conds:
                x, yl = prepared[(en, ep)]
                ler = head_ler(model, x, yl)
                rows.append((model_prefix(m), cond_label(tn, tp),
                             cond_label(en, ep), ler, int(yl.shape[0])))
                print(f"{model_prefix(m):<17} train {cond_label(tn, tp):<9} "
                      f"eval {cond_label(en, ep):<9} LER {ler:.4f}")

    if not args.from_csv:
        with open(long_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "train_cond", "eval_cond", "ler", "n_shots"])
            w.writerows(rows)
        print(f"saved -> {long_csv}")

    # per-model matrix, summary, heat map
    labels = [cond_label(n, p) for n, p in conds]
    idx = {l: i for i, l in enumerate(labels)}
    harsh = np.array([l.startswith("C") or l.endswith("p0.05") for l in labels])
    summary = []
    mats = {}
    for m in usable:
        M = np.full((9, 9), np.nan)
        for mm, t, e, ler, _ in rows:
            if mm == model_prefix(m):
                M[idx[t], idx[e]] = ler
        mats[model_prefix(m)] = M
        diag = np.diag(M)
        off = M[~np.eye(9, dtype=bool)]
        # penalty relative to the diagonal of the evaluation condition
        rel = M / diag[None, :]
        mild_to_harsh = np.nanmean(rel[~harsh][:, harsh])
        harsh_to_mild = np.nanmean(rel[harsh][:, ~harsh])
        worst = np.unravel_index(np.nanargmax(rel), rel.shape)
        summary.append((model_prefix(m), diag.mean(), off.mean(),
                        mild_to_harsh, harsh_to_mild,
                        f"{labels[worst[0]]}->{labels[worst[1]]}",
                        rel[worst]))
        _heatmap(M, labels, model_prefix(m),
                 outdir / f"transfer_{code}_{dtag}_{model_prefix(m)}.png")

    sum_csv = outdir / f"transfer_{code}_{dtag}_summary.csv"
    with open(sum_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "diag_mean_ler", "offdiag_mean_ler",
                    "mild_to_harsh_rel", "harsh_to_mild_rel",
                    "worst_pair", "worst_rel"])
        for r in summary:
            w.writerow([r[0]] + [f"{v:.4f}" if isinstance(v, float) else v
                                 for v in r[1:]])
    print(f"saved -> {sum_csv}")
    print("\nmodel              diag   offdiag  mild->harsh  harsh->mild  worst")
    for r in summary:
        print(f"{r[0]:<17} {r[1]:.4f}  {r[2]:.4f}   {r[3]:.2f}x        "
              f"{r[4]:.2f}x        {r[5]} ({r[6]:.2f}x)")

    if args.hw_csv:
        _rho_by_train_cond(mats, labels, args.hw_csv,
                           outdir / f"rho_by_train_cond_{code}_{dtag}.csv")


def _heatmap(M, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=150)
    im = ax.imshow(M, cmap="viridis_r")
    ax.set_xticks(range(9)); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(9)); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("evaluation condition"); ax.set_ylabel("training condition")
    ax.set_title(f"{title}: head LER")
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                    fontsize=5.5, color="w" if M[i, j] > np.nanmean(M) else "k")
        ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False,
                                   ec="red", lw=1.2))
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _rho_by_train_cond(mats, labels, hw_csvs, out):
    """For each training condition: rank the models by their LER under
    that condition (mean over the 9 evaluation conditions and, separately,
    on the diagonal) and correlate with the hardware ranking (mean over
    the given reports, generic checkpoints only). No pandas needed."""
    import re
    from collections import defaultdict
    from scipy.stats import spearmanr, kendalltau
    acc = defaultdict(list)
    for f in hw_csvs:
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                dec = row["decoder"]
                name = dec.split(" (")[0]
                if "+" in name or not re.search(r"_dp0\.", dec):
                    continue                      # hybrids, MWPM, raw, qpu ckpts
                acc[name].append(float(row["ler"]))
    hw_mean = {k: sum(v) / len(v) for k, v in acc.items()}
    models = [m for m in mats if m in hw_mean]
    if len(models) < 3:
        print(f"rho skipped: only {models} found in both the matrix and {hw_csvs}")
        return
    y = [hw_mean[m] for m in models]
    rows = []
    for i, l in enumerate(labels):
        x_row = [float(np.nanmean(mats[m][i])) for m in models]   # train l, all evals
        x_diag = [float(mats[m][i, i]) for m in models]           # train l, eval l
        rows.append((l, spearmanr(x_row, y)[0], kendalltau(x_row, y)[0],
                     spearmanr(x_diag, y)[0], kendalltau(x_diag, y)[0]))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train_cond", "rho_rowmean", "tau_rowmean",
                    "rho_diag", "tau_diag"])
        for r in rows:
            w.writerow([r[0]] + [f"{v:.3f}" for v in r[1:]])
    print(f"saved -> {out}  (n={len(models)} models: {models})")
    for r in rows:
        print(f"  train {r[0]:<9} rho(row mean) {r[1]:.3f}  rho(diag) {r[3]:.3f}")


if __name__ == "__main__":
    main()
