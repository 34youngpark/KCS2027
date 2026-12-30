#!/usr/bin/env python3
"""
Why does MWPM+ML fail? Split the loss between its two mechanisms
================================================================
The MWPM-first hybrid (decoders/hybrid.py, "mwpm_ml") does
  1. c1 = MWPM on the LAST-cycle Z syndrome only,
  2. r  = s_final XOR H c1 (residual against the final-data syndrome),
  3. shots with r == 0 bypass the model; the rest get the model's qubit
     correction on an input that is all-zero except the residual.
The report (§V.B) names two causes without weighing them: (a) the bypass
rule (r == 0 does not mean no logical error) and (b) the out-of-
distribution residual-only input. This script measures both on the saved
hardware shots (or on a simulated test split):

  * fraction of shots with r == 0 and their true logical error rate
    -> the loss floor of the bypass rule, independent of any model
  * on r != 0 shots: logical error of stage 1 alone, of the full hybrid,
    and of the stand-alone model; the entropy / constancy of the model
    output on residual-only inputs  -> how much is the OOD input
  * what a full-history stage 1 would give: MWPM on all cycles
    (the baseline's prediction, saved as "MWPM") restricted to the same
    shot groups

  python analysis/hybrid_bypass.py results/hardware/preds/ibm_yonsei_rotatedSurface_20261205-004714.npz \
      --code surface --distance 3 --ckpt checkpoint/APPNP_surface_d3_c3_p0.005_dp0.001_mf0.01_rf0.01_gd0.008.pt
  (--ckpt optional: without it only the model-free parts are reported)

Output: results/hardware/hybrid_bypass_<stem>.csv and a printed summary.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from analysis.preds_io import load_preds                    # noqa: E402
from decoders.hybrid import FinalSyndromeMatcher             # noqa: E402


def load_model(ckpt, code, distance, cycles):
    import torch
    from model import get_model_class, get_model_module, code_spec, model_from_prefix
    prefix = Path(ckpt).name.split("_")[0]
    mname = model_from_prefix(prefix)
    mod, cls = get_model_module(mname), get_model_class(mname)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = cls(in_channels=2 * cycles, num_qubits=code_spec(code, distance)["num_qubits"],
                code=code, distance=distance)
    model.load_state_dict(ck["model_state_dict"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(dev).eval(), mod, mname


def model_outputs(model, x, batch=4096):
    import torch
    dev = next(model.parameters()).device
    q, l = [], []
    with torch.no_grad():
        for i in range(0, x.shape[0], batch):
            ql, ll = model(torch.as_tensor(x[i:i + batch]).to(dev))
            q.append(ql.float().cpu().numpy()); l.append(ll.float().cpu().numpy().ravel())
    return np.concatenate(q), np.concatenate(l)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds")
    ap.add_argument("--code", required=True, choices=["surface", "heavyhex", "color"])
    ap.add_argument("--distance", type=int, required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--outdir", default=str(_ROOT / "results" / "hardware"))
    args = ap.parse_args()

    P = load_preds(args.preds)
    M = FinalSyndromeMatcher(args.code, args.distance)
    feats, fb, y = P.detectors, P.final_bits, P.y.astype(np.uint8)
    cycles = feats.shape[1] // 2

    s = M.syndrome(fb)                       # final-data Z syndrome
    c1 = M.decode(M.last_cycle_syndrome(feats))
    r = s ^ M.syndrome(c1)
    zero = ~r.any(axis=1)
    stage1_flip = M.logical(c1)              # hybrid's answer on bypassed shots
    rows = []

    def add(group, name, pred, mask):
        n = int(mask.sum())
        ler = float((pred[mask] != y[mask]).mean()) if n else float("nan")
        rows.append((group, name, n, ler))
        return ler

    n = P.shots
    print(f"{P.path.name}: shots {n}, raw LER {y.mean():.4f}")
    print(f"residual r == 0 on {zero.mean()*100:.1f}% of shots, r != 0 on {(~zero).mean()*100:.1f}%")
    rows.append(("all", "frac_r_zero", n, float(zero.mean())))
    # bypass floor: on r==0 shots the hybrid outputs stage-1's flip
    l0 = add("r==0", "hybrid (= stage 1)", stage1_flip, zero)
    l0_mwpm = add("r==0", "full-history MWPM", P.preds["MWPM"], zero)
    l1 = add("r!=0", "stage 1 alone", stage1_flip, ~zero)
    l1_mwpm = add("r!=0", "full-history MWPM", P.preds["MWPM"], ~zero)
    add("all", "stage 1 alone", stage1_flip, np.ones(n, bool))
    add("all", "full-history MWPM", P.preds["MWPM"], np.ones(n, bool))
    print(f"  r==0 shots: hybrid LER {l0:.4f} (full MWPM there {l0_mwpm:.4f})"
          f"  -> bypass contributes {l0*zero.mean():.4f} to the overall LER")
    print(f"  r!=0 shots: stage-1 LER {l1:.4f} (full MWPM there {l1_mwpm:.4f})")

    if args.ckpt:
        model, mod, mname = load_model(args.ckpt, args.code, args.distance, cycles)
        label = [k for k in P.preds if k.startswith(f"MWPM+") and Path(args.ckpt).name in k]
        if label:
            add("all", f"saved MWPM+{mname}", P.preds[label[0]], np.ones(n, bool))
            add("r!=0", f"saved MWPM+{mname}", P.preds[label[0]], ~zero)
        # model on the residual-only input vs on the real input (r != 0 shots)
        xr = M.residual_input(r[~zero], cycles)
        q_res, l_res = model_outputs(model, xr)
        x_real = np.asarray(mod.prepare_features(feats[~zero], fb[~zero], args.code, args.distance))
        q_real, l_real = model_outputs(model, x_real)
        corr_res = (q_res > 0).astype(np.uint8)
        combined = c1[~zero] ^ corr_res
        hyb = M.logical(combined)
        rows.append(("r!=0", f"recomputed MWPM+{mname}", int((~zero).sum()),
                     float((hyb != y[~zero]).mean())))
        stand = (l_real > 0).astype(np.uint8)
        rows.append(("r!=0", f"{mname} stand-alone (logical head)", int((~zero).sum()),
                     float((stand != y[~zero]).mean())))
        # constancy of the residual-input output: how many distinct
        # correction masks, and mean per-qubit activation
        uniq = len(np.unique(corr_res, axis=0))
        act = float(corr_res.mean())
        empty = float((corr_res.sum(1) == 0).mean())
        rows += [("r!=0", "distinct residual corrections", uniq, float("nan")),
                 ("r!=0", "mean qubit activation (residual input)", int((~zero).sum()), act),
                 ("r!=0", "frac empty correction (residual input)", int((~zero).sum()), empty),
                 ("r!=0", "mean qubit activation (real input)", int((~zero).sum()), float((q_real > 0).mean()))]
        print(f"  model {mname} on residual-only input: {uniq} distinct masks, "
              f"{empty*100:.1f}% empty, activation {act:.4f} (real input {float((q_real>0).mean()):.4f})")
        print(f"  r!=0 shots: hybrid {float((hyb != y[~zero]).mean()):.4f}  stand-alone {float((stand != y[~zero]).mean()):.4f}")

    out = Path(args.outdir) / f"hybrid_bypass_{P.path.stem}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shot_group", "quantity", "n", "value"])
        for g, q, nn, v in rows:
            w.writerow([g, q, nn, "" if v != v else f"{v:.6f}"])
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
