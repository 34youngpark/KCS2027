#!/usr/bin/env python3
"""
Inference cost of every decoder: latency per shot, parameters, memory
=====================================================================
LER alone does not rank decoders for deployment. For each model (one
checkpoint, default: profile A p=0.005) and for MWPM this measures on
the current device

  * median latency per shot at batch sizes 1, 256, 8192 (warm-up excluded)
  * parameter count, peak GPU memory of a forward pass (CUDA only)

  python analysis/latency.py --code surface --distance 3
  python analysis/latency.py --code heavyhex --distance 33 --device cpu

Output: results/latency_<code>_<dtag>_<device>.csv
Run it once on the 2080 Ti (sbatch --wrap, GPU 0/1) and once on a CPU
node; both columns belong in the report. The MWPM time is PyMatching's
decode_batch on the same detector arrays.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from dataset_generation import distance_tag                                  # noqa: E402
from dataset_generation.heavyhex33_stim import ALL_NOISE, noise_tag          # noqa: E402
from model import (get_model_module, get_model_class, MODEL_NAMES, code_spec,  # noqa: E402
                   model_prefix)
from model.data import load_split                                            # noqa: E402


def timeit(fn, reps):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="surface", choices=["surface", "heavyhex", "color"])
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--noise", default=ALL_NOISE[0]); ap.add_argument("--p", type=float, default=0.005)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 256, 8192])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-dir", default=str(_ROOT / "dataset"))
    ap.add_argument("--ckpt-dir", default=str(_ROOT / "checkpoint"))
    ap.add_argument("--outdir", default=str(_ROOT / "results"))
    args = ap.parse_args()
    code, d, c = args.code, args.distance, args.cycles
    dtag = distance_tag(code, d)
    dev = torch.device(args.device)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    X, yq, yl = load_split(args.data_dir, code, args.noise, "test", c, args.p, "X", "cpu", d)
    X, yq = X[:max(args.batches)], yq[:max(args.batches)]
    rows = []
    for m in MODEL_NAMES:
        if m == "appnp_kcs":
            continue
        if m == "graph_mamba" and dev.type != "cuda":
            print("skip graph_mamba: its kernels need CUDA"); continue
        tag = f"{code}_{dtag}_c{c}_p{args.p}_{noise_tag(args.noise)}"
        ck = Path(args.ckpt_dir) / f"{model_prefix(m)}_{tag}.pt"
        if not ck.exists():
            print(f"skip {m}: {ck.name} missing"); continue
        mod, cls = get_model_module(m), get_model_class(m)
        model = cls(in_channels=2 * c, num_qubits=code_spec(code, d)["num_qubits"], code=code, distance=d)
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"])
        model.to(dev).eval()
        nparam = sum(p.numel() for p in model.parameters())
        x_all = torch.as_tensor(np.asarray(mod.prepare_features(X, yq, code, d))).to(dev)
        rec = {"decoder": model_prefix(m), "params": nparam, "device": args.device}
        for b in args.batches:
            xb = x_all[:b]
            with torch.no_grad():
                for _ in range(3):
                    model(xb)                       # warm-up
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                t = timeit(lambda: model(xb), args.reps)
            rec[f"us_per_shot_b{b}"] = t / b * 1e6
            if dev.type == "cuda":
                rec[f"peak_mib_b{b}"] = torch.cuda.max_memory_allocated(dev) / 2**20
        rows.append(rec)
        print(f"{rec['decoder']:<17} params {nparam:>9,}  " +
              "  ".join(f"b{b}: {rec[f'us_per_shot_b{b}']:8.1f} us/shot" for b in args.batches))

    # MWPM (PyMatching) on the same shots, CPU
    try:
        from baseline.mwpm import build_matching
        from dataset_generation.heavyhex33_stim import detectors_from_tensor
        matching = build_matching(c, "X", args.p, args.noise, code, d)
        det = detectors_from_tensor(np.asarray(X), np.asarray(yq)) if code == "heavyhex" else None
        if det is None:
            raise RuntimeError("detector reconstruction for this code lives in baseline.mwpm; "
                               "call its evaluate path instead")
        rec = {"decoder": "MWPM (PyMatching)", "params": 0, "device": "cpu"}
        for b in args.batches:
            t = timeit(lambda: matching.decode_batch(det[:b]), args.reps)
            rec[f"us_per_shot_b{b}"] = t / b * 1e6
        rows.append(rec)
        print(f"{'MWPM':<17} " + "  ".join(f"b{b}: {rec[f'us_per_shot_b{b}']:8.1f} us/shot" for b in args.batches))
    except Exception as e:                          # keep the model table even if MWPM timing fails
        print(f"MWPM timing skipped: {e}")

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "decoder", k))
    out = Path(args.outdir) / f"latency_{code}_{dtag}_{args.device}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
