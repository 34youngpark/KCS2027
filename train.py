#!/usr/bin/env python3
"""
Training entry point
====================
Trains a dual-head decoder (--model, see model.MODEL_REGISTRY; the model
lives at model/<name>.py) on the Stim datasets and logs the metrics per
epoch. Checkpoint selection is by best validation head-LER (the loss is
LER-first), with patience-based early stopping.
--code {heavyhex,surface,color} and --distance select the code family
and distance (dataset subtree and result/checkpoint tag).

Metric status: the **head-LER** (logical head) is the official metric.
`ECR (diagnostic, sim-only)` and `parity_LER (diagnostic)` are reported
alongside for diagnosis only, and `LER/MWPM ratio` (present when --mwpm
ran on the same data) is the single comparison number across runs.

The "validation set" is the independently generated test file
(train/test files, not a ratio split).

Usage:
  python train.py --model cnn --smoke        # quick end-to-end check
  python train.py -n realistic/dp0.001_mf0.01_rf0.01_gd0.008 -p 0.005
  python train.py --all                      # full noise x rate grid
  python train.py --config other_sweep.json  # alternate sweep file (see below)

Config file (config.json at the repo root, auto-loaded when it
exists): its "train" section replaces the hyperparameter defaults here,
"dataset" the sample counts of make_dataset.py, top-level "cycles" is
shared by both, and "noise_profiles" is the noise registry. Explicit
CLI arguments still override the defaults, and sweep run entries
override both.

Sweep: config.json's "sweep" section ({"defaults": {...}, "runs":
[{...}]}) is applied automatically when present ??unless you pass
--config (a standalone sweep JSON or another full config file), select
explicitly with -n/-p/-e/--all/--smoke, or disable with --config none.
Each run entry may set noise / rates / error_types plus hyperparameter
overrides (cycles, epochs, patience, batch_size, lr, aux_weight,
pos_weight, mwpm) and an optional "name" appended to the result/checkpoint
tag (use it when two runs share the same noise/p/cycles, or their files
would overwrite each other). Keys a run omits fall back to the CLI
arguments. make_dataset.py --config takes the same file to generate the
matching datasets.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from dataset_generation import (  # noqa: E402
    load_options, has_sweep, CONFIG_PATH, CODES, distance_tag,
    normalize_distance, require_implemented)
from dataset_generation.heavyhex33_stim import (  # noqa: E402
    noise_tag, ERROR_RATES, ERROR_TYPES, ALL_NOISE)
from model import (  # noqa: E402
    get_model_module, get_model_class, MODEL_NAMES, code_spec, model_prefix)
from model.data import load_split, FastTensorDataLoader  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    ecr, bit_accuracy, ler_from_logits, parity_ler_from_qubit_logits)

# training-loop defaults
MAX_EPOCHS = 30
PATIENCE = 5
BATCH_SIZE = 2048
LR = 1e-3


def parse_args():
    ap = argparse.ArgumentParser(description="Train a QEC decoder model")
    ap.add_argument("--model", choices=MODEL_NAMES, default="cnn",
                    help="decoder architecture (model/<name>.py); "
                         "reflected in result/checkpoint names "
                         "({MODEL}_{tag})")
    ap.add_argument("--code", choices=list(CODES), default="heavyhex",
                    help="code family; selects dataset/<code>/ and is part "
                         "of the result/checkpoint tag")
    ap.add_argument("--distance", type=int, default=3,
                    help="code distance (heavyhex: 3 or 33 = (3,3), 35, "
                         "53; surface / color: 3, 5)")
    ap.add_argument("-n", "--noise", nargs="+", default=None)
    ap.add_argument("-p", "--rates", nargs="+", type=float, default=None)
    ap.add_argument("-e", "--error-types", nargs="+", default=None)
    ap.add_argument("--all", action="store_true",
                    help="run the full grid (all active noise x rates)")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--data-dir", default=str(_ROOT / "dataset"))
    ap.add_argument("--outdir", default=str(_ROOT / "results" / "train"))
    ap.add_argument("--ckpt-dir", default=str(_ROOT / "checkpoint"))
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--aux-weight", type=float, default=0.5,
                    help="weight of the per-qubit auxiliary BCE loss")
    ap.add_argument("--pos-weight", choices=["none", "linear", "sqrt"],
                    default="none",
                    help="per-qubit BCE pos_weight from p (linear was used "
                         "on injected-mask labels historically; our labels "
                         "differ, so default is none)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--mwpm", action="store_true",
                    help="also evaluate the MWPM baseline on the val set")
    ap.add_argument("--smoke", action="store_true",
                    help="single config, 3 epochs, tiny batch count")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore <tag>.resume.pt and start training from "
                         "scratch (default: resume ??continue the global "
                         "epoch count; configs that already early-stopped "
                         "are skipped)")
    ap.add_argument("--continue-stopped", action="store_true",
                    help="resume training a config even if it already "
                         "early-stopped (patience starts fresh, trains "
                         "until early stopping triggers again)")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed torch / numpy at the start of every config "
                         "(model init and batch order). Unset = unseeded, "
                         "as in all runs before 2026-12-30. Use with "
                         "--ckpt-dir / --outdir so seeds do not overwrite "
                         "each other")
    ap.add_argument("--min-delta", type=float, default=0.0015,
                    help="minimum val-LER improvement that resets the "
                         "early-stopping patience (improvements below "
                         "this are statistical noise on the val set; "
                         "the best checkpoint still updates on any "
                         "improvement)")
    ap.add_argument("--config", default=None,
                    help="sweep-config JSON: loop training over its run "
                         "entries. Defaults to config.json's sweep "
                         "section when no selection args (-n/-p/-e/"
                         "--all/--smoke) are given; 'none' disables")
    # config.json's "train" section (repo root, if present) replaces the
    # hardcoded defaults; explicit CLI arguments and sweep entries still win
    opts = load_options("train")
    if opts:
        ap.set_defaults(**opts)
        print(f"config.json [train]: {opts}")
    args = ap.parse_args()
    # auto-sweep: no explicit config and no explicit selection -> pick up
    # the default sweep file if it exists
    if args.config == "none":
        args.config = None
    elif args.config is None and not (args.noise or args.rates
                                      or args.error_types or args.all
                                      or args.smoke):
        if has_sweep():
            args.config = str(CONFIG_PATH)
    return args


def ensure_coupling_json(backend="ibm_yonsei"):
    """Make sure a coupling_<backend>.json exists (fetch it if missing).

    Training itself never touches the coupling map ??it only matters for
    the circuit tests and the hardware steps ??so this is best-effort:
    without keys.json or network access it just prints a note and moves on
    (e.g. on offline slurm GPU nodes)."""
    if list(_ROOT.glob("coupling_*.json")):
        return
    keys_path = _ROOT / "keys.json"
    if not keys_path.exists():
        print("NOTE: no coupling_*.json and no keys.json ??skipping coupling "
              "fetch (training doesn't need it; hardware/tests do).")
        return
    try:
        import json
        from circuits.heavyhex.fetch_coupling import fetch
        keys = json.load(open(keys_path))
        from hardware.providers.ibm import resolve_instance
        fetch(backend, token=keys.get("ibm_API"),
              instance=resolve_instance(keys, backend), outdir=str(_ROOT))
    except Exception as e:
        print(f"WARNING: coupling fetch failed ({e}) ??continuing, "
              f"training doesn't need it.")


def evaluate(model, loader, mod, aux_weight, pos_weight, device,
             code="heavyhex", amp=False, distance=3):
    model.eval()
    q_logits, l_logits, y_qs, y_ls = [], [], [], []
    val_loss, nb, t_inf, n_inf = 0.0, 0, 0.0, 0
    with torch.no_grad():
        for xb, yq, yl in loader:
            t0 = time.time()
            with torch.amp.autocast("cuda", enabled=amp):
                ql, ll = model(xb)
            t_inf += time.time() - t0
            n_inf += xb.shape[0]
            loss, _, _ = mod.compute_loss(ql, ll, yq, yl, aux_weight, pos_weight)
            val_loss += loss.item()
            nb += 1
            q_logits.append(ql.float().cpu().numpy())
            l_logits.append(ll.float().cpu().numpy())
            y_qs.append(yq.cpu().numpy())
            y_ls.append(yl.cpu().numpy())
    q_logits = np.concatenate(q_logits)
    l_logits = np.concatenate(l_logits)
    y_q = np.concatenate(y_qs)
    y_l = np.concatenate(y_ls)
    return {
        "val_loss": val_loss / max(nb, 1),
        "ecr": ecr(q_logits, y_q),
        "acc": bit_accuracy(q_logits, y_q),
        "ler": ler_from_logits(l_logits, y_l),
        "parity_ler": parity_ler_from_qubit_logits(q_logits, y_l, code,
                                                   distance),
        "raw_ler": float(y_l.mean()),
        "inf_ms": (t_inf / max(n_inf, 1)) * 1000,
    }


def mwpm_ratio(cnn_ler, mwpm_ler):
    """CNN head-LER / MWPM LER on the same data; 'N/A' without MWPM."""
    if mwpm_ler is None or mwpm_ler == 0:
        return None
    return cnn_ler / mwpm_ler


def fmt_ratio(ratio):
    return f"{ratio:.4f}" if ratio is not None else "N/A"


def train_one(args, mod, noise, p, et, device):
    if getattr(args, "seed", None) is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    dtag = distance_tag(args.code, args.distance)
    print(f"\n{'=' * 70}\n>>> {args.model}/{args.code}/{dtag} | {noise} | "
          f"p={p} | {et} | cycles={args.cycles}")

    # GPU peak memory of this config (recorded in the summary and carried
    # across sessions through the resume state). Reset at the start of the
    # session so the peak covers the whole run, training and hybrid
    # evaluation; prev_peak holds the value of earlier sessions, if any.
    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        torch.cuda.init(); torch.cuda.reset_peak_memory_stats(device)
    prev_peak = {"alloc": None, "reserved": None}

    # flat layout: results/train/CNN_heavyhex_d3_c3_p0.005_dp0.001_....csv
    # ({MODEL}_{code}_<dtag>..., dtag = dataset_generation.distance_tag,
    #  c = number of QEC cycles; the error type is omitted since the grid
    #  is X-only).
    # Paths come first so the early-stopped skip below can decide without
    # loading the (large) training split.
    tag = f"{args.code}_{dtag}_c{args.cycles}_p{p}_{noise_tag(noise)}"
    if getattr(args, "run_name", ""):
        tag += f"_{args.run_name}"
    prefix = model_prefix(args.model)
    result_dir = Path(args.outdir)
    ckpt_dir = Path(args.ckpt_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = result_dir / f"{prefix}_{tag}.csv"
    ckpt_path = ckpt_dir / f"{prefix}_{tag}.pt"
    resume_path = ckpt_dir / f"{prefix}_{tag}.resume.pt"

    def mwpm_baseline():
        """MWPM on the same val data (npz-based, cheap) so every report
        can carry the LER/MWPM ratio column."""
        if not args.mwpm:
            return None
        from baseline.mwpm import mwpm_ler_from_dataset
        from model.data import npz_path
        v = mwpm_ler_from_dataset(
            npz_path(args.data_dir, args.code, noise, "test",
                     args.cycles, p, et, args.distance))
        print(f"    MWPM baseline LER (val data): {v:.4f}")
        return v

    def hybrid_lers():
        """MWPM+ML / ML+MWPM LER of the best checkpoint on the val data
        (decoders/hybrid.py). Runs with --mwpm, like the MWPM baseline."""
        if not args.mwpm or not ckpt_path.exists():
            return {}
        from decoders.hybrid import hybrid_predictions
        from evaluation.metrics import ler
        feats, y_q, y_l = (t.cpu().numpy() for t in load_split(
            args.data_dir, args.code, noise, "test", args.cycles, p, et,
            "cpu", args.distance))
        best_model = get_model_class(args.model)(
            in_channels=2 * args.cycles,
            num_qubits=code_spec(args.code, args.distance)["num_qubits"],
            code=args.code, distance=args.distance)
        best_model.load_state_dict(torch.load(
            ckpt_path, map_location="cpu",
            weights_only=False)["model_state_dict"])
        hyb = hybrid_predictions(best_model.to(device), mod, feats, y_q,
                                 args.code, args.distance)
        out = {"mwpm_ml_ler": ler(hyb["mwpm_ml"], y_l),
               "ml_mwpm_ler": ler(hyb["ml_mwpm"], y_l)}
        print(f"    hybrid LER (val data): MWPM+ML {out['mwpm_ml_ler']:.4f}"
              f" | ML+MWPM {out['ml_mwpm_ler']:.4f}")
        return out

    def session_peak_mib():
        """This session's CUDA peak memory (allocated, reserved) in MiB,
        or (None, None) when the device is not CUDA."""
        if not is_cuda:
            return None, None
        return (int(torch.cuda.max_memory_allocated(device) // 2**20),
                int(torch.cuda.max_memory_reserved(device) // 2**20))

    def peak_mib():
        """GPU peak memory to record: the max of the value carried in the
        loaded resume state (an earlier session) and this session's peak,
        in MiB. (None, None) when the device is not CUDA."""
        alloc, reserved = session_peak_mib()
        if alloc is None:
            return None, None
        if prev_peak["alloc"] is not None:
            alloc = max(alloc, int(prev_peak["alloc"]))
        if prev_peak["reserved"] is not None:
            reserved = max(reserved, int(prev_peak["reserved"]))
        return alloc, reserved

    def summary_row(best, raw_val, total, mwpm_ler):
        row = {"model": args.model, "noise": noise, "p": p, "type": et,
               **best, "raw_ler": raw_val, "total_epochs": total}
        if mwpm_ler is not None:
            row["mwpm_ler"] = mwpm_ler
        row["ler_mwpm_ratio"] = mwpm_ratio(best["ler"], mwpm_ler)
        row.update(hybrid_lers())
        # peak at the time the summary is written, i.e. after the hybrid
        # evaluation (which runs after the last per-epoch resume save)
        peak = peak_mib()
        write_summary(row, peak)
        save_resume_peak(peak)
        return row

    def save_resume_peak(peak):
        """Carry the summary's peak memory back into the resume state, so
        the next session starts from it (the per-epoch saves above saw
        only the training-phase peak, before the hybrid evaluation)."""
        peak_alloc, peak_reserved = peak
        if peak_alloc is None or not resume_path.exists():
            return
        state = torch.load(resume_path, map_location="cpu",
                           weights_only=False)
        if (state.get("gpu_peak_alloc_mib") == peak_alloc
                and state.get("gpu_peak_reserved_mib") == peak_reserved):
            return
        state["gpu_peak_alloc_mib"] = peak_alloc
        state["gpu_peak_reserved_mib"] = peak_reserved
        torch.save(state, resume_path)

    def write_summary(row, peak):
        """results/train/summary/<MODEL>_<tag>.csv: one line per decoder
        of this config (the model's head-LER at its best epoch, raw,
        MWPM and the two hybrids when --mwpm) - the input of
        analysis/gather_results.py. The two trailing GPU peak-memory
        columns (MiB) are the same on every line of the file."""
        from model.data import npz_path
        try:
            n_shots = int(np.load(npz_path(
                args.data_dir, args.code, noise, "test", args.cycles, p,
                et, args.distance))["logical_labels"].shape[0])
        except Exception:
            n_shots = ""
        lines = [(prefix, row["ler"]), ("raw", row["raw_ler"])]
        if row.get("mwpm_ler") is not None:
            lines.append(("MWPM", row["mwpm_ler"]))
        if "mwpm_ml_ler" in row:
            lines.append((f"MWPM+{prefix}", row["mwpm_ml_ler"]))
            lines.append((f"{prefix}+MWPM", row["ml_mwpm_ler"]))
        # unknown values (not CUDA, nothing recorded) become empty strings
        peak_alloc, peak_reserved = peak
        if peak_alloc is None:
            peak_alloc, peak_reserved = "", ""
        else:
            print(f"    GPU peak memory: alloc {peak_alloc} MiB, "
                  f"reserved {peak_reserved} MiB")
        sdir = result_dir / "summary"
        sdir.mkdir(parents=True, exist_ok=True)
        with open(sdir / f"{prefix}_{tag}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["decoder", "ler", "model", "code", "distance",
                        "cycles", "noise_profile", "p", "error_type",
                        "n_shots", "best_epoch", "total_epochs",
                        "gpu_peak_alloc_mib", "gpu_peak_reserved_mib"])
            for decoder, value in lines:
                w.writerow([decoder, f"{value:.6f}", args.model, args.code,
                            normalize_distance(args.code, args.distance),
                            args.cycles, noise, p, et, n_shots,
                            row["epoch"], row["total_epochs"],
                            peak_alloc, peak_reserved])

    # ---- early-stopped skip ------------------------------------------
    # A config whose previous session ended in early stopping is done:
    # skip the whole training loop (decided BEFORE loading the training
    # split) and only rebuild the summary/MWPM from the stored state.
    # --continue-stopped trains it further; --fresh restarts it.
    if (resume_path.exists() and not args.fresh
            and not args.continue_stopped):
        state = torch.load(resume_path, map_location="cpu",
                           weights_only=False)
        if state.get("stopped", False):
            best = state["best"]
            total = state["total_epochs"]
            # peak memory of the earlier session(s), for the summary
            prev_peak["alloc"] = state.get("gpu_peak_alloc_mib")
            prev_peak["reserved"] = state.get("gpu_peak_reserved_mib")
            print(f"    -> already early-stopped (best ep "
                  f"{best['epoch']}/{total} trained) ??skipping training "
                  f"(--continue-stopped to train more, --fresh to restart)")
            return summary_row(best, state.get("raw_ler", float("nan")),
                               total, mwpm_baseline())

    Xtr, yqtr, yltr = load_split(args.data_dir, args.code, noise, "train",
                                 args.cycles, p, et, device, args.distance)
    Xva, yqva, ylva = load_split(args.data_dir, args.code, noise, "test",
                                 args.cycles, p, et, device, args.distance)
    # model-specific input prep (the final-Z detector channel computed
    # from the final bits ??see model/graph.py)
    if hasattr(mod, "prepare_features"):
        Xtr = mod.prepare_features(Xtr, yqtr, args.code, args.distance)
        Xva = mod.prepare_features(Xva, yqva, args.code, args.distance)
    print(f"    train {tuple(Xtr.shape)}  val {tuple(Xva.shape)}  -> {device}")

    train_loader = FastTensorDataLoader(Xtr, yqtr, yltr,
                                        batch_size=args.batch_size, shuffle=True)
    val_loader = FastTensorDataLoader(Xva, yqva, ylva,
                                      batch_size=args.batch_size)

    spec = code_spec(args.code, args.distance)
    model_cls = get_model_class(args.model)
    model = model_cls(in_channels=2 * args.cycles,
                      num_qubits=spec["num_qubits"],
                      code=args.code, distance=args.distance).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    pos_weight = None
    if args.pos_weight != "none":
        w = (1.0 - p) / p
        if args.pos_weight == "sqrt":
            w = float(np.sqrt(w))
        pos_weight = torch.full((spec["num_qubits"],), w, device=device)

    # ---- epoch-level resume ------------------------------------------
    # <tag>.resume.pt carries the full training state (model+optimizer,
    # cumulative epoch count, global best record, stopped flag). When it
    # exists the run CONTINUES: epoch numbers are global across sessions
    # and the CSV is appended. Patience starts fresh in the session.
    best = {"ler": float("inf"), "ecr": 0.0, "acc": 0.0,
            "parity_ler": float("nan"), "epoch": 0}
    start_epoch, patience, resumed = 0, 0, False
    if resume_path.exists() and not args.fresh:
        state = torch.load(resume_path, map_location=device,
                           weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = state["total_epochs"]
        best = state["best"]
        # peak memory of the earlier session(s) (max is kept in the saves)
        prev_peak["alloc"] = state.get("gpu_peak_alloc_mib")
        prev_peak["reserved"] = state.get("gpu_peak_reserved_mib")
        resumed = True
        print(f"    resume: {start_epoch} epochs done, best LER "
              f"{best['ler']:.4f} @ ep {best['epoch']} ??continuing until "
              f"early stopping triggers"
              + (" again (--continue-stopped)" if state.get("stopped")
                 else ""))

    mwpm_ler = mwpm_baseline()

    # ---- AMP (config.json train.amp): fp16 autocast + GradScaler -----
    use_amp = bool(getattr(args, "amp", False)) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp:
        print("    AMP: fp16 autocast enabled")

    gepoch = start_epoch                     # last executed global epoch
    m = None
    append = resumed and csv_path.exists()
    with open(csv_path, "a" if append else "w", newline="") as f:
        writer = csv.writer(f)
        if not append:
            writer.writerow(["Epoch", "Train_Loss", "Val_Loss",
                             "Val_ECR (diagnostic, sim-only)", "Val_Acc",
                             "Val_LER", "Val_parity_LER (diagnostic)",
                             "Raw_LER", "LER/MWPM ratio", "Inference_ms"])
        for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
            gepoch = epoch
            model.train()
            train_loss, nb = 0.0, 0
            for xb, yq, yl in train_loader:
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    ql, ll = model(xb)
                    loss, _, _ = mod.compute_loss(ql, ll, yq, yl,
                                                  args.aux_weight,
                                                  pos_weight)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_loss += loss.item()
                nb += 1
            train_loss /= max(nb, 1)

            m = evaluate(model, val_loader, mod, args.aux_weight,
                         pos_weight, device, args.code, amp=use_amp,
                         distance=args.distance)
            ratio = mwpm_ratio(m["ler"], mwpm_ler)
            writer.writerow([epoch, f"{train_loss:.6f}",
                             f"{m['val_loss']:.6f}", f"{m['ecr']:.4f}",
                             f"{m['acc']:.4f}", f"{m['ler']:.4f}",
                             f"{m['parity_ler']:.4f}",
                             f"{m['raw_ler']:.4f}", fmt_ratio(ratio),
                             f"{m['inf_ms']:.4f}"])
            f.flush()
            print(f"    [Ep {epoch:02d}] loss {train_loss:.4f}/"
                  f"{m['val_loss']:.4f} | "
                  f"ECR (diagnostic, sim-only) {m['ecr']:.2%} | "
                  f"Acc {m['acc']:.2%} | LER {m['ler']:.4f} "
                  f"(raw {m['raw_ler']:.4f}) | "
                  f"parity_LER (diagnostic) {m['parity_ler']:.4f} | "
                  f"LER/MWPM ratio {fmt_ratio(ratio)} | pat {patience}")

            # min_delta early stopping: ANY improvement refreshes the
            # best checkpoint, but only an improvement larger than
            # min_delta (i.e. above validation-set statistical noise)
            # resets the patience counter.
            gain = best["ler"] - m["ler"]      # +inf on the first epoch
            if m["ler"] < best["ler"]:
                best = {"ler": m["ler"], "ecr": m["ecr"], "acc": m["acc"],
                        "parity_ler": m["parity_ler"], "epoch": epoch}
                torch.save({"model_state_dict": model.state_dict(),
                            "epoch": epoch, "best_epoch": epoch,
                            "total_epochs": epoch, "val_ler": m["ler"],
                            "val_ecr": m["ecr"], "config": vars(args),
                            "noise": noise, "p": p, "error_type": et},
                           ckpt_path)
            if gain > args.min_delta:
                patience = 0
            else:
                patience += 1
            stop_now = patience >= args.patience
            # training state for the next session (resume); stopped=True
            # makes re-runs skip this config entirely. gpu_peak_*_mib is
            # the max over all sessions of this config so far; the
            # hybrid-evaluation peak is added after the summary is written
            # (save_resume_peak in summary_row).
            peak_alloc, peak_reserved = peak_mib()
            torch.save({"model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "total_epochs": epoch, "best": best,
                        "raw_ler": m["raw_ler"], "stopped": stop_now,
                        "gpu_peak_alloc_mib": peak_alloc,
                        "gpu_peak_reserved_mib": peak_reserved},
                       resume_path)
            if stop_now:
                print("    -> early stopping")
                break

    # keep the best checkpoint's cumulative-epoch count current so the
    # reports can show "weight from epoch <best> out of <total> trained"
    if ckpt_path.exists() and gepoch > start_epoch:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ck["total_epochs"] = gepoch
        torch.save(ck, ckpt_path)

    raw_val = (m["raw_ler"] if m is not None
               else float(ylva.float().mean().item()))
    return summary_row(best, raw_val, gepoch, mwpm_ler)


def expand_config(args):
    """--config JSON -> one args namespace per run entry.

    A sweep run that omits "noise" trains the FULL noise grid ??the same
    expansion make_dataset.py uses for the sweep ??so one pipeline pass
    generates and trains identical combos. (Explicit -n / run "noise"
    keys still narrow it; without a sweep the plain-CLI default remains
    the first profile unless --all.)
    An explicit -n on the command line wins over the sweep's "noise"
    (the pipeline trains the sweep's models on a QPU calibration profile
    with --config config.json -n <profile>)."""
    from dataset_generation import load_sweep
    run_list = []
    for run in load_sweep(args.config):
        ra = argparse.Namespace(**vars(args))
        ra.run_name = run.pop("name", "")
        for k, v in run.items():
            if k == "noise" and args.noise:
                continue
            setattr(ra, k, v)
        if not ra.noise:
            ra.noise = list(ALL_NOISE)
        run_list.append(ra)
    return run_list


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_list = expand_config(args) if args.config else [args]

    ensure_coupling_json()
    require_implemented(args.code, args.distance)
    mod = get_model_module(args.model)
    print(f"model module: {mod.__name__} | device: {device}"
          + (f" | sweep: {args.config} ({len(run_list)} runs)"
             if args.config else ""))

    rows = []
    for ra in run_list:
        # sweep entries may override the model per run ("model" key), so
        # resolve the module per entry (importlib caches repeats)
        mod = get_model_module(ra.model)
        noises = ra.noise or (ALL_NOISE if ra.all else [ALL_NOISE[0]])
        rates = ra.rates or (ERROR_RATES if (ra.all or not ra.smoke)
                             else [ERROR_RATES[0]])
        etypes = ra.error_types or ERROR_TYPES
        if ra.smoke:
            ra.epochs = min(ra.epochs, 3)
            noises, rates = noises[:1], rates[:1]

        for noise in noises:
            for p in rates:
                for et in etypes:
                    try:
                        rows.append(train_one(ra, mod, noise, p, et, device))
                    except FileNotFoundError as e:
                        print(f"    skipped: {e}")
                    except NotImplementedError as e:
                        print(f"\nERROR: model/{ra.model}.py is not "
                              f"implemented yet ({e})")
                        sys.exit(1)

    if rows:
        print(f"\n{'=' * 70}\nSummary (best epoch per config; official "
              f"metric = head-LER, 'ler' column)")
        cols = [("model", "model"),
                ("noise", "noise"), ("p", "p"), ("type", "type"),
                ("epoch", "best_ep"), ("total_epochs", "total_ep"),
                ("ecr", "ECR (diagnostic, sim-only)"),
                ("acc", "acc"), ("raw_ler", "raw_ler"), ("ler", "ler"),
                ("parity_ler", "parity_LER (diagnostic)")]
        if any(r.get("mwpm_ler") is not None for r in rows):
            cols.append(("mwpm_ler", "mwpm_ler"))
        cols.append(("ler_mwpm_ratio", "LER/MWPM ratio"))

        def cell(r, key):
            v = r.get(key)
            if key == "ler_mwpm_ratio":
                return fmt_ratio(v)
            if isinstance(v, float):
                return f"{v:.4f}"
            return str(v) if v is not None else ""

        widths = [max(len(label), 8) for _, label in cols]
        print(" | ".join(f"{label:>{w}}"
                         for (_, label), w in zip(cols, widths)))
        def hybrid_row(r, label, key):
            """Summary line of one hybrid: same config columns, the
            hybrid's LER in the 'ler' column, model-only columns blank."""
            h = {"model": label, "noise": r["noise"], "p": r["p"],
                 "type": r["type"], "raw_ler": r["raw_ler"],
                 "ler": r[key], "mwpm_ler": r.get("mwpm_ler"),
                 "ler_mwpm_ratio": mwpm_ratio(r[key], r.get("mwpm_ler"))}
            return " | ".join(f"{cell(h, k):>{w}}"
                              for (k, _), w in zip(cols, widths))

        for r in rows:
            print(" | ".join(f"{cell(r, key):>{w}}"
                             for (key, _), w in zip(cols, widths)))
            if "mwpm_ml_ler" in r:
                prefix = model_prefix(r["model"])
                print(hybrid_row(r, f"MWPM+{prefix}", "mwpm_ml_ler"))
                print(hybrid_row(r, f"{prefix}+MWPM", "ml_mwpm_ler"))


if __name__ == "__main__":
    main()
