#!/usr/bin/env python3
"""
MWPM baseline decoder (PyMatching, Stim DEM based)
==================================================
heavyhex / surface: builds a matching decoder from the abstract Stim
circuit's detector error model (the color code has no such route and uses
the exact minimum-weight decoder of baseline/mwpm_color.py through the
same functions):
    stim.Circuit.detector_error_model(decompose_errors=True)
      -> pymatching.Matching.from_detector_error_model(...)

Works on both data sources:
  * Stim datasets: detectors are reconstructed from (features, labels) via
    heavyhex33_stim.detectors_from_tensor
  * hardware runs: detectors come from check_values() output + final data
    bits via heavyhex33_stim.detectors_from_dataset

Both reconstructions follow the exact detector order of
heavyhex33_stim._append_detectors, so the same Matching object decodes
either stream. The predicted observable flip is compared against the true
logical flip to produce the LER.

Usage (evaluate one dataset file and print a table):
  python baseline/mwpm.py -n realistic/dp0.001_mf0.01_rf0.01_gd0.008 -p 0.005
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pymatching

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from dataset_generation import (  # noqa: E402
    CODES, distance_tag, require_implemented)
from dataset_generation.heavyhex33_stim import (  # noqa: E402
    build_stim_circuit, detectors_from_tensor, detectors_from_dataset,
    noise_tag, is_qpu_profile, NOISE_PROFILES,
    ERROR_RATES, ERROR_TYPES, ALL_NOISE)
from evaluation.metrics import ler  # noqa: E402


def build_matching(num_cycles, error_type, p, noise_profile,
                   code="heavyhex", distance=3):
    """Matching decoder from the DEM of the noisy reference circuit.

    Plain 4-parameter profiles use the code's abstract circuit (25q
    heavy-hex / rotated surface); QPU calibration profiles (mode: qpu_avg_v1)
    use the code's hardware-shaped circuit — detectors follow the same
    order either way, so the same detector reconstructions feed any of
    the Matching objects."""
    require_implemented(code, distance)
    if code == "color":
        # no DEM route for the color code (baseline/mwpm_color.py): an
        # exact noise-independent minimum-weight lookup instead
        from baseline.mwpm_color import MinWeightDecoder
        return MinWeightDecoder(distance)
    if code == "surface":
        if is_qpu_profile(noise_profile):
            from dataset_generation.rotatedSurface_qpu_stim import (
                build_rotatedSurface_qpu_stim_circuit)
            prof = (NOISE_PROFILES[noise_profile]
                    if isinstance(noise_profile, str) else noise_profile)
            circuit = build_rotatedSurface_qpu_stim_circuit(
                num_cycles, error_type, p, prof, distance=distance)
        else:
            from dataset_generation.rotatedSurface_stim import (
                build_rotatedSurface_stim_circuit)
            circuit = build_rotatedSurface_stim_circuit(
                num_cycles, error_type, p, noise_profile, distance=distance)
    elif is_qpu_profile(noise_profile):
        from dataset_generation.heavyhex37_qpu_stim import (
            build_qpu_stim_circuit)
        prof = (NOISE_PROFILES[noise_profile]
                if isinstance(noise_profile, str) else noise_profile)
        circuit = build_qpu_stim_circuit(num_cycles, error_type, p, prof)
    else:
        circuit = build_stim_circuit(num_cycles, error_type, p,
                                     noise_profile)
    dem = circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


def decode_ler(matching, detectors, true_logical):
    """Batch-decode detector vectors -> (LER, predicted flips)."""
    pred = np.asarray(matching.decode_batch(detectors), dtype=np.uint8)
    pred = pred.reshape(pred.shape[0], -1)[:, 0]
    return ler(pred, true_logical), pred


def mwpm_ler_from_dataset(npz_file, matching=None):
    """Evaluate MWPM LER on a saved dataset npz (any code; the npz's
    "code" / "distance" fields select the detector reconstruction,
    heavyhex (3,3) when absent — files written before those axes)."""
    d = np.load(npz_file)
    code = str(d["code"]) if "code" in d.files else "heavyhex"
    distance = int(d["distance"]) if "distance" in d.files else 3
    require_implemented(code, distance)
    if matching is None:
        matching = build_matching(int(d["num_cycles"]), str(d["error_type"]),
                                  float(d["error_rate"]),
                                  str(d["noise_profile"]), code, distance)
    if code == "color":
        from baseline.mwpm_color import decode_ler as color_decode_ler
        return color_decode_ler(matching, d["labels"],
                                d["logical_labels"])[0]
    if code == "surface":
        from dataset_generation.rotatedSurface_stim import (
            detectors_from_tensor_rotatedSurface)
        det = detectors_from_tensor_rotatedSurface(d["features"], d["labels"],
                                                   distance)
    else:
        det = detectors_from_tensor(d["features"], d["labels"])
    return decode_ler(matching, det, d["logical_labels"])[0]


def mwpm_ler_from_hardware(check_mat, dat, num_cycles, matching,
                           code="heavyhex", return_pred=False, distance=3):
    """Evaluate MWPM LER on hardware data.

    check_mat: (shots, N_CHECKS*C) check-value matrix (check_values()
               through the code's check_matrix layout)
    dat:       (shots, num_data) final data bits
    return_pred=True also returns the per-shot predicted logical flips
    (for per-PUB spread statistics in hardware reports).
    """
    require_implemented(code, distance)
    if code == "color":
        from baseline.mwpm_color import decode_ler as color_decode_ler
        from dataset_generation.color_stim import logical_label_color
        l, pred = color_decode_ler(matching, dat,
                                   logical_label_color(dat, distance))
        return (l, pred) if return_pred else l
    if code == "surface":
        from dataset_generation.rotatedSurface_stim import (
            detectors_from_dataset_rotatedSurface,
            logical_label_rotatedSurface)
        det = detectors_from_dataset_rotatedSurface(check_mat, dat,
                                                    num_cycles, distance)
        l, pred = decode_ler(
            matching, det, logical_label_rotatedSurface(dat, distance))
    else:
        from dataset_generation.heavyhex33_stim import logical_label
        det = detectors_from_dataset(check_mat, dat, num_cycles)
        l, pred = decode_ler(matching, det, logical_label(dat))
    return (l, pred) if return_pred else l


def main():
    ap = argparse.ArgumentParser(description="MWPM baseline evaluation")
    ap.add_argument("-n", "--noise", nargs="+", default=ALL_NOISE)
    ap.add_argument("-p", "--rates", nargs="+", type=float, default=ERROR_RATES)
    ap.add_argument("-e", "--error-types", nargs="+", default=ERROR_TYPES)
    ap.add_argument("--code", choices=list(CODES), default="heavyhex",
                    help="code family (dataset/<code>/ subtree)")
    ap.add_argument("--distance", type=int, default=3,
                    help="code distance (heavyhex: 3 or 33 = (3,3), 35, "
                         "53; surface / color: 3, 5)")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-dir", default=str(_ROOT / "dataset"))
    args = ap.parse_args()

    print(f"{'noise':<42} {'p':>6} {'type':>4} {'raw_LER':>8} {'MWPM_LER':>9}")
    for noise in args.noise:
        for p in args.rates:
            for et in args.error_types:
                f = (Path(args.data_dir) / args.code / noise_tag(noise) /
                     f"{args.split}_{distance_tag(args.code, args.distance)}"
                     f"_c{args.cycles}_p{p}_{et}.npz")
                if not f.exists():
                    print(f"{noise:<42} {p:>6} {et:>4}   (missing: {f.name})")
                    continue
                d = np.load(f)
                raw = float(np.asarray(d["logical_labels"]).mean())
                mler = mwpm_ler_from_dataset(f)
                print(f"{noise:<42} {p:>6} {et:>4} {raw:>8.4f} {mler:>9.4f}")


if __name__ == "__main__":
    main()
