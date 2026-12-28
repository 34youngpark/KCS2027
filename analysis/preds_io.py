#!/usr/bin/env python3
"""
Reader for the per-shot prediction files written by
`hardware/run_hw.py analyze --save-preds`
(results/hardware/preds/<backend>_<code>_<timestamp>.npz).

    from analysis.preds_io import load_preds
    P = load_preds("results/hardware/preds/ibm_yonsei_rotatedSurface_20261205-004714.npz")
    P.y            # (shots,) uint8 true logical flip
    P.preds        # {decoder label: (shots,) uint8 predicted flip}
    P.detectors    # (shots, 2C, H, W) uint8 syndrome tensor
    P.final_bits   # (shots, num_qubits) uint8
    P.pub_bounds   # [(start, end), ...] per PUB
    P.model_mean("CNN")  # mean prediction-correctness over the 9 generic ckpts
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GENERIC = re.compile(r"_dp0\.\d+_mf")       # generic-grid checkpoint name
QPU = re.compile(r"ibm_yonsei_.*avg")       # device-calibration checkpoint


@dataclass
class Preds:
    path: Path
    y: np.ndarray
    preds: dict
    detectors: np.ndarray
    final_bits: np.ndarray
    pub_shots: np.ndarray
    pub_bounds: list = field(default_factory=list)

    @property
    def shots(self):
        return int(self.y.shape[0])

    def correct(self, label):
        """(shots,) bool: decoder `label` predicted the logical flip."""
        return self.preds[label] == self.y

    def labels(self, prefix=None, generic_only=True, hybrids=False):
        """Decoder labels. prefix: 'CNN', 'MWPM', ... (the part before
        ' ('); generic_only drops device-calibration checkpoints;
        hybrids=False drops 'A+B' labels."""
        out = []
        for k in self.preds:
            head = k.split(" (")[0]
            if not hybrids and "+" in head:
                continue
            if prefix is not None and head != prefix:
                continue
            if generic_only and "(" in k and not GENERIC.search(k):
                continue
            out.append(k)
        return out

    def model_correct(self, prefix, generic_only=True):
        """(shots,) float in [0,1]: fraction of this model's checkpoints
        that were correct on each shot. Its mean is the model's
        checkpoint-averaged LER complement, i.e. 1 - LER as reported."""
        ks = self.labels(prefix, generic_only)
        if not ks:
            raise KeyError(f"no decoder '{prefix}' in {self.path.name}")
        return np.mean([self.correct(k) for k in ks], axis=0)

    def ler(self, label):
        return float((self.preds[label] != self.y).mean())


def load_preds(path):
    path = Path(path)
    d = np.load(path, allow_pickle=True)
    names = list(d["decoders"])
    preds = {n: d[f"pred__{i}"] for i, n in enumerate(names)}
    pub = d["pub_shots"]
    edges = np.concatenate([[0], np.cumsum(pub)])
    bounds = [(int(edges[i]), int(edges[i + 1])) for i in range(len(pub))]
    return Preds(path, d["y_logical"], preds, d["detectors"],
                 d["final_bits"], pub, bounds)


def run_id(path):
    """'ibm_yonsei_rotatedSurface_20261205-004714' -> '20261205-004714'"""
    m = re.search(r"(\d{8}-\d{6})", Path(path).name)
    return m.group(1) if m else Path(path).stem
