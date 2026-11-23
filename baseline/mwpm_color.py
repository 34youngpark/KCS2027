#!/usr/bin/env python3
"""
Color code decoders of the final data syndrome (d = 3, 5)
=========================================================
The pipeline baseline is MinWeightDecoder, an EXACT minimum-weight
lookup of the Z (face) syndrome of the final data readout. It is exact
because the tables are small: there are 2^F syndromes (F faces: 3 at
d = 3, 9 at d = 5) and 2^n error patterns (n data qubits: 7 at d = 3,
19 at d = 5). The constructor enumerates every data pattern and keeps,
for each syndrome, a correction of minimum Hamming weight; ties go to
the correction with the smallest integer value sum_q c_q << q. Every
syndrome is reachable, so the table covers all of them. The decoder
depends only on the final-data syndrome and ignores the syndrome
history.

RestrictionDecoder is the KCS reference decoder
(KCS ionq_experiment/decoders/mwpm_colorcode_decoder.py,
MWPMColorCodeDecoder), kept unchanged and used by no pipeline baseline:

  1. for each color pair (RG, RB, GB) keep only the faces of those two
     colors; every data qubit is then in at most two faces, so
     pymatching.Matching(sub H) applies; decode the restricted syndrome
  2. keep the corrections that reproduce the FULL syndrome and take the
     lightest one
  3. if none does, fall back to the single-error lookup (a correction of
     one qubit whose face pattern equals the syndrome, else no
     correction)

It reproduces only part of the d = 5 syndromes (169 of 512), which is
why the pipeline baseline moved to MinWeightDecoder.

The DEM route of baseline/mwpm.py does not carry over to the color code:
a data error flips up to three faces, and Stim cannot decompose the d = 5
detector error model into graphlike errors (decompose_errors fails).

Both decoders read the Z syndrome of the final data readout
(H_z . final bits) and predict the logical flip as the parity of their
correction over logical Z. They expose the same interface: attributes
distance, num_qubits, H, logical_z, table and consistent, and methods
syndrome, decode_batch, logical and predict.
"""
import sys
from pathlib import Path

import numpy as np
import pymatching

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from circuits.color.colorcode import color_def  # noqa: E402
from evaluation.metrics import ler  # noqa: E402

COLOR_PAIRS = (("R", "G"), ("R", "B"), ("G", "B"))


class RestrictionDecoder:
    """Per-qubit color-code decoder of a Z (face) syndrome.

    H          (num_faces, num_qubits) uint8
    logical_z  data indices of logical Z
    table      (2^F, num_qubits) uint8: correction of syndrome index
               sum_i s_i << i
    consistent (2^F,) bool: the tabulated correction reproduces the
               syndrome"""

    def __init__(self, distance=3):
        S = color_def(distance)
        self.distance = S.DISTANCE
        self.num_qubits = S.NUM_DATA
        self.H = S.parity_check().astype(np.uint8)
        self.logical_z = list(S.LOGICAL_Z_IDX)
        f = S.N_FACES
        self._weights = (1 << np.arange(f)).astype(np.int64)

        self._restrictions = []
        for c1, c2 in COLOR_PAIRS:
            rows = [i for i, c in enumerate(S.FACE_COLORS) if c in (c1, c2)]
            self._restrictions.append(
                (rows, pymatching.Matching(self.H[rows])))
        self._single = {tuple(self.H[:, q].tolist()): q
                        for q in range(self.num_qubits)}

        self.table = np.zeros((1 << f, self.num_qubits), dtype=np.uint8)
        for k in range(1 << f):
            s = ((k >> np.arange(f)) & 1).astype(np.uint8)
            self.table[k] = self._decode_one(s)
        syn = (self.table.astype(np.int64) @ self.H.T.astype(np.int64)) & 1
        self.consistent = (syn @ self._weights) == np.arange(1 << f)

    def _decode_one(self, s):
        corr = np.zeros(self.num_qubits, dtype=np.uint8)
        if not s.any():
            return corr
        best = None
        for rows, matching in self._restrictions:
            if not s[rows].any():
                continue
            c = np.asarray(matching.decode(s[rows]), dtype=np.uint8)
            if np.array_equal((self.H @ c) % 2, s) and (
                    best is None or c.sum() < best.sum()):
                best = c
        if best is not None:
            return best
        q = self._single.get(tuple(s.tolist()))
        if q is not None:
            corr[q] = 1
        return corr

    def syndrome(self, bits):
        """(shots, num_qubits) data bits -> (shots, num_faces)."""
        bits = np.asarray(bits).astype(np.int64)
        return ((bits @ self.H.T.astype(np.int64)) & 1).astype(np.uint8)

    def decode_batch(self, syndrome):
        """(shots, num_faces) -> (shots, num_qubits) correction mask."""
        syndrome = np.asarray(syndrome).astype(np.int64)
        return self.table[syndrome @ self._weights]

    def logical(self, correction):
        c = np.asarray(correction).astype(np.int64)
        return (c[:, self.logical_z].sum(axis=1) & 1).astype(np.uint8)

    def predict(self, final_bits):
        """Final data bits -> predicted logical Z flips (baseline)."""
        return self.logical(self.decode_batch(self.syndrome(final_bits)))


class MinWeightDecoder(RestrictionDecoder):
    """Exact minimum-weight color-code decoder of a Z syndrome: the
    pipeline baseline. Same interface as RestrictionDecoder (the
    methods are inherited).

    H          (num_faces, num_qubits) uint8
    logical_z  data indices of logical Z
    table      (2^F, num_qubits) uint8: minimum-Hamming-weight
               correction of syndrome index sum_i s_i << i; ties go to
               the smallest integer value sum_q c_q << q
    consistent (2^F,) bool: always True (every syndrome is reachable)"""

    def __init__(self, distance=3):
        S = color_def(distance)
        self.distance = S.DISTANCE
        self.num_qubits = S.NUM_DATA
        self.H = S.parity_check().astype(np.uint8)
        self.logical_z = list(S.LOGICAL_Z_IDX)
        f = S.N_FACES
        n = self.num_qubits
        self._weights = (1 << np.arange(f)).astype(np.int64)

        # enumerate all 2^n data patterns; syndrome k = sum_i s_i << i
        idx = np.arange(1 << n, dtype=np.int64)
        pats = (idx[:, None] >> np.arange(n)) & 1
        syn = ((pats @ self.H.T.astype(np.int64)) & 1) @ self._weights
        weight = pats.sum(axis=1)
        order = np.lexsort((idx, weight))       # weight, then integer
        uniq, first = np.unique(syn[order], return_index=True)
        if uniq.size != (1 << f):
            raise ValueError(
                f"d = {distance} color code: only {uniq.size} of "
                f"{1 << f} syndromes are reachable")
        self.table = pats[order[first]].astype(np.uint8)
        got = ((self.table.astype(np.int64) @ self.H.T.astype(np.int64))
               & 1)
        self.consistent = ((got @ self._weights) == np.arange(1 << f))


def decode_ler(decoder, final_bits, true_logical):
    """(LER, predicted flips) of a color decoder (MinWeightDecoder or
    RestrictionDecoder) on the final data syndrome."""
    pred = decoder.predict(final_bits)
    return ler(pred, true_logical), pred
