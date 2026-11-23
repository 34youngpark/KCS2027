#!/usr/bin/env python3
"""
Dual-head APPNP decoder on the detector graph.

KCS original: ../KCS/stim_simulation/models/appnp.py (class APPNP).
Changes from the original:
  * two heads (per-qubit + logical) instead of one output layer: the
    original's last Linear becomes head_qubit and a parallel head_logical
    is added on the same features
  * nodes are Stim detectors from model/graph.GraphBuilder (final-Z
    detectors included) instead of (stabilizer, round) nodes; the graph
    is built inside the model, so forward takes only x
  * message passing uses the shared normalized adjacency
    self.adj = D^-1/2 (A+I) D^-1/2 (the original multiplies by the raw
    0/1 adjacency without self-loops)
  * "appnp" adds a nonlinear readout (Linear + ReLU per node after the
    propagation loop); "appnp_kcs" keeps the original linear readout

Input : (B, 2*num_cycles + 1, H, W) uint8 AUGMENTED syndrome tensor
        (prepare_features). self.node_inputs(x) turns it into node
        features (B, N, IN_FEATS) = [detector bit, 6 static features].
Output: qubit_logits   (B, num_qubits) - per-qubit X-error head
                                         (diagnostics: ECR, parity_LER)
        logical_logits (B, 1)          - logical Z flip head
                                         (official metric: head-LER)

Architecture (h: node states (B, N, .), N = self.num_nodes):
  lin1         Linear(IN_FEATS, hidden_dim); z = ReLU(lin1(h))
  propagate    h = z; K times: h = (1 - alpha) * (self.adj @ h) + alpha * z
  readout      readout="mlp" (appnp, default): h = ReLU(lin_out(h))
               readout="linear" (appnp_kcs): h passed through unchanged
  flatten      (B, N * hidden_dim)
  head_qubit   Linear(N * hidden_dim, num_qubits)
  head_logical Linear(N * hidden_dim, 1)

Why the default readout is nonlinear: the only per-sample input of a node
is one detector bit, and any function of a single 0/1 bit is affine in it.
Propagation and the heads are linear, so with a linear readout the logits
are an affine function of the detector bits and the model cannot represent
parities. A ReLU right after the propagation would not help (the
propagated values are non-negative), so the ReLU goes after a per-node
Linear on the propagated states.

Registry: "appnp" selects this default (nonlinear readout), "appnp_kcs"
(APPNPKCSDecoder) keeps the original KCS linear-readout structure.

Pure torch only - no torch_geometric or other graph libraries.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: F401

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from model.common import (  # noqa: E402,F401
    GraphDecoderBase, IN_FEATS, dual_head_loss)
from model.graph import augment_features  # noqa: E402

NUM_QUBITS = 17


def prepare_features(features, final_bits, code="heavyhex", distance=3):
    """Dataset tensor (B,2C,H,W) + final bits (B,num_qubits) -> augmented input.

    train.py passes the per-qubit flip labels; hardware/run_hw.py passes
    the measured final data bits. Same detector bits either way (see
    model/graph.py)."""
    return augment_features(features, final_bits, code, distance)


class APPNPDecoder(GraphDecoderBase):
    """in_channels = 2*num_cycles (same convention as the CNN)."""

    def __init__(self, in_channels=6, num_qubits=NUM_QUBITS,
                 code="heavyhex", distance=3,
                 hidden_dim=16, K=10, alpha=0.1, readout="mlp"):
        super().__init__(in_channels, code, distance)
        if readout not in ("mlp", "linear"):
            raise ValueError(f"unknown readout '{readout}' "
                             f"(available: ['mlp', 'linear'])")
        self.K = K
        self.alpha = alpha
        self.readout = readout
        self.lin1 = nn.Linear(IN_FEATS, hidden_dim)
        if readout == "mlp":
            self.lin_out = nn.Linear(hidden_dim, hidden_dim)
        self.head_qubit = nn.Linear(self.num_nodes * hidden_dim, num_qubits)
        self.head_logical = nn.Linear(self.num_nodes * hidden_dim, 1)

    def forward(self, x):
        h = self.node_inputs(x)                          # (B, N, IN_FEATS)
        z = h = F.relu(self.lin1(h))
        for _ in range(self.K):
            h = (1 - self.alpha) * (self.adj @ h) + self.alpha * z
        if self.readout == "mlp":
            h = F.relu(self.lin_out(h))                  # nonlinear readout
        out = h.flatten(1)                               # (B, N * hidden)
        return self.head_qubit(out), self.head_logical(out)


class APPNPKCSDecoder(APPNPDecoder):
    """APPNP with the linear readout: the original KCS structure."""

    def __init__(self, in_channels=6, num_qubits=NUM_QUBITS,
                 code="heavyhex", distance=3,
                 hidden_dim=16, K=10, alpha=0.1):
        super().__init__(in_channels=in_channels, num_qubits=num_qubits,
                         code=code, distance=distance, hidden_dim=hidden_dim,
                         K=K, alpha=alpha, readout="linear")


def compute_loss(qubit_logits, logical_logits, y_qubit, y_logical,
                 aux_weight=0.5, qubit_pos_weight=None):
    """Return (total_loss, loss_logical, loss_qubit) - model.common."""
    return dual_head_loss(qubit_logits, logical_logits, y_qubit, y_logical,
                          aux_weight, qubit_pos_weight)
