"""Accuracy, spike activity and an operation-count energy estimate.

The energy estimate follows the usual convention in the SNN literature: count the
multiply-accumulates (MACs) a conventional network needs and the accumulates (ACs) a
spiking network needs, and weight them by per-operation energy. A spike is a binary
event, so a synapse receiving one only adds its weight to the target neuron, with no
multiply.

What is counted, per image:
  ANN:             784*H + H*10 MACs (both weight layers).
  SNN, direct:     784*H MACs for fc1 (computed once, the input is constant)
                   + hidden spikes * 10 ACs for fc2
                   + (H + 10) * T MACs for the membrane leak beta * U.
  SNN, rate:       input spikes * H ACs for fc1
                   + hidden spikes * 10 ACs for fc2
                   + (H + 10) * T MACs for the leak.
Biases, activations, thresholds and memory access are ignored. Memory access usually
dominates on real hardware, so treat the energy column as a rough proxy for compute,
not a hardware measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from snn.config import Config
from snn.data import NUM_CLASSES, NUM_PIXELS, Split, batches
from snn.model import SNN, snn_loss, snn_predict

# Energy per operation for 32-bit float arithmetic in 45 nm CMOS (Horowitz, ISSCC 2014):
# a multiply costs 3.7 pJ and an add 0.9 pJ.
E_MAC_PJ = 4.6
E_AC_PJ = 0.9


@dataclass
class EvalResult:
    loss: float
    accuracy: float  # fraction correct
    hidden_rate: float  # mean spikes per hidden neuron per time step (SNN only)
    macs: float  # per image
    acs: float  # per image

    @property
    def energy_nj(self) -> float:
        return (self.macs * E_MAC_PJ + self.acs * E_AC_PJ) / 1000.0


def ann_macs(hidden: int) -> int:
    return NUM_PIXELS * hidden + hidden * NUM_CLASSES


def snn_ops(
    hidden: int, num_steps: int, encoding: str, in_spikes: float, hidden_spikes: float
) -> tuple[float, float]:
    """(MACs, ACs) per image, given the mean number of input and hidden spikes per image."""
    leak_macs = (hidden + NUM_CLASSES) * num_steps
    acs = hidden_spikes * NUM_CLASSES
    if encoding == "rate":
        acs += in_spikes * hidden
        return float(leak_macs), float(acs)
    return float(NUM_PIXELS * hidden + leak_macs), float(acs)


@torch.no_grad()
def evaluate(model: nn.Module, split: Split, config: Config) -> EvalResult:
    model.eval()
    n = len(split)
    total_loss = correct = in_spikes = hidden_spikes = 0.0

    for x, y in batches(split, config.batch_size):
        if isinstance(model, SNN):
            out = model(x)
            loss = snn_loss(out.out_mem, y)
            pred = snn_predict(out.out_spk, out.out_mem)
            hidden_spikes += out.hidden_spk.sum().item()
            if out.in_spk is not None:
                in_spikes += out.in_spk.sum().item()
        else:
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            pred = logits.argmax(dim=1)
        total_loss += loss.item() * len(y)
        correct += (pred == y).sum().item()

    if isinstance(model, SNN):
        macs, acs = snn_ops(
            config.hidden, config.num_steps, config.encoding, in_spikes / n, hidden_spikes / n
        )
        hidden_rate = hidden_spikes / (n * config.hidden * config.num_steps)
    else:
        macs, acs, hidden_rate = float(ann_macs(config.hidden)), 0.0, 0.0

    return EvalResult(total_loss / n, correct / n, hidden_rate, macs, acs)
