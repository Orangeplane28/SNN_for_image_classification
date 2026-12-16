"""Spiking network and its non-spiking reference.

Both use the same layer sizes (784 -> hidden -> 10), so their difference is the
neuron model: leaky integrate-and-fire unrolled over time vs a single ReLU pass.
"""

from __future__ import annotations

from typing import NamedTuple

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import spikegen

from snn.config import Config
from snn.data import NUM_CLASSES, NUM_PIXELS


def lif_step(
    mem: torch.Tensor, cur: torch.Tensor, beta: float, threshold: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """One leaky integrate-and-fire update, written out by hand.

    This is what snn.Leaky computes with its default "subtract" reset (tests check that
    they agree). It is used in the notes; the network itself uses snn.Leaky, which adds
    the surrogate gradient needed for training.

        reset = 1 if the neuron spiked on the previous step (U[t-1] > threshold)
        U[t]  = beta * U[t-1] + I[t] - reset * threshold
        S[t]  = 1 if U[t] > threshold
    """
    reset = (mem > threshold).float()
    mem = beta * mem + cur - reset * threshold
    spk = (mem > threshold).float()
    return spk, mem


class SNNOutput(NamedTuple):
    out_spk: torch.Tensor  # [T, B, 10] output spikes
    out_mem: torch.Tensor  # [T, B, 10] output membrane potentials
    hidden_spk: torch.Tensor  # [T, B, H] hidden spikes
    in_spk: torch.Tensor | None  # [T, B, 784] input spikes (rate encoding only)


class SNN(nn.Module):
    """Two fully connected layers, each followed by a layer of LIF neurons.

    Each LIF neuron updates as U[t] = beta * U[t-1] + I[t] - S[t-1] * threshold and
    spikes (S[t] = 1) when U[t] exceeds the threshold. The spike's step function has
    no useful gradient, so snntorch backpropagates through a smooth surrogate
    (arctan by default) instead.
    """

    def __init__(self, hidden: int, beta: float, num_steps: int, encoding: str):
        super().__init__()
        self.num_steps = num_steps
        self.encoding = encoding
        self.fc1 = nn.Linear(NUM_PIXELS, hidden)
        self.lif1 = snn.Leaky(beta=beta)
        self.fc2 = nn.Linear(hidden, NUM_CLASSES)
        self.lif2 = snn.Leaky(beta=beta)

    def forward(self, x: torch.Tensor) -> SNNOutput:
        """x: [B, 784] pixel intensities in [0, 1]."""
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        if self.encoding == "rate":
            # Each pixel fires at each step with probability equal to its intensity.
            in_spk = spikegen.rate(x, num_steps=self.num_steps)
        else:
            # Direct encoding: the image is a constant input current, so fc1's output is
            # the same at every step and only needs computing once.
            in_spk = None
            cur1_const = self.fc1(x)

        out_spk, out_mem, hidden_spk = [], [], []
        for t in range(self.num_steps):
            cur1 = self.fc1(in_spk[t]) if in_spk is not None else cur1_const
            spk1, mem1 = self.lif1(cur1, mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            hidden_spk.append(spk1)
            out_spk.append(spk2)
            out_mem.append(mem2)

        return SNNOutput(torch.stack(out_spk), torch.stack(out_mem), torch.stack(hidden_spk), in_spk)


class ANN(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NUM_PIXELS, hidden), nn.ReLU(), nn.Linear(hidden, NUM_CLASSES)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(config: Config) -> nn.Module:
    if config.model == "ann":
        return ANN(config.hidden)
    return SNN(config.hidden, config.beta, config.num_steps, config.encoding)


def snn_loss(out_mem: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on the output membrane potential, averaged over time steps.

    Averaging (instead of summing) keeps the loss scale independent of T, so runs with
    different numbers of time steps see comparable gradients.
    """
    T, B, C = out_mem.shape
    return nn.functional.cross_entropy(out_mem.reshape(T * B, C), targets.repeat(T))


def snn_predict(out_spk: torch.Tensor, out_mem: torch.Tensor) -> torch.Tensor:
    """Predict the class whose output neuron spiked most; break ties by mean membrane potential.

    Spike counts are integers and the softmax term is strictly between 0 and 1, so the
    tie-breaker only reorders classes with equal counts. Without it, short simulations
    often end with several (or all) outputs at zero spikes and argmax silently picks
    class 0.
    """
    return (out_spk.sum(0) + out_mem.mean(0).softmax(dim=1)).argmax(dim=1)
