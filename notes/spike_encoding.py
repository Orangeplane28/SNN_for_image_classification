"""Notes 1: turning a static image into spikes.

Run from the repository root:  python -m notes.spike_encoding

A spiking network communicates with binary events over time, so a static image has
to be spread across T time steps first. Three common schemes:

- Rate coding: pixel intensity becomes spike frequency. Each step is a Bernoulli
  trial, X in {0 (no spike), 1 (spike)}, with P(spike) equal to the intensity, so a
  pixel with intensity 0.8 fires on about 80% of the steps. Robust to noise, but it
  needs many steps to represent an intensity precisely.
- Latency coding: brighter pixels fire once, earlier. Very few spikes, suits
  temporal data.
- Delta modulation: spikes mark changes in the input. Suits event cameras and video,
  not static images.

The trained network in this repo defaults to a fourth option, direct encoding: the
raw pixel values are fed as a constant input current at every step and the first
LIF layer does the spike conversion itself. The experiment compares it against rate
coding (results/sweep.md).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from snntorch import spikegen
from torchvision import datasets

FIG_DIR = Path(__file__).parent / "figures"

torch.manual_seed(0)

# A single Bernoulli spike train: 50 steps at P(spike) = 0.5 gives about 25 spikes.
num_steps = 50
train = torch.bernoulli(torch.full((num_steps,), 0.5))
print(f"Rate-coded constant 0.5 over {num_steps} steps: {int(train.sum())} spikes")

# Rate-code one MNIST digit: [28, 28] intensities -> [T, 28, 28] spikes.
mnist = datasets.MNIST("data", train=False, download=True)
image = mnist.data[0].float() / 255.0
spikes = spikegen.rate(image, num_steps=num_steps)
print(f"Spike tensor shape: {tuple(spikes.shape)}  (time steps, height, width)")

# The average over time recovers the intensity, with Bernoulli noise that shrinks as T grows.
fig, axes = plt.subplots(1, 4, figsize=(11, 3))
axes[0].imshow(image, cmap="gray")
axes[0].set_title(f"input (label {mnist.targets[0].item()})")
for ax, t in zip(axes[1:3], (0, 1)):
    ax.imshow(spikes[t], cmap="gray")
    ax.set_title(f"spikes at t={t}")
axes[3].imshow(spikes.mean(0), cmap="gray")
axes[3].set_title(f"mean over {num_steps} steps")
for ax in axes:
    ax.axis("off")
fig.tight_layout()

# Raster: each row is one pixel, each dot a spike. Brighter pixels fire more often.
raster = spikes.reshape(num_steps, -1)
active = raster.sum(0).nonzero().squeeze(1)
fig2, ax2 = plt.subplots(figsize=(8, 4))
t_idx, n_idx = raster[:, active].nonzero(as_tuple=True)
ax2.scatter(t_idx, n_idx, s=2, c="black")
ax2.set_xlabel("time step")
ax2.set_ylabel("pixel (non-zero pixels only)")
ax2.set_title("Rate-coded digit as a spike raster")
fig2.tight_layout()

FIG_DIR.mkdir(exist_ok=True)
fig.savefig(FIG_DIR / "rate_encoding.png", dpi=120)
fig2.savefig(FIG_DIR / "rate_raster.png", dpi=120)
print(f"Saved figures to {FIG_DIR}")
