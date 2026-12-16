"""Notes 2: the leaky integrate-and-fire (LIF) neuron.

Run from the repository root:  python -m notes.lif_neuron

The LIF neuron is an RC circuit with a threshold. Its membrane potential U leaks
towards zero, integrates input current I, and when it crosses the threshold the
neuron emits a spike and U is reduced by the threshold (a "soft" reset):

    U[t] = beta * U[t-1] + I[t] - S[t-1] * threshold
    S[t] = 1 if U[t] > threshold else 0

beta is the fraction of potential kept per step. From the RC time constant tau and
the step size dt, beta = exp(-dt / tau); with dt = 1 ms and tau = 5 ms, beta = 0.82.
The hand-written update is snn.model.lif_step, and it matches snntorch's
snn.Leaky (checked in tests/test_model.py).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import snntorch as snn
import torch

from snn.model import lif_step

FIG_DIR = Path(__file__).parent / "figures"

dt, tau = 1e-3, 5e-3
beta = float(torch.exp(torch.tensor(-dt / tau)))
print(f"beta = exp(-dt/tau) = {beta:.3f}")

# Step input: nothing for 10 steps, then a constant current of 0.21 for 190 steps.
# The steady-state potential of a leaky integrator is I / (1 - beta) = 1.16, just
# above the threshold of 1, so the neuron fires slowly and regularly.
num_steps = 200
w = 0.21
cur_in = torch.cat((torch.zeros(10), torch.full((190,), w)))

mem = torch.zeros(1)
mem_rec, spk_rec = [], []
for t in range(num_steps):
    spk, mem = lif_step(mem, cur_in[t], beta)
    mem_rec.append(mem)
    spk_rec.append(spk)
mem_rec = torch.cat(mem_rec)
spk_rec = torch.cat(spk_rec)
print(f"Hand-written LIF: {int(spk_rec.sum())} spikes in {num_steps} steps")

# snntorch's built-in neuron computes the same thing.
lif = snn.Leaky(beta=beta)
mem = lif.init_leaky()
lib_spikes = 0
for t in range(num_steps):
    spk, mem = lif(cur_in[t : t + 1], mem)
    lib_spikes += int(spk.sum())
print(f"snn.Leaky:        {lib_spikes} spikes in {num_steps} steps")

fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True, height_ratios=[1, 2, 1])
axes[0].plot(cur_in, c="tab:orange")
axes[0].set_ylabel("input I")
axes[1].plot(mem_rec, c="tab:blue")
axes[1].axhline(1.0, ls="--", c="gray", lw=1)
axes[1].text(num_steps, 1.02, "threshold", ha="right", va="bottom", color="gray")
axes[1].set_ylabel("membrane U")
axes[1].set_ylim(-0.05, 1.25)
axes[2].vlines(spk_rec.nonzero().squeeze(1), 0, 1, colors="black")
axes[2].set_ylabel("spikes")
axes[2].set_yticks([])
axes[2].set_xlabel("time step")
fig.suptitle(f"LIF neuron, beta = {beta:.2f}, step input {w}")
fig.tight_layout()
FIG_DIR.mkdir(exist_ok=True)
fig.savefig(FIG_DIR / "lif_neuron.png", dpi=120)
print(f"Saved figure to {FIG_DIR}")
