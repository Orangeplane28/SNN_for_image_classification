"""Notes 3: a feedforward SNN forward pass, before any training.

Run from the repository root:  python -m notes.feedforward

PyTorch's nn.Linear provides the synapses (weighted connections) and snntorch's
snn.Leaky provides the neurons. Unrolled over time, each step does:

    cur1 = fc1(input[t])          # current arriving at the hidden neurons
    spk1, mem1 = lif1(cur1, mem1) # hidden neurons integrate, maybe spike
    cur2 = fc2(spk1)              # only neurons that spiked contribute
    spk2, mem2 = lif2(cur2, mem2) # output neurons

Input (784) -> FC + LIF -> hidden (1000) -> FC + LIF -> output (10)

The membrane state carries information between steps, which is what makes this a
recurrent computation in time even though the connections are feedforward. This is
the same structure as snn.model.SNN; here it is fed random rate-coded noise to show
the shapes and spike counts of an untrained network.
"""

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import spikegen

torch.manual_seed(0)
num_steps, num_inputs, num_hidden, num_outputs = 200, 784, 1000, 10
beta = 0.99

fc1 = nn.Linear(num_inputs, num_hidden)
lif1 = snn.Leaky(beta=beta)
fc2 = nn.Linear(num_hidden, num_outputs)
lif2 = snn.Leaky(beta=beta)

# Random intensities, rate-coded, one sample: [200, 1, 784] (time, batch, inputs).
spk_in = spikegen.rate(torch.rand(1, num_inputs), num_steps=num_steps)
print(f"Input spikes: shape {tuple(spk_in.shape)}, {int(spk_in.sum())} spikes")

mem1, mem2 = lif1.init_leaky(), lif2.init_leaky()
spk1_rec, spk2_rec = [], []
with torch.no_grad():
    for t in range(num_steps):
        spk1, mem1 = lif1(fc1(spk_in[t]), mem1)
        spk2, mem2 = lif2(fc2(spk1), mem2)
        spk1_rec.append(spk1)
        spk2_rec.append(spk2)

spk1_rec = torch.stack(spk1_rec)
spk2_rec = torch.stack(spk2_rec)
print(f"Hidden spikes: {int(spk1_rec.sum())} over {num_steps} steps x {num_hidden} neurons")
print(f"Output spikes per class: {spk2_rec.sum(0).squeeze(0).int().tolist()}")
