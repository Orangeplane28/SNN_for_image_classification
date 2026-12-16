# Notes

Study notes on spiking neural networks, written while working through the
[snntorch tutorials](https://snntorch.readthedocs.io/en/latest/tutorials/index.html).
Each topic is a short script with the explanation in its docstring. Run them from
the repository root; figures go to `notes/figures/`.

1. `python -m notes.spike_encoding` turns an MNIST digit into spike trains (rate, latency and delta coding, and the direct encoding the trained model uses).
2. `python -m notes.lif_neuron` simulates a leaky integrate-and-fire neuron by hand and checks it against `snn.Leaky`.
3. `python -m notes.feedforward` shows the forward pass of an untrained 784-1000-10 SNN, step by step.

![Rate encoding](figures/rate_encoding.png)

![LIF neuron](figures/lif_neuron.png)

## Training through spikes

A spike is a step function of the membrane potential, so its derivative is zero
almost everywhere and backpropagation gets no signal. snntorch keeps the step in
the forward pass and swaps in the derivative of a smooth function (arctan by
default) in the backward pass. This is the surrogate gradient. Combined with
unrolling the network over time steps, it is backpropagation through time on a
recurrent network whose state is the membrane potential.

The loss in `snn/model.py` is cross-entropy on the output membrane potential at
every step. Pushing the correct neuron's potential up makes it cross the threshold
more often, so it ends up with the highest spike count, which is what the
prediction uses.

## Open questions

- How does cross-entropy on membrane potential compare with a loss on spike counts (snntorch's `ce_rate_loss`)?
- How does the surrogate's slope affect training at small T?
