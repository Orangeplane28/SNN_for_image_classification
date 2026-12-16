# Spiking neural network for MNIST

A two-layer spiking neural network (SNN) trained on MNIST with
[snntorch](https://github.com/jeshraghian/snntorch), plus the notes I wrote while
learning how SNNs work. The main experiment asks how many simulation time steps the
network actually needs, and whether spikes save any compute compared with an
ordinary network of the same size.

![Output spikes accumulating over time](results/spikes.gif)

*A trained network (rate encoding, T=25) on four test digits. Left: input spikes at
each step. Middle: the 1000 hidden neurons laid out as a grid, lit when they spike.
Right: running spike count of each output neuron. The prediction is the neuron with
the most spikes, shown blue when correct.*

## Model

784 inputs → fully connected → 1000 leaky integrate-and-fire (LIF) neurons →
fully connected → 10 LIF neurons, unrolled over T time steps. Each LIF neuron keeps a
membrane potential that decays by `beta = 0.95` per step, adds its input current,
and spikes when it crosses a threshold of 1, after which the threshold is subtracted.

- **Input encoding.** By default the pixel intensities are fed as a constant input
  current at every step (direct encoding), and the first LIF layer turns them into
  spikes. The alternative, rate encoding, feeds Bernoulli spike trains where each
  pixel fires with probability equal to its intensity.
- **Training.** The spike is a step function with zero gradient almost everywhere,
  so snntorch uses an arctan surrogate gradient in the backward pass. The loss is
  cross-entropy on the output membrane potential, averaged over time steps.
  Averaging rather than summing keeps the loss scale the same for every T.
- **Prediction.** Most output spikes wins. Ties are broken by mean membrane
  potential. Without that, short simulations often end with several outputs at zero
  spikes and argmax silently picks class 0.
- **Reference ANN.** The same 784-1000-10 layers with ReLU, trained the same way.

Training uses Adam (lr 5e-4, halved after 2 epochs without validation improvement)
for 15 epochs. 5,000 of the 60,000 training images are held out for validation,
which drives the LR schedule and picks the checkpoint. The 10,000 test images are
used once, at the end.

## Results

Three seeds per setting, everything else fixed (`configs/mnist.yaml`). The table is
`results/sweep.md` and comes from `python -m snn.plot sweep runs/sweep`.

| run | test acc (%) | hidden spikes / neuron / step | MACs / image | ACs / image | energy / image | vs ANN |
|---|---|---|---|---|---|---|
| SNN, direct, T=5 | 98.11 ± 0.12 | 0.436 | 789k | 22k | 3.65 µJ | 1.00x |
| SNN, direct, T=10 | 98.22 ± 0.02 | 0.343 | 794k | 34k | 3.68 µJ | 1.01x |
| SNN, direct, T=25 | 98.19 ± 0.07 | 0.223 | 809k | 56k | 3.77 µJ | 1.03x |
| SNN, direct, T=50 | 98.24 ± 0.12 | 0.200 | 834k | 100k | 3.93 µJ | 1.08x |
| SNN, rate, T=25 | 98.27 ± 0.07 | 0.230 | 25k | 2655k | 2.51 µJ | 0.69x |
| ANN (ReLU) | 98.21 ± 0.09 | - | 794k | 0 | 3.65 µJ | 1.00x |

![Sweep summary](results/sweep.png)

**Time steps barely matter for accuracy here.** Going from 5 to 50 steps moves
test accuracy from 98.11% to 98.24%, about the size of the seed-to-seed spread, and
every setting lands within noise of the ANN. What T does change is how the network
spends spikes. With fewer steps each hidden neuron fires more often (44% of steps at
T=5 vs 20% at T=50), but the total number of spikes per image still grows with T,
and so does the simulation cost. T=50 trains 8x slower than T=5 on CPU (17 vs 2
minutes) for no measurable gain.

**With direct encoding, spikes save nothing.** The energy estimate counts
multiply-accumulates (MACs, 4.6 pJ each) for real-valued inputs and plain
accumulates (ACs, 0.9 pJ) for spike inputs, since a binary spike only adds a weight.
In the direct-encoded SNN the first layer sees real pixel values, so it costs the
same 784k MACs as the ANN's first layer. That layer is 99% of the ANN's work. Spikes
only make the 1000→10 layer cheaper, and the membrane updates (a multiply per neuron
per step) eat that saving, more so as T grows.

**Rate encoding makes the first layer spike-driven, and the estimate drops to 0.69x
the ANN** at the same accuracy. It does 3.4x more operations than the ANN (each
input spike fans out to 1000 neurons, every step), but each one is about 5x cheaper.
The catch is that it trains slowest of all: the first layer can no longer be
computed once and reused, so it took 23 minutes per run against under a minute for
the ANN.

![Spike raster](results/spike_raster.png)

*One test digit through the rate-encoded network. Top: hidden-layer spikes over time
(first 200 neurons). Middle: output spikes, correct class in blue. Bottom: output
membrane potentials. Lower left: final spike counts.*

## Limitations

- The energy numbers are a proxy for arithmetic only, using 45 nm float32 figures
  from Horowitz (ISSCC 2014). They ignore memory access, which usually dominates on
  real hardware, and assume hardware that skips work for neurons that did not spike.
  A GPU running this code does dense matrix multiplies either way and gets no
  benefit at all.
- MNIST is easy enough that a 784-1000-10 network of any kind reaches about 98%, so
  it cannot separate the models much. A harder dataset (Fashion-MNIST, or a
  neuromorphic one like N-MNIST) would test whether low T holds up.
- Hyperparameters were not tuned per T. A different beta or learning rate might help
  short simulations more than long ones.
- The membrane-potential loss pushes the correct output's potential far above
  threshold and the others far below (see the raster's bottom panel), so the winning
  neuron tends to spike on every step. The spike-count readout therefore saturates at
  T. A loss on spike counts (snntorch's `ce_rate_loss`) would avoid that, but I kept
  the simpler setup.
- Three seeds, one dataset, CPU only.

## Usage

```bash
pip install -r requirements.txt

# Train one model (MNIST downloads to data/ on first run)
python -m snn.train --config configs/mnist.yaml --seed 0
python -m snn.train --set num_steps=10 --set encoding=rate   # any config field

# Reproduce the experiment (18 runs, about an hour on 4 CPU cores) and the figures
bash scripts/sweep.sh 4
python -m snn.plot sweep runs/sweep --out results
python -m snn.plot spikes runs/sweep/snn_rate_T25/seed0 --out results

# Tests
pytest
```

Each run writes `config.yaml`, `history.csv` (per-epoch loss, validation accuracy,
firing rate), `model.pt` and `metrics.json` to `runs/<name>/seed<k>/`.

## Layout

```
snn/
  config.py    frozen dataclass config, loaded from YAML with CLI overrides
  data.py      MNIST as in-memory tensors, train/val/test split, batching
  model.py     SNN, reference ANN, loss, spike-count prediction, hand-written LIF step
  evaluate.py  accuracy, firing rate, MAC/AC counts and energy estimate
  train.py     training loop and CLI
  plot.py      sweep table and figure, spike raster, GIF
notes/         study notes on spike encoding, LIF neurons and SNN forward passes
configs/       default configuration
scripts/       the time-step sweep
tests/         LIF dynamics, decoding, op counting, config
results/       figures and tables used in this README
```

The `notes/` folder is a separate, runnable walkthrough of the basics: spike
encoding, a single LIF neuron simulated by hand and checked against snntorch, and a
step-by-step forward pass. See [notes/README.md](notes/README.md).

## What changed from the first version

The first version of this repo was one script mixing tutorial notes with training,
and it reported up to 96% test accuracy. That number came from test images that
were randomly rotated and shifted (the training augmentation was applied to the
test set too), with the learning-rate schedule driven by test loss. This version
evaluates on clean test images, never looks at them during training, and gets
98.2%. Augmentation was dropped to keep the comparison simple, so the two numbers
are not directly comparable.
