import snntorch as snn
import torch

from snn.model import ANN, SNN, lif_step, snn_loss, snn_predict


def test_lif_step_by_hand():
    # beta = 0.5, constant input 0.8, threshold 1:
    #   t0: U = 0.8                          no spike
    #   t1: U = 0.4 + 0.8 = 1.2              spike
    #   t2: U = 0.6 + 0.8 - 1 = 0.4          (reset from the t1 spike)
    #   t3: U = 0.2 + 0.8 = 1.0              no spike: threshold is strict
    #   t4: U = 0.5 + 0.8 = 1.3              spike
    mem = torch.zeros(1)
    spikes, mems = [], []
    for _ in range(5):
        spk, mem = lif_step(mem, torch.tensor([0.8]), beta=0.5)
        spikes.append(spk.item())
        mems.append(mem.item())
    assert spikes == [0, 1, 0, 0, 1]
    assert torch.allclose(torch.tensor(mems), torch.tensor([0.8, 1.2, 0.4, 1.0, 1.3]))


def test_lif_step_matches_snntorch():
    torch.manual_seed(0)
    cur = torch.rand(100, 16) * 0.6
    lif = snn.Leaky(beta=0.9)
    mem_ref, mem = lif.init_leaky(), torch.zeros(16)
    for t in range(100):
        spk_ref, mem_ref = lif(cur[t], mem_ref)
        spk, mem = lif_step(mem, cur[t], beta=0.9)
        assert torch.equal(spk, spk_ref)
        assert torch.allclose(mem, mem_ref)


def test_snn_shapes_and_binary_spikes():
    torch.manual_seed(0)
    x = torch.rand(4, 784)
    for encoding in ("direct", "rate"):
        out = SNN(hidden=32, beta=0.9, num_steps=7, encoding=encoding)(x)
        assert out.out_spk.shape == (7, 4, 10)
        assert out.out_mem.shape == (7, 4, 10)
        assert out.hidden_spk.shape == (7, 4, 32)
        assert set(out.hidden_spk.unique().tolist()) <= {0.0, 1.0}
        assert (out.in_spk is None) == (encoding == "direct")


def test_snn_gradients_flow_through_spikes():
    torch.manual_seed(0)
    model = SNN(hidden=32, beta=0.9, num_steps=5, encoding="direct")
    out = model(torch.rand(4, 784))
    snn_loss(out.out_mem, torch.tensor([0, 1, 2, 3])).backward()
    # fc1 only reaches the loss through hidden spikes, so a non-zero gradient here
    # means the surrogate gradient is doing its job.
    assert model.fc1.weight.grad.abs().sum() > 0


def test_loss_is_mean_over_time():
    mem = torch.randn(1, 3, 10).repeat(6, 1, 1)  # same potentials at every step
    targets = torch.tensor([1, 2, 3])
    expected = torch.nn.functional.cross_entropy(mem[0], targets)
    assert torch.allclose(snn_loss(mem, targets), expected)


def test_predict_counts_spikes_and_breaks_ties_by_membrane():
    out_spk = torch.zeros(3, 2, 10)
    out_mem = torch.zeros(3, 2, 10)
    out_spk[:, 0, 4] = 1  # sample 0: class 4 spikes 3 times
    out_spk[0, 0, 7] = 1  # class 7 once
    out_mem[:, 0, 7] = 5.0  # high potential must not outvote a higher spike count
    out_mem[:, 1, 6] = 0.5  # sample 1: no spikes at all, class 6 closest to firing
    assert snn_predict(out_spk, out_mem).tolist() == [4, 6]


def test_ann_shape():
    assert ANN(hidden=32)(torch.rand(4, 784)).shape == (4, 10)
