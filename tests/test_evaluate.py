import pytest
import torch

from snn.config import Config
from snn.data import Split, batches
from snn.evaluate import E_AC_PJ, E_MAC_PJ, EvalResult, ann_macs, snn_ops


def test_ann_macs():
    assert ann_macs(1000) == 784 * 1000 + 1000 * 10


def test_snn_ops_direct():
    # fc1 once (dense, constant input) + leak on 1010 neurons for 4 steps; fc2 is AC-only.
    macs, acs = snn_ops(hidden=1000, num_steps=4, encoding="direct", in_spikes=0, hidden_spikes=50)
    assert macs == 784 * 1000 + 1010 * 4
    assert acs == 50 * 10


def test_snn_ops_rate():
    # Every input spike fans out to all 1000 hidden neurons.
    macs, acs = snn_ops(hidden=1000, num_steps=4, encoding="rate", in_spikes=30, hidden_spikes=50)
    assert macs == 1010 * 4
    assert acs == 30 * 1000 + 50 * 10


def test_batches_cover_split_once():
    split = Split(torch.arange(10.0).unsqueeze(1), torch.arange(10))
    seen = torch.cat([y for _, y in batches(split, 4, torch.Generator().manual_seed(0))])
    assert sorted(seen.tolist()) == list(range(10))
    assert [len(y) for _, y in batches(split, 4)] == [4, 4, 2]


def test_energy_uses_both_operation_types():
    r = EvalResult(loss=0, accuracy=1, hidden_rate=0, macs=1000, acs=2000)
    assert r.energy_nj == pytest.approx((1000 * E_MAC_PJ + 2000 * E_AC_PJ) / 1000)
