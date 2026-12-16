import pytest

from snn.config import Config, load_config, parse_override, save_config


def test_defaults_and_name():
    assert Config().name == "snn_direct_T25"
    assert Config(model="ann").name == "ann"
    assert Config(encoding="rate", num_steps=10).name == "snn_rate_T10"


def test_yaml_then_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("num_steps: 10\nlr: 0.001\n")
    config = load_config(path, {"lr": 1e-4})
    assert config.num_steps == 10
    assert config.lr == 1e-4


def test_round_trip(tmp_path):
    config = Config(num_steps=5, encoding="rate")
    save_config(config, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml") == config


def test_rejects_bad_values():
    with pytest.raises(KeyError):
        load_config(overrides={"num_step": 10})
    with pytest.raises(ValueError):
        Config(encoding="latency")
    with pytest.raises(ValueError):
        Config(num_steps=0)


def test_parse_override_types():
    assert parse_override("lr=1e-4") == ("lr", 1e-4)
    assert parse_override("num_steps=10") == ("num_steps", 10)
    assert parse_override("encoding=rate") == ("encoding", "rate")
    with pytest.raises(ValueError):
        parse_override("num_steps")
