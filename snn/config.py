"""Experiment configuration: one frozen dataclass, loaded from YAML."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml

MODELS = ("snn", "ann")
ENCODINGS = ("direct", "rate")


@dataclass(frozen=True)
class Config:
    model: str = "snn"  # "snn": spiking network, "ann": ReLU network with the same layers
    seed: int = 0

    # Data
    data_dir: str = "data"
    val_size: int = 5_000  # held out from the 60k training images for LR scheduling and model selection

    # Network
    hidden: int = 1000
    beta: float = 0.95  # membrane decay per time step
    num_steps: int = 25  # simulation time steps T
    encoding: str = "direct"  # "direct": pixels as constant input current, "rate": Bernoulli spike trains

    # Optimisation
    epochs: int = 15
    batch_size: int = 128
    lr: float = 5e-4
    lr_patience: int = 2  # epochs without val-loss improvement before halving the LR

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        if self.encoding not in ENCODINGS:
            raise ValueError(f"encoding must be one of {ENCODINGS}, got {self.encoding!r}")
        if self.num_steps < 1:
            raise ValueError("num_steps must be at least 1")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")

    @property
    def name(self) -> str:
        """Short run name used for output folders, e.g. 'snn_direct_T25'."""
        if self.model == "ann":
            return "ann"
        return f"snn_{self.encoding}_T{self.num_steps}"

    def replace(self, **changes) -> Config:
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """Build a Config from defaults, then a YAML file, then explicit overrides."""
    values: dict = {}
    if path is not None:
        with open(path) as f:
            values.update(yaml.safe_load(f) or {})
    values.update(overrides or {})

    known = {f.name for f in dataclasses.fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    return Config(**values)


def parse_override(text: str) -> tuple[str, object]:
    """Parse a CLI override like 'lr=1e-4' or 'encoding=rate'.

    The value goes through YAML so numbers and booleans get their natural types.
    """
    key, sep, raw = text.partition("=")
    if not sep or not key:
        raise ValueError(f"override must look like key=value, got {text!r}")
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        # YAML 1.1 reads '1e-4' (no decimal point) as a string.
        try:
            value = float(value)
        except ValueError:
            pass
    return key.strip(), value


def save_config(config: Config, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)
