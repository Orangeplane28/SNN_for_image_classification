"""Training loop and command-line entry point.

Example:
    python -m snn.train --config configs/mnist.yaml --seed 0 --set num_steps=10 --out runs/main
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from snn.config import Config, load_config, parse_override, save_config
from snn.data import batches, load_mnist
from snn.evaluate import evaluate
from snn.model import SNN, build_model, snn_loss

HISTORY_FIELDS = ["epoch", "train_loss", "val_loss", "val_acc", "hidden_rate", "lr", "seconds"]


def seed_everything(seed: int) -> torch.Generator:
    """Seed global RNGs (weight init, rate-encoding spikes) and return the shuffling generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def train(config: Config, run_dir: Path) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "config.yaml")

    shuffle_gen = seed_everything(config.seed)
    train_set, val_set, test_set = load_mnist(config.data_dir, config.val_size)
    model = build_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=config.lr_patience
    )

    best_acc, best_state = -1.0, None
    start = time.time()
    with open(run_dir / "history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(HISTORY_FIELDS)

        for epoch in range(1, config.epochs + 1):
            model.train()
            running = 0.0
            for x, y in batches(train_set, config.batch_size, shuffle_gen):
                if isinstance(model, SNN):
                    loss = snn_loss(model(x).out_mem, y)
                else:
                    loss = nn.functional.cross_entropy(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running += loss.item() * len(y)

            val = evaluate(model, val_set, config)
            scheduler.step(val.loss)
            # Model selection on validation accuracy; the test set is only touched once, below.
            if val.accuracy > best_acc:
                best_acc, best_state = val.accuracy, copy.deepcopy(model.state_dict())

            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start
            log.writerow([
                epoch, round(running / len(train_set), 5), round(val.loss, 5),
                round(val.accuracy, 5), round(val.hidden_rate, 5), lr, round(elapsed, 1),
            ])
            f.flush()
            print(
                f"[{config.name} s{config.seed}] epoch {epoch:2d} | train loss "
                f"{running / len(train_set):.4f} | val loss {val.loss:.4f} acc "
                f"{100 * val.accuracy:.2f}% | lr {lr:.1e} | {elapsed:5.0f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), run_dir / "model.pt")
    test = evaluate(model, test_set, config)
    metrics = {
        "name": config.name,
        "seed": config.seed,
        "best_val_acc": best_acc,
        "test_acc": test.accuracy,
        "test_loss": test.loss,
        "hidden_rate": test.hidden_rate,
        "macs": test.macs,
        "acs": test.acs,
        "energy_nj": test.energy_nj,
        "train_seconds": round(time.time() - start, 1),
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{config.name} s{config.seed}] test acc {100 * test.accuracy:.2f}% | {asdict(test)}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a spiking (or reference ReLU) network on MNIST.")
    parser.add_argument("--config", type=Path, default=Path("configs/mnist.yaml"))
    parser.add_argument("--seed", type=int, help="overrides `seed`")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any config field, e.g. --set num_steps=10 (repeatable)",
    )
    parser.add_argument("--out", type=Path, default=Path("runs"), help="parent output directory")
    parser.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = dict(parse_override(o) for o in args.overrides)
    if args.seed is not None:
        overrides["seed"] = args.seed
    config = load_config(args.config, overrides)
    torch.set_num_threads(args.threads)
    train(config, args.out / config.name / f"seed{config.seed}")


if __name__ == "__main__":
    main()
