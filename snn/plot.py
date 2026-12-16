"""Figures and tables from finished runs.

    python -m snn.plot sweep runs/sweep --out results
    python -m snn.plot spikes runs/sweep/snn_rate_T25/seed0 --out results
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from snn.config import load_config  # noqa: E402
from snn.data import load_mnist  # noqa: E402
from snn.model import SNN, snn_predict  # noqa: E402

SNN_COLOR = "tab:blue"
RATE_COLOR = "tab:orange"
ANN_COLOR = "tab:gray"


# ---------------------------------------------------------------------------
# Sweep: table and summary figure
# ---------------------------------------------------------------------------


def load_sweep(sweep_dir: Path) -> dict[str, list[dict]]:
    """Group metrics.json files by run name, e.g. {'snn_direct_T25': [seed0, seed1, ...]}."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(sweep_dir.glob("*/seed*/metrics.json")):
        groups[path.parent.parent.name].append(json.loads(path.read_text()))
    if not groups:
        raise FileNotFoundError(f"no metrics.json under {sweep_dir}")
    return dict(groups)


def load_history(sweep_dir: Path, name: str) -> np.ndarray:
    """Validation accuracy per epoch, one row per seed."""
    rows = []
    for path in sorted((sweep_dir / name).glob("seed*/history.csv")):
        with open(path) as f:
            rows.append([float(r["val_acc"]) for r in csv.DictReader(f)])
    return np.array(rows)


def mean_std(runs: list[dict], key: str) -> tuple[float, float]:
    values = np.array([r[key] for r in runs])
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def num_steps_of(name: str) -> int:
    return int(name.rsplit("_T", 1)[1])


def sweep_order(groups: dict) -> list[str]:
    direct = sorted((n for n in groups if n.startswith("snn_direct")), key=num_steps_of)
    rest = sorted(n for n in groups if not n.startswith("snn_direct"))
    return direct + rest


def write_table(groups: dict, path: Path) -> None:
    ann_energy = mean_std(groups["ann"], "energy_nj")[0] if "ann" in groups else None
    lines = [
        "| run | seeds | test acc (%) | hidden spikes / neuron / step | MACs / image | ACs / image "
        "| energy / image (nJ) | vs ANN |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in sweep_order(groups):
        runs = groups[name]
        acc, acc_sd = mean_std(runs, "test_acc")
        rate = mean_std(runs, "hidden_rate")[0]
        macs = mean_std(runs, "macs")[0]
        acs = mean_std(runs, "acs")[0]
        energy = mean_std(runs, "energy_nj")[0]
        ratio = f"{energy / ann_energy:.2f}x" if ann_energy else "-"
        rate_text = f"{rate:.3f}" if name != "ann" else "-"
        lines.append(
            f"| {name} | {len(runs)} | {100 * acc:.2f} ± {100 * acc_sd:.2f} | {rate_text} "
            f"| {macs / 1e3:.0f}k | {acs / 1e3:.0f}k | {energy:.0f} | {ratio} |"
        )
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text())


def plot_sweep(groups: dict, sweep_dir: Path, path: Path) -> None:
    direct = [n for n in sweep_order(groups) if n.startswith("snn_direct")]
    steps = [num_steps_of(n) for n in direct]
    fig, (ax_curve, ax_acc, ax_energy) = plt.subplots(1, 3, figsize=(14, 4))

    # Validation accuracy per epoch, mean over seeds.
    cmap = plt.get_cmap("Blues")
    for i, name in enumerate(direct):
        hist = 100 * load_history(sweep_dir, name)
        ax_curve.plot(np.arange(1, hist.shape[1] + 1), hist.mean(0),
                      color=cmap(0.35 + 0.65 * i / max(1, len(direct) - 1)), label=f"T={steps[i]}")
    for name, color, label in (("snn_rate_T25", RATE_COLOR, "rate, T=25"), ("ann", ANN_COLOR, "ANN")):
        if name in groups:
            hist = 100 * load_history(sweep_dir, name)
            ax_curve.plot(np.arange(1, hist.shape[1] + 1), hist.mean(0), color=color, ls="--", label=label)
    ax_curve.set_xlabel("epoch")
    ax_curve.set_ylabel("validation accuracy (%)")
    ax_curve.set_ylim(95, 99)
    ax_curve.set_title("Training (mean of 3 seeds)")
    ax_curve.legend(fontsize=8, loc="lower right")

    def errorbars(ax, key, scale):
        stats = [mean_std(groups[n], key) for n in direct]
        ax.errorbar(steps, [scale * m for m, _ in stats], yerr=[scale * s for _, s in stats],
                    marker="o", color=SNN_COLOR, capsize=3, label="SNN, direct encoding")
        if "snn_rate_T25" in groups:
            m, s = mean_std(groups["snn_rate_T25"], key)
            ax.errorbar([25], [scale * m], yerr=[scale * s], marker="s", color=RATE_COLOR,
                        capsize=3, ls="none", label="SNN, rate encoding")
        if "ann" in groups:
            ax.axhline(scale * mean_std(groups["ann"], key)[0], color=ANN_COLOR, ls="--", label="ANN")
        ax.set_xscale("log")
        ax.set_xticks(steps, [str(s) for s in steps])
        ax.minorticks_off()
        ax.set_xlabel("time steps T")

    errorbars(ax_acc, "test_acc", 100)
    ax_acc.set_ylabel("test accuracy (%)")
    ax_acc.set_ylim(96.5, 99)
    ax_acc.set_title("Accuracy vs time steps")
    ax_acc.legend(fontsize=8, loc="lower right")

    errorbars(ax_energy, "energy_nj", 1)
    ax_energy.set_ylabel("estimated energy per image (nJ)")
    ax_energy.set_ylim(bottom=0)
    ax_energy.set_title("Compute energy estimate")
    ax_energy.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


# ---------------------------------------------------------------------------
# Spike activity of a trained network: raster figure and GIF
# ---------------------------------------------------------------------------


def load_trained(run_dir: Path) -> tuple[SNN, object]:
    config = load_config(run_dir / "config.yaml")
    if config.model != "snn":
        raise ValueError("spike plots need an SNN run")
    model = SNN(config.hidden, config.beta, config.num_steps, config.encoding)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    model.eval()
    return model, config


@torch.no_grad()
def plot_raster(model: SNN, image: torch.Tensor, label: int, path: Path, n_hidden: int = 200) -> None:
    out = model(image.unsqueeze(0))
    T = model.num_steps
    pred = snn_predict(out.out_spk, out.out_mem).item()

    fig = plt.figure(figsize=(12, 6))
    grid = fig.add_gridspec(3, 2, width_ratios=[1, 3], height_ratios=[3, 1.2, 1.5])
    ax_img = fig.add_subplot(grid[0, 0])
    ax_img.imshow(image.reshape(28, 28), cmap="gray")
    ax_img.set_title(f"input, label {label}, predicted {pred}")
    ax_img.axis("off")

    ax_hid = fig.add_subplot(grid[0, 1])
    t, n = out.hidden_spk[:, 0, :n_hidden].nonzero(as_tuple=True)
    ax_hid.scatter(t, n, s=3, c="black", marker="|")
    ax_hid.set_xlim(-0.5, T - 0.5)
    ax_hid.set_ylabel(f"hidden neuron\n(first {n_hidden} of {out.hidden_spk.shape[2]})")
    ax_hid.set_title("Spike raster")

    ax_out = fig.add_subplot(grid[1, 1], sharex=ax_hid)
    t, n = out.out_spk[:, 0].nonzero(as_tuple=True)
    colors = [SNN_COLOR if c == label else "black" for c in n.tolist()]
    ax_out.scatter(t, n, s=25, c=colors, marker="|")
    ax_out.set_ylim(-0.5, 9.5)
    ax_out.set_yticks(range(10))
    ax_out.tick_params(axis="y", labelsize=7)
    ax_out.set_ylabel("output\nneuron")

    ax_mem = fig.add_subplot(grid[2, 1], sharex=ax_hid)
    for c in range(10):
        ax_mem.plot(out.out_mem[:, 0, c], color=SNN_COLOR if c == label else "lightgray",
                    lw=2 if c == label else 1, zorder=3 if c == label else 1)
    ax_mem.axhline(1.0, ls="--", color="gray", lw=1)
    ax_mem.set_ylabel("output\nmembrane U")
    ax_mem.set_xlabel("time step")

    ax_counts = fig.add_subplot(grid[1:, 0])
    counts = out.out_spk[:, 0].sum(0)
    ax_counts.barh(range(10), counts, color=[SNN_COLOR if c == label else "lightgray" for c in range(10)])
    ax_counts.set_yticks(range(10))
    ax_counts.invert_yaxis()
    ax_counts.set_xlabel("output spike count")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


@torch.no_grad()
def make_gif(model: SNN, images: torch.Tensor, labels: torch.Tensor, path: Path, fps: int = 8) -> None:
    """Animate input, hidden spikes and cumulative output spike counts, one step per frame."""
    T = model.num_steps
    frames = []
    for image, label in zip(images, labels.tolist()):
        out = model(image.unsqueeze(0))
        counts = out.out_spk[:, 0].cumsum(0)
        for t in list(range(T)) + [T - 1] * (fps * 3 // 2):  # hold the final frame
            fig, (ax_in, ax_hid, ax_bar) = plt.subplots(
                1, 3, figsize=(9, 3), dpi=90, gridspec_kw={"width_ratios": [1, 1, 1.4]}
            )
            shown = out.in_spk[t, 0] if out.in_spk is not None else image
            ax_in.imshow(shown.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            ax_in.set_title("input spikes" if out.in_spk is not None else "input current")
            ax_in.axis("off")

            # Hidden layer as a 25x40 grid of neurons, lit when they spike at step t.
            ax_hid.imshow(out.hidden_spk[t, 0].reshape(25, 40), cmap="gray", vmin=0, vmax=1)
            ax_hid.set_title("hidden spikes")
            ax_hid.axis("off")

            # Tie-break by membrane, as in snn_predict, so the highlighted bar is the prediction.
            score = counts[t] + out.out_mem[: t + 1, 0].mean(0).softmax(0)
            leader = int(score.argmax())
            colors = ["lightgray"] * 10
            colors[leader] = SNN_COLOR if leader == label else "tab:red"
            ax_bar.bar(range(10), counts[t], color=colors)
            ax_bar.set_xticks(range(10))
            ax_bar.set_ylim(0, T)
            ax_bar.set_title(f"output spike count, step {t + 1}/{T}")
            ax_bar.set_xlabel(f"label {label}")
            fig.tight_layout()
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            plt.close(fig)
    imageio.mimsave(path, frames, duration=1000 / fps, loop=0)
    print(f"saved {path} ({len(frames)} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plots from finished runs.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_sweep = sub.add_parser("sweep", help="table and summary figure for a sweep directory")
    p_sweep.add_argument("sweep_dir", type=Path)
    p_sweep.add_argument("--out", type=Path, default=Path("results"))
    p_spikes = sub.add_parser("spikes", help="spike raster and GIF for one trained SNN run")
    p_spikes.add_argument("run_dir", type=Path)
    p_spikes.add_argument("--out", type=Path, default=Path("results"))
    p_spikes.add_argument("--n-gif", type=int, default=4, help="test digits in the GIF")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "sweep":
        groups = load_sweep(args.sweep_dir)
        write_table(groups, args.out / "sweep.md")
        plot_sweep(groups, args.sweep_dir, args.out / "sweep.png")
    else:
        torch.manual_seed(0)  # rate-encoded input spikes are random
        model, config = load_trained(args.run_dir)
        _, _, test = load_mnist(config.data_dir, config.val_size)
        plot_raster(model, test.x[0], int(test.y[0]), args.out / "spike_raster.png")
        make_gif(model, test.x[: args.n_gif], test.y[: args.n_gif], args.out / "spikes.gif")


if __name__ == "__main__":
    main()
