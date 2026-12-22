"""Draw the figures from the results of minithesis.experiment.

    python -m minithesis.plots [--results results] [--out figures]

Bars, dots and lines are the toy model. Hollow diamonds are numbers printed in the thesis (another model and
dataset), so compare the pattern across configurations, not the heights.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from minithesis import thesis_numbers as thesis
from minithesis.rewards import cosine

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"base": "Base model", "default": "Default", "cosine": "Cosine-Penalty", "complete": "Complete"}
COLORS = {"base": "#8a8a8a", "default": "#257de0", "cosine": "#f47230", "complete": "#00b894"}
PATTERN_LABELS = {"think_tag": "Think tags", "answer_tag": "Answer tags", "step": "Step markers",
                  "verify": "Verification", "correct": "Self-correction"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
THESIS_MARK = dict(marker="D", linestyle="none", markersize=7, markerfacecolor="white", markeredgecolor=INK,
                   markeredgewidth=1.4, zorder=5)

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titlesize": 11, "figure.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _title(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.suptitle(title, x=0.01, y=1.0, ha="left", va="bottom", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.985, subtitle, ha="left", va="top", fontsize=9, color=MUTED)


def _bar(ax: plt.Axes, x: float, stat: dict, width: float, color: str) -> None:
    """One mean bar in percent, with its standard deviation if there is one."""
    std = 100 * stat["std"] if stat["std"] is not None else None
    ax.bar(x, 100 * stat["mean"], width, color=color, yerr=std,
           error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})


def plot_accuracy(summary: dict, path: Path) -> None:
    """Test accuracy per configuration, every seed, and the thesis value (Figure 3.1)."""
    results = summary["results"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (name, stats) in enumerate(results.items()):
        stat = stats["accuracy"]
        _bar(ax, i, stat, 0.5, COLORS[name])
        values = [100 * v for v in stat["values"]]
        spread = [i - 0.12 + 0.24 * k / max(len(values) - 1, 1) for k in range(len(values))]
        ax.plot(spread, values, "o", markersize=4.5, color=INK, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        printed = thesis.ACCURACY[name].value
        ax.plot(i + 0.36, printed, **THESIS_MARK)
        ax.annotate(f"{printed:g}", (i + 0.36, printed), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=MUTED)
    ax.set_xticks(range(len(results)),
                  [f"{LABELS[n]}\n{100 * r['accuracy']['mean']:.1f}%" for n, r in results.items()], color=INK)
    ax.set_xlim(-0.5, len(results) - 0.3)
    ax.set_ylim(0, 104)
    ax.set_ylabel("Accuracy on test problems (%)")
    ax.tick_params(length=0)
    fig.legend(handles=[Patch(color="#8a8a8a", label="Toy model: mean ± std"),
                        Line2D([], [], marker="o", linestyle="none", color=INK, markersize=4.5, label="Toy model: one seed"),
                        Line2D([], [], label="Thesis (Qwen2.5-1.5B, GSM8K)", **THESIS_MARK)],
               loc="upper left", bbox_to_anchor=(0.0, 0.95), ncols=3, fontsize=9, handletextpad=0.5)
    fig.subplots_adjust(top=0.85)
    _title(fig, "Accuracy by reward configuration",
           "Different model and task from the thesis: compare the order of the configurations, not the heights")
    _save(fig, path)


def plot_patterns(summary: dict, path: Path) -> None:
    """How often each reasoning pattern is used, and accuracy when it is (thesis Figures 3.2 and 3.3)."""
    results = summary["results"]
    width = 0.8 / len(results)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.8), sharex=True)
    panels = [("usage", "Outputs that use the pattern (%)", thesis.USAGE),
              ("accuracy_given", "Accuracy among the outputs that use it (%)", thesis.CONDITIONAL_ACCURACY)]
    for ax, (metric, title, printed) in zip(axes, panels):
        for i, pattern in enumerate(PATTERN_LABELS):
            for j, (name, stats) in enumerate(results.items()):
                x = i - 0.4 + width * (j + 0.5)
                stat = stats[f"{metric}.{pattern}"]
                if stat["mean"] is None:
                    ax.text(x, 1.5, "not used", rotation=90, ha="center", va="bottom", fontsize=7.5, color=MUTED)
                else:
                    _bar(ax, x, stat, width * 0.9, COLORS[name])
                number = printed.get(pattern, {}).get(name)
                if number:
                    ax.plot(x, number.value, **THESIS_MARK)
        ax.set_title(title, color=INK)
        ax.set_ylim(0, 108)
        ax.set_yticks(range(0, 101, 25))
        ax.tick_params(length=0)
    axes[1].set_xticks(range(len(PATTERN_LABELS)), PATTERN_LABELS.values(), color=INK)
    fig.legend(handles=[Patch(color=COLORS[n], label=LABELS[n]) for n in results]
               + [Line2D([], [], label="Thesis, where printed ('near 100%' at 100)", **THESIS_MARK)],
               loc="upper left", bbox_to_anchor=(0.0, 0.965), ncols=len(results) + 1, fontsize=9, handletextpad=0.5)
    fig.subplots_adjust(top=0.88, hspace=0.18)
    _title(fig, "Reasoning patterns by reward configuration",
           "Bars: toy model, mean ± std over seeds. Rare patterns rest on few outputs, so their accuracy is noisy")
    _save(fig, path)


def plot_training(runs: list[dict], path: Path) -> None:
    """Accuracy and length of the training samples over the steps, one line per seed (thesis section 3.4)."""
    configs = [c for c in LABELS if any(r["config"] == c for r in runs)]
    fig, axes = plt.subplots(2, len(configs), figsize=(3.1 * len(configs) + 0.6, 5), sharex=True, sharey="row",
                             squeeze=False)
    for column, config in enumerate(configs):
        for run in (r for r in runs if r["config"] == config):
            steps = [h["step"] for h in run["history"]]
            axes[0, column].plot(steps, [100 * h["accuracy"] for h in run["history"]], color=COLORS[config], lw=1.4,
                                 alpha=0.8)
            axes[1, column].plot(steps, [h["length"] for h in run["history"]], color=COLORS[config], lw=1.4, alpha=0.8)
        axes[0, column].set_title(LABELS[config], color=INK)
        axes[1, column].set_xlabel("GRPO step")
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("Response length (words)")
    for row in axes:
        row[0].set_ylim(bottom=0)
    for ax in axes.flat:
        ax.tick_params(length=0)
    fig.align_ylabels(axes[:, 0])
    fig.subplots_adjust(top=0.86, hspace=0.14, wspace=0.1)
    _title(fig, "Training of the toy model, one line per seed",
           "Measured on training samples at temperature 1, so accuracy differs from the test accuracy")
    _save(fig, path)


def plot_reward_shapes(path: Path) -> None:
    """The cosine length reward for correct and wrong answers (thesis eq 2.6, corrected; see rewards.cosine)."""
    cap, lengths = 1000, range(0, 1201, 5)
    x = [100 * n / cap for n in lengths]
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for correct, color, label in [(True, COLORS["default"], "Correct answer"), (False, COLORS["cosine"], "Wrong answer")]:
        y = [cosine(correct, n, cap) for n in lengths]
        ax.plot(x, y, color=color, lw=2)
        for n, dy in ((0, 9), (cap, -17)):
            value = cosine(correct, n, cap)
            ax.plot(100 * n / cap, value, "o", color=color, markersize=6, clip_on=False, zorder=4)
            ax.annotate(f"{value:.1f}", (100 * n / cap, value), xytext=(0, dy), textcoords="offset points", ha="center",
                        fontsize=9, color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.annotate(label, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK)
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvline(100, color=AXIS, lw=1, ls=(0, (4, 3)))
    ax.text(101, -1.15, "length cap", fontsize=9, color=MUTED, va="bottom")
    ax.set_xlim(-3, 120)
    ax.set_ylim(-1.2, 1.3)
    ax.set_xticks(range(0, 121, 20))
    ax.set_xlabel("Response length (% of the cap; the cap is 500 in the thesis, less in the toy)")
    ax.set_ylabel("Cosine reward")
    ax.tick_params(length=0)
    fig.subplots_adjust(top=0.9)
    _title(fig, "The cosine reward pays wrong answers for length",
           "Thesis eq 2.6 (corrected): a wrong answer gains up to 0.8 by being longer, a correct one loses up to 0.2")
    _save(fig, path)


def load(results: Path) -> tuple[dict, list[dict]]:
    """The summary and exactly the runs it was made from (older files in runs/ are ignored)."""
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    return summary, [json.loads((results / "runs" / n).read_text(encoding="utf-8")) for n in summary["runs"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    plot_reward_shapes(args.out / "reward_shapes.png")
    if not (args.results / "summary.json").exists():
        print("Drew reward_shapes.png only. The other figures need results: run minithesis.experiment first.")
        return
    summary, runs = load(args.results)
    plot_accuracy(summary, args.out / "accuracy.png")
    plot_patterns(summary, args.out / "patterns.png")
    if runs:
        plot_training(runs, args.out / "training.png")


if __name__ == "__main__":
    main()
