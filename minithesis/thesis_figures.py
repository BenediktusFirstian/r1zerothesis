"""Chart the results printed in the thesis. Nothing here comes from the mini experiment.

    python -m minithesis.thesis_figures [--out figures]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from minithesis import thesis_numbers as thesis
from minithesis.plots import COLORS, INK, LABELS, ROOT, _save, _title

SOURCE = "Thesis results: Qwen2.5-1.5B, 5 runs per configuration"


def _bars(numbers: dict[str, thesis.ThesisNumber], unit: str, title: str, note: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (name, number) in enumerate(numbers.items()):
        ax.bar(i, number.value, 0.62, color=COLORS[name], yerr=number.std,
               error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 4})
        label = f"{number.value:g}{unit}" + (f" ± {number.std:g}" if number.std else "")
        ax.annotate(label, (i, number.value + (number.std or 0)), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontweight="bold", color=INK)
    ax.set_xticks(range(len(numbers)), [LABELS[name] for name in numbers])
    ax.margins(y=0.15)
    ax.set_ylim(bottom=0)
    fig.subplots_adjust(top=0.84)
    _title(fig, title, note)
    _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    out = parser.parse_args().out
    _bars(thesis.ACCURACY, "%", "The simplest reward gave the best accuracy",
          f"Pass@1 on the GSM8K test set. {SOURCE}.", out / "thesis_accuracy.png")
    _bars(thesis.RESPONSE_LENGTH, "", "Complex rewards gave longer answers",
          f"Mean response length in tokens, ± as printed. {SOURCE}.", out / "thesis_length.png")


if __name__ == "__main__":
    main()
