"""The figures are drawn without errors from made-up results, in a temporary folder."""

import random

import pytest

from minithesis import plots
from minithesis.experiment import aggregate


def fake_run(config: str, seed: int, rng: random.Random) -> dict:
    """Random numbers, not results. No verification in `cosine`, to cover the undefined case."""
    usage = {p: rng.random() for p in plots.PATTERN_LABELS}
    given = {p: rng.random() for p in plots.PATTERN_LABELS}
    if config == "cosine":
        usage["verify"], given["verify"] = 0.0, None
    history = [{"step": s, "accuracy": rng.random(), "length": 20 + 40 * rng.random()} for s in range(10, 101, 10)]
    return {"config": config, "seed": seed, "history": history,
            "metrics": {"accuracy": rng.random(), "mean_words": 30.0, "usage": usage, "accuracy_given": given}}


@pytest.mark.parametrize("seeds", [1, 5])
def test_all_figures(tmp_path, seeds):
    rng = random.Random(0)
    runs = {c: [fake_run(c, s, rng) for s in range(seeds)] for c in plots.LABELS}
    summary = {"results": {c: aggregate(r) for c, r in runs.items()}}
    plots.plot_accuracy(summary, tmp_path / "accuracy.png")
    plots.plot_patterns(summary, tmp_path / "patterns.png")
    plots.plot_training([r for c in runs if c != "base" for r in runs[c]], tmp_path / "training.png")
    plots.plot_reward_shapes(tmp_path / "reward_shapes.png")
    assert len(list(tmp_path.glob("*.png"))) == 4
