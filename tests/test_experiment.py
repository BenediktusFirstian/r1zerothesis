"""The experiment runner, with fast stand-ins for pretraining, training and sampling."""

import json
import shutil
from pathlib import Path

import pytest
import torch

from minithesis import experiment
from minithesis.experiment import aggregate, load_if_current, run_experiment, write_json


@pytest.fixture
def calls(monkeypatch):
    """Replace the slow parts; collects the (config, seed) of every training that really happens."""
    done = []

    def fake_train(config, seed, steps, base):
        done.append((config, seed))
        if (config, seed) == ("cosine", 1) and fake_train.fail:
            raise RuntimeError("boom")
        return base[0], [{"step": steps, "accuracy": 0.5, "length": 9.0}]

    fake_train.fail = False
    model = torch.nn.Linear(2, 2)
    monkeypatch.setattr(experiment, "pretrain", lambda seed, steps: (model, None))
    monkeypatch.setattr(experiment, "train", fake_train)
    monkeypatch.setattr(experiment, "respond", lambda model, tok, prompts, seed, *_: [
        "<think> First, 1 + 1 = 2 . </think> <answer> 2 </answer>"] * len(prompts))
    done_info = type("Calls", (), {"done": done, "train": fake_train, "model": model})
    return done_info


def run(out, steps=3, configs=("default", "cosine"), seeds=2):
    return run_experiment(list(configs), seeds, steps, workers=1, out=out, n_test=20)


def test_writes_runs_and_summary(calls, tmp_path):
    summary, failed = run(tmp_path)
    assert not failed and len(calls.done) == 4
    record = json.loads((tmp_path / "runs" / "cosine-1.json").read_text(encoding="utf-8"))
    assert len(record["samples"]) == 5 and record["history"] and record["metrics"]["usage"]["step"] == 1
    assert summary["results"]["default"]["accuracy"]["n"] == 2
    assert "not used" in (tmp_path / "summary.md").read_text(encoding="utf-8")  # no verification in these outputs
    assert not list(tmp_path.rglob("*.tmp"))


def test_resume_skips_finished_and_repairs_broken(calls, tmp_path):
    run(tmp_path)
    (tmp_path / "runs" / "default-0.json").write_text('{"config": "defau')
    calls.done.clear()
    run(tmp_path)
    assert calls.done == [("default", 0)]


def test_other_settings_are_not_reused(calls, tmp_path):
    run(tmp_path, steps=3)
    calls.done.clear()
    summary, _ = run(tmp_path, steps=4, configs=["default"])
    assert calls.done == [("default", 0), ("default", 1)]
    assert "cosine" not in summary["results"]  # the 3-step cosine runs are still on disk, but not mixed in


def test_other_base_model_or_code_is_not_reused(calls, tmp_path, monkeypatch):
    run(tmp_path)
    calls.done.clear()
    with torch.no_grad():
        calls.model.weight.add_(1)
    run(tmp_path)
    assert len(calls.done) == 4
    monkeypatch.setattr(experiment, "code_hash", lambda: "changed")
    run(tmp_path)
    assert len(calls.done) == 8


def test_code_hash_sees_code_but_not_comments(tmp_path):
    source = Path(experiment.__file__).parent
    for name in experiment.CODE_FILES:
        shutil.copy(source / f"{name}.py", tmp_path)
    before = experiment.code_hash(tmp_path)
    assert before == experiment.code_hash()
    rewards = tmp_path / "rewards.py"
    text = rewards.read_text(encoding="utf-8")
    rewards.write_text(text + "\n# a comment\n", encoding="utf-8")
    assert experiment.code_hash(tmp_path) == before
    changed = text.replace("0.8 + 0.1 * (1 + math.cos", "0.8 + 0.5 * (1 - math.cos")  # eq 2.6 as printed
    assert changed != text
    rewards.write_text(changed, encoding="utf-8")
    assert experiment.code_hash(tmp_path) != before


def test_one_failure_keeps_the_rest_and_can_be_retried(calls, tmp_path):
    calls.train.fail = True
    summary, failed = run(tmp_path)
    assert failed == ["cosine-1"] and summary["seeds"]["cosine"] == [0]
    calls.train.fail = False
    calls.done.clear()
    summary, failed = run(tmp_path)
    assert calls.done == [("cosine", 1)] and not failed and summary["seeds"]["cosine"] == [0, 1]


def test_aggregate_skips_undefined_values():
    runs = [{"metrics": {"accuracy": a, "accuracy_given": {"verify": v}}} for a, v in [(0.2, None), (0.4, 0.5)]]
    result = aggregate(runs)
    assert result["accuracy"]["mean"] == pytest.approx(0.3)
    assert result["accuracy"]["std"] == pytest.approx(0.1414, abs=1e-3)  # sample standard deviation
    assert result["accuracy_given.verify"] == {"mean": 0.5, "std": None, "n": 1, "values": [None, 0.5]}


def test_load_if_current_needs_equal_settings(tmp_path):
    write_json(tmp_path / "a.json", {"settings": {"steps": 1}})
    assert load_if_current(tmp_path / "a.json", {"steps": 1})
    assert load_if_current(tmp_path / "a.json", {"steps": 2}) is None
    assert load_if_current(tmp_path / "missing.json", {}) is None
