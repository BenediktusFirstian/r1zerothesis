"""Run the mini experiment: three reward configurations, several seeds each (thesis sections 2.1 and 2.5).

    python -m minithesis.experiment --seeds 5 --steps N --workers 3
    python -m minithesis.experiment --quick

Every finished run is one JSON file, so an interrupted experiment continues where it stopped. A file is reused only
if its settings, base model and training code are the same as now; otherwise that run is done again.
"""

import argparse
import ast
import hashlib
import json
import multiprocessing
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from minithesis import patterns
from minithesis.grpo import train
from minithesis.model import respond
from minithesis.pretrain import STEPS as PRETRAIN_STEPS
from minithesis.pretrain import pretrain
from minithesis.rewards import CONFIGS, accuracy
from minithesis.task import test_problems

ROOT = Path(__file__).resolve().parent.parent
TEMPERATURE, TOP_P = 0.6, 0.95  # sec 2.5.1
PRETRAIN_SEED = 0
TORCH_THREADS = 2
N_SAMPLES = 5
CODE_FILES = ("rewards", "patterns", "task", "model", "pretrain", "grpo")


# --- settings and files ---------------------------------------------------------------------------------------------

def code_hash(folder: Path = Path(__file__).parent) -> str:
    """Hash of the code that decides a result. Comments, docstrings and layout do not count."""
    digest = hashlib.sha256()
    for name in CODE_FILES:
        tree = ast.parse((folder / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node) is not None:
                node.body = node.body[1:]
        digest.update(ast.dump(tree).encode())
    return digest.hexdigest()[:16]


def model_hash(model: torch.nn.Module) -> str:
    """Hash of the weights, so runs from a different base model are never mixed."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode() + tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


def write_atomic(path: Path, text: str) -> None:
    """Write beside the target, then rename: a killed process never leaves half a file under the real name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def write_json(path: Path, data: dict) -> None:
    write_atomic(path, json.dumps(data, indent=1) + "\n")


def load_if_current(path: Path, settings: dict) -> dict | None:
    """The stored result, or None if it is missing, unreadable or was made with other settings."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("settings") == settings else None


# --- one run --------------------------------------------------------------------------------------------------------

def evaluate(model, tokenizer, seed: int, n_test: int) -> tuple[dict, list[dict]]:
    """Pass@1 and pattern statistics on the test split, plus the first few outputs (not selected)."""
    problems = test_problems()[:n_test]
    texts = respond(model, tokenizer, [p.prompt for p in problems], seed, TEMPERATURE, TOP_P)
    metrics = patterns.summarise(texts, [p.gold for p in problems])
    samples = [{"prompt": p.prompt, "gold": p.gold, "output": t, "correct": bool(accuracy(t, p.gold))}
               for p, t in zip(problems[:N_SAMPLES], texts)]
    return metrics, samples


def run_one(config: str, seed: int, settings: dict, path: Path) -> float:
    """Train and evaluate one configuration with one seed, and store the result. Returns the seconds taken."""
    torch.set_num_threads(TORCH_THREADS)
    base = pretrain(PRETRAIN_SEED, settings["pretrain_steps"])  # loads the checkpoint the main process made
    if code_hash() != settings["code"]:
        raise RuntimeError("the code was edited while the experiment was running")
    if model_hash(base[0]) != settings["base_model"]:
        raise RuntimeError("the base model checkpoint changed while the experiment was running")
    torch.manual_seed(seed)
    began = time.perf_counter()
    model, history = train(config, seed, settings["steps"], base)
    metrics, samples = evaluate(model, base[1], seed, settings["n_test"])
    seconds = time.perf_counter() - began
    write_json(path, {"config": config, "seed": seed, "settings": settings, "seconds": round(seconds, 1),
                      "metrics": metrics, "history": history, "samples": samples})
    return seconds


# --- summary --------------------------------------------------------------------------------------------------------

def aggregate(runs: list[dict]) -> dict:
    """Mean and sample standard deviation of every metric. Runs where a metric is undefined (None) are left out."""
    flat = []
    for run in runs:
        row = {}
        for key, value in run["metrics"].items():
            row.update({f"{key}.{k}": v for k, v in value.items()} if isinstance(value, dict) else {key: value})
        flat.append(row)
    result = {}
    for key in flat[0]:
        values = [row[key] for row in flat if row[key] is not None]
        result[key] = {
            "mean": statistics.fmean(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else None,
            "n": len(values),
            "values": [row[key] for row in flat],
        }
    return result


def summarise(out: Path, settings: dict, base: dict) -> dict:
    """Collect all current runs in `out` and write summary.json and summary.md."""
    runs: dict[str, list[dict]] = {}
    files = []
    for config in CONFIGS:
        found = [(p, load_if_current(p, settings)) for p in (out / "runs").glob(f"{config}-*.json")]
        found = sorted(((p, r) for p, r in found if r), key=lambda pair: pair[1]["seed"])
        if found:
            runs[config] = [r for _, r in found]
            files += [p.name for p, _ in found]
    summary = {
        "settings": settings,
        "runs": files,
        "seeds": {"base": [r["seed"] for r in base["runs"]]} | {c: [r["seed"] for r in rs] for c, rs in runs.items()},
        "results": {"base": aggregate(base["runs"])} | {c: aggregate(rs) for c, rs in runs.items()},
    }
    write_json(out / "summary.json", summary)
    write_atomic(out / "summary.md", to_markdown(summary))
    return summary


def _cell(stat: dict, percent: bool = True) -> str:
    if stat["mean"] is None:
        return "not used"
    scale = 100 if percent else 1
    text = f"{stat['mean'] * scale:.1f}"
    if stat["std"] is not None:
        text += f" ± {stat['std'] * scale:.1f}"
    total = len(stat["values"])
    return text if stat["n"] == total else f"{text} ({stat['n']} of {total} runs)"


def to_markdown(summary: dict) -> str:
    """The summary as Markdown tables."""
    results, settings = summary["results"], summary["settings"]
    names = {"think_tag": "think tags", "answer_tag": "answer tags", "step": "step markers",
             "verify": "verification", "correct": "self-correction"}
    header = "| | " + " | ".join(results) + " |\n|---|" + "---:|" * len(results)
    def row(label: str, key: str, percent: bool = True) -> str:
        return f"| {label} | " + " | ".join(_cell(r[key], percent) for r in results.values()) + " |"
    lines = [
        "# Mini experiment results", "",
        "Results of the toy model on the synthetic task, not of the thesis's Qwen2.5-1.5B on GSM8K.", "",
        f"{settings['steps']} GRPO steps per run, {settings['n_test']} test problems, temperature {TEMPERATURE}, "
        f"top-p {TOP_P}. Values are mean ± sample standard deviation.",
        "Runs: " + ", ".join(f"{name} {len(seeds)}" for name, seeds in summary["seeds"].items()) + ". "
        "The base model is one model sampled with several seeds, so its spread is sampling noise only; for the "
        "configurations the spread is over separately trained models.", "",
        header,
        row("Accuracy (%)", "accuracy"),
        row("Response length (words)", "mean_words", percent=False), "",
        "Accuracy per seed (%):", "",
    ]
    lines += [f"- {name}: " + ", ".join(f"{100 * v:.1f}" for v in r["accuracy"]["values"])
              for name, r in results.items()]
    lines += ["", "Share of outputs that use a pattern (%):", "", header]
    lines += [row(label, f"usage.{key}") for key, label in names.items()]
    lines += ["", "Accuracy among the outputs that use it (%):", "", header]
    lines += [row(label, f"accuracy_given.{key}") for key, label in names.items()]
    return "\n".join(lines) + "\n"


# --- the whole experiment -------------------------------------------------------------------------------------------

def run_experiment(configs: list[str], seeds: int, steps: int, workers: int, out: Path,
                   pretrain_steps: int = PRETRAIN_STEPS, n_test: int | None = None) -> tuple[dict, list[str]]:
    """Do every missing run, then summarise. Returns the summary and the names of runs that failed."""
    torch.set_num_threads(TORCH_THREADS)
    print("Base model: pretraining, or loading the checkpoint", flush=True)
    base = pretrain(PRETRAIN_SEED, pretrain_steps)
    settings = {
        "steps": steps, "pretrain_steps": pretrain_steps, "pretrain_seed": PRETRAIN_SEED,
        "n_test": min(n_test or len(test_problems()), len(test_problems())),
        "temperature": TEMPERATURE, "top_p": TOP_P, "base_model": model_hash(base[0]), "code": code_hash(),
    }

    base_settings = settings | {"steps": 0, "seeds": seeds}
    base_record = load_if_current(out / "base.json", base_settings)
    if base_record is None:
        evaluated = [(s, *evaluate(*base, s, settings["n_test"])) for s in range(seeds)]
        base_record = {"settings": base_settings,
                       "runs": [{"seed": s, "metrics": m, "samples": x} for s, m, x in evaluated]}
        write_json(out / "base.json", base_record)
    print(f"Base model accuracy: {100 * statistics.fmean(r['metrics']['accuracy'] for r in base_record['runs']):.1f}%",
          flush=True)

    # Seed by seed, so an interrupted experiment has a balanced set of configurations.
    jobs = [(c, s, settings, out / "runs" / f"{c}-{s}.json") for s in range(seeds) for c in configs]
    todo = [job for job in jobs if load_if_current(job[3], settings) is None]
    print(f"{len(jobs) - len(todo)} runs already done, {len(todo)} to do", flush=True)
    failed: list[str] = []

    def report(job: tuple, get_seconds) -> None:
        name = f"{job[0]}-{job[1]}"
        try:
            print(f"  {name}: done in {get_seconds():.0f} s", flush=True)
        except Exception as error:  # one failed run must not lose the others
            failed.append(name)
            print(f"  {name}: FAILED, {type(error).__name__}: {error}", flush=True)

    if workers == 1:
        for job in todo:
            report(job, lambda job=job: run_one(*job))
    elif todo:
        with ProcessPoolExecutor(min(workers, len(todo)), multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_one, *job): job for job in todo}
            for future in as_completed(futures):
                report(futures[future], future.result)
    return summarise(out, settings, base_record), failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--seeds", type=int, help="runs per configuration, seeds 0..N-1 (default 5; quick: 1)")
    parser.add_argument("--steps", type=int, help="GRPO steps per run (required unless --quick)")
    parser.add_argument("--workers", type=int, default=3, help=f"parallel runs, {TORCH_THREADS} threads each")
    parser.add_argument("--quick", action="store_true",
                        help="small smoke test; its results mean nothing and go to results/quick")
    parser.add_argument("--out", type=Path, help="output folder (default results, or results/quick)")
    args = parser.parse_args()
    if args.steps is None and not args.quick:
        parser.error("--steps is required unless --quick is given")
    for name in ("steps", "seeds", "workers"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name} must be at least 1")

    out = args.out or ROOT / "results" / ("quick" if args.quick else "")
    quick = {"pretrain_steps": 100, "n_test": 50} if args.quick else {}
    summary, failed = run_experiment(list(dict.fromkeys(args.configs)), args.seeds or (1 if args.quick else 5),
                                     args.steps or 10, args.workers, out, **quick)
    print("\n" + to_markdown(summary).replace("±", "+/-"))
    if failed:
        raise SystemExit(f"{len(failed)} runs failed: {', '.join(failed)}. Run the same command to retry them.")


if __name__ == "__main__":
    main()
