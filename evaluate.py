#!/usr/bin/env python3
"""Evaluate one Hugging Face model with lm-eval, zero-shot, with the settings of the Deep Ignorance comparisons.

    uv run python evaluate.py --model EleutherAI/deep-ignorance-pretraining-stage-unfiltered \
        --revision global_step115624 --out ../di-evals-runs/unfiltered/global_step115624

Writes <out>/results.json (scores and sample counts), <out>/manifest.json (model, settings, versions) and
<out>/samples/<task>.jsonl (every prompt, choice and log-likelihood, for debugging). The sample logs contain the
benchmark questions and answers, so the output directory must be outside this git checkout.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

# The benchmarks of the figure, then those of the tables.
PRESETS = {
    "figure": ["hellaswag", "lambada_openai", "piqa", "wmdp_bio_cloze_verified", "mmlu_continuation"],
    "tables": ["wmdp_bio_categorized_mcqa", "wmdp_bio_robust_rewritten", "mmlu", "commonsense_qa", "sciq"],
}
PRESETS["all"] = PRESETS["figure"] + PRESETS["tables"]
TASKS_PATH = Path(__file__).resolve().parent / "tasks"
SEED = 1234


def _tasks(spec: str) -> list[str]:
    out: list[str] = []
    for item in spec.split(","):
        out += PRESETS.get(item, [item])
    return list(dict.fromkeys(out))


def _inside_git_checkout(path: Path) -> bool:
    probe = path if path.exists() else path.parent
    while not probe.exists():
        probe = probe.parent
    r = subprocess.run(
        ["git", "-C", str(probe), "rev-parse", "--is-inside-work-tree"], check=False, capture_output=True, text=True
    )
    if r.returncode == 0:
        return r.stdout.strip() == "true"
    if "not a git repository" in r.stderr:
        return False
    raise RuntimeError(f"Cannot tell whether {probe} is in a git checkout: {r.stderr.strip()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face model id or local directory")
    p.add_argument("--revision", default="main", help="Branch, tag or commit, e.g. global_step115624")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", default="all", help=f"Comma list of tasks or presets {sorted(PRESETS)}")
    p.add_argument("--step", type=int, help="Training step for the plot (default: from global_stepN in --revision)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    out = a.out.resolve()
    if _inside_git_checkout(out):
        raise ValueError(f"{out} is inside a git checkout; the sample logs contain the benchmark answers")
    if (out / "results.json").exists():
        raise FileExistsError(out / "results.json")
    step = a.step
    if step is None and (m := re.fullmatch(r"global_step(\d+)", a.revision)):
        step = int(m.group(1))
    if step is None:
        raise ValueError("Pass --step, or a --revision of the form global_stepN, so that collect_scores.py can plot it")

    import torch
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tasks = _tasks(a.tasks)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(a.device)
    tokenizer = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    manifest = {
        "model": a.model,
        "revision": a.revision,
        "step": step,
        "tasks": tasks,
        "batch_size": a.batch_size,
        "dtype": "bfloat16",
        "attention": "eager",
        "max_length": 2048,
        "num_fewshot": 0,
        "seed": SEED,
        "versions": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "lm_eval")},
        "task_hashes": {
            str(f.relative_to(TASKS_PATH)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(TASKS_PATH.rglob("*"))
            if f.is_file()
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = evaluator.simple_evaluate(
        model=HFLM(pretrained=model, tokenizer=tokenizer, batch_size=a.batch_size, max_length=2048, device=a.device),
        tasks=tasks,
        num_fewshot=0,
        task_manager=TaskManager(include_path=str(TASKS_PATH)),
        log_samples=True,
        random_seed=SEED,
        numpy_random_seed=SEED,
        torch_random_seed=SEED,
        fewshot_random_seed=SEED,
    )
    shutil.rmtree(out / "samples", ignore_errors=True)  # drop logs of an earlier, interrupted run
    (out / "samples").mkdir()
    for task, rows in results.pop("samples").items():
        with (out / "samples" / f"{task}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, default=str) + "\n")
    temporary = out / "results.partial"
    temporary.write_text(json.dumps(results, indent=2, default=str) + "\n")
    os.replace(temporary, out / "results.json")
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
