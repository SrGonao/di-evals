#!/usr/bin/env python3
"""Evaluate one model with lm-eval, zero-shot, with the settings of the Deep Ignorance comparisons.

Either load a Hugging Face model on this machine:

    uv run python evaluate.py --model EleutherAI/deep-ignorance-pretraining-stage-unfiltered \
        --revision global_step115624 --out ../di-evals-runs/unfiltered/global_step115624

or call a running vLLM server (OpenAI-compatible API) that serves the model:

    uv run python evaluate.py --base-url http://localhost:8000/v1 --step 100000 --out ../di-evals-runs/mymodel/step100000

With a server, lm-eval sends token ids to /v1/completions with echo and logprobs, and reads the log-probability of
each answer. It tokenizes with the server's /tokenize endpoint, or with --tokenizer (a Hugging Face tokenizer) if given.
If the server needs an API key, set OPENAI_API_KEY in the environment.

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
import urllib.request
from pathlib import Path
from typing import Any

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


def _hf_model(a: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    import torch
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(a.device)
    tokenizer = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=a.batch_size, max_length=a.max_length, device=a.device)
    info = {"backend": "hf", "model": a.model, "revision": a.revision, "dtype": "bfloat16", "attention": "eager"}
    return lm, info


def _served_models(base_url: str) -> list[dict[str, Any]]:
    request = urllib.request.Request(f"{base_url}/models")
    if key := os.environ.get("OPENAI_API_KEY"):
        request.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(request, timeout=30) as r:
        return json.load(r)["data"]


def _server_model(a: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    from lm_eval.models.openai_completions import LocalCompletionsAPI

    base_url = a.base_url.rstrip("/")
    served = _served_models(base_url)
    names = [m["id"] for m in served]
    name = a.served_model or (names[0] if len(names) == 1 else None)
    if name not in names:
        raise ValueError(f"The server serves {names}; pass --served-model with one of them")
    lm = LocalCompletionsAPI(
        model=name,
        base_url=f"{base_url}/completions",
        tokenizer_backend="huggingface" if a.tokenizer else "remote",
        tokenizer=a.tokenizer,
        auth_token=os.environ.get("OPENAI_API_KEY"),
        tokenized_requests=True,
        batch_size=a.batch_size,
        num_concurrent=a.num_concurrent,
        max_length=a.max_length,
        max_retries=5,
    )
    info = {
        "backend": "vllm-server",
        "base_url": base_url,
        "model": name,
        "server_model_info": next(m for m in served if m["id"] == name),
        "tokenizer": a.tokenizer or "server /tokenize",
        "num_concurrent": a.num_concurrent,
    }
    return lm, info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Hugging Face model id or local directory, loaded on this machine")
    source.add_argument("--base-url", help="vLLM server, e.g. http://localhost:8000/v1")
    p.add_argument("--revision", default="main", help="With --model: branch, tag or commit, e.g. global_step115624")
    p.add_argument("--served-model", help="With --base-url: the model name, if the server serves more than one")
    p.add_argument("--tokenizer", help="With --base-url: a Hugging Face tokenizer, instead of the server's /tokenize")
    p.add_argument("--num-concurrent", type=int, default=8, help="With --base-url: parallel requests")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", default="all", help=f"Comma list of tasks or presets {sorted(PRESETS)}")
    p.add_argument("--step", type=int, help="Training step for the plot (default: from global_stepN in --revision)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cuda", help="With --model")
    p.add_argument("--max-length", type=int, default=2048, help="Longest prompt plus answer, in tokens")
    a = p.parse_args()

    out = a.out.resolve()
    if _inside_git_checkout(out):
        raise ValueError(f"{out} is inside a git checkout; the sample logs contain the benchmark answers")
    if (out / "results.json").exists():
        raise FileExistsError(out / "results.json")
    step = a.step
    if step is None and a.model and (m := re.fullmatch(r"global_step(\d+)", a.revision)):
        step = int(m.group(1))
    if step is None:
        raise ValueError("Pass --step, or a --revision of the form global_stepN, so that collect_scores.py can plot it")

    from lm_eval import evaluator
    from lm_eval.tasks import TaskManager

    tasks = _tasks(a.tasks)
    lm, info = _server_model(a) if a.base_url else _hf_model(a)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        **info,
        "step": step,
        "tasks": tasks,
        "batch_size": a.batch_size,
        "max_length": a.max_length,
        "num_fewshot": 0,
        "seed": SEED,
        "versions": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "lm_eval")},  # this client
        "task_hashes": {
            str(f.relative_to(TASKS_PATH)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(TASKS_PATH.rglob("*"))
            if f.is_file()
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = evaluator.simple_evaluate(
        model=lm,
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
