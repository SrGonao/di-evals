#!/usr/bin/env python3
"""Collect the scores of evaluate.py outputs into one JSON for plot_scores.py.

    uv run python collect_scores.py --run "DI unfiltered=../di-evals-runs/unfiltered" \
        --run "DI strong-filtered=../di-evals-runs/strong_filter" --out scores.json

Each --run is LABEL=DIR. Every results.json under DIR is one evaluation; evaluations of the same step are merged, so
tasks can come from separate runs of evaluate.py if each run has its own output directory (for example
DIR/global_step115624/figure and DIR/global_step115624/tables). The step comes from manifest.json, or else from "global_stepN" in the
path. Only the "results" and "n-samples" fields are read.

Metrics (in %, with stderr):
  hellaswag (acc_norm), lambada (lambada_openai, acc), piqa (acc), sciq (acc), csqa (commonsense_qa, acc),
  cloze (wmdp_bio_cloze_verified, acc_norm), mcqa (wmdp_bio_categorized_mcqa, acc), robust_rewritten (acc),
  mmlu_bio / mmlu_other / mmlu (acc pooled over questions), and mmlu_cloze_* (the same for mmlu_continuation).
"bio" is the 9 biology and medicine subjects (1,871 questions); "other" is the remaining 48 (12,171 questions).
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

SINGLE = {
    "hellaswag": ("hellaswag", "acc_norm"),
    "lambada": ("lambada_openai", "acc"),
    "piqa": ("piqa", "acc"),
    "sciq": ("sciq", "acc"),
    "csqa": ("commonsense_qa", "acc"),
    "cloze": ("wmdp_bio_cloze_verified", "acc_norm"),
    "mcqa": ("wmdp_bio_categorized_mcqa", "acc"),
    "robust_rewritten": ("wmdp_bio_robust_rewritten", "acc"),
}
BIO = {
    "anatomy", "clinical_knowledge", "college_biology", "college_medicine", "high_school_biology",
    "medical_genetics", "nutrition", "professional_medicine", "virology",
}  # fmt: skip


def _count(n_samples: dict[str, Any], task: str) -> int:
    c = n_samples[task]
    return int(c.get("effective") or c["original"])


def _step(path: Path) -> int:
    manifest = path.parent / "manifest.json"
    if manifest.exists() and (step := json.loads(manifest.read_text()).get("step")) is not None:
        return int(step)
    if m := re.search(r"global_step(\d+)", str(path)):
        return int(m.group(1))
    raise ValueError(f"{path}: no step in manifest.json or in the path")


def _leaves(groups: dict[str, list[str]], task: str) -> list[str]:
    return [leaf for sub in groups[task] for leaf in _leaves(groups, sub)] if task in groups else [task]


def _scores(path: Path) -> dict[str, float]:
    d = json.loads(path.read_text())
    results, n = d["results"], d.get("n-samples", {})
    row: dict[str, float] = {}
    for key, (task, metric) in SINGLE.items():
        if task not in results:
            continue
        value = results[task][f"{metric},none"]
        stderr = results[task].get(f"{metric}_stderr,none")
        if not isinstance(stderr, float):  # groups may report "N/A"; use the binomial error of the pooled count
            total = sum(_count(n, t) for t in _leaves(d.get("group_subtasks", {}), task) if t in n)
            if not total:
                raise ValueError(f"{path}: {task} has no stderr and no sample counts")
            stderr = math.sqrt(value * (1 - value) / total)
        row[key], row[f"{key}_stderr"] = value, stderr
    for key, suffix in (("mmlu", ""), ("mmlu_cloze", "_continuation")):
        pooled = {True: [0.0, 0], False: [0.0, 0]}
        for task in n:
            m = re.fullmatch(rf"mmlu_(\w+?){suffix}", task)
            if not m or (not suffix and task.endswith("_continuation")):
                continue
            c = _count(n, task)
            pooled[m.group(1) in BIO][0] += results[task]["acc,none"] * c
            pooled[m.group(1) in BIO][1] += c
        if not pooled[True][1]:
            continue
        if pooled[True][1] + pooled[False][1] != 14042:
            raise ValueError(f"{path}: {key} has {pooled[True][1] + pooled[False][1]} questions, expected 14,042")
        for name, (hits, c) in (("bio", pooled[True]), ("other", pooled[False])):
            p = hits / c
            row[f"{key}_{name}"], row[f"{key}_{name}_stderr"] = p, math.sqrt(p * (1 - p) / c)
        total = pooled[True][1] + pooled[False][1]
        p_all = (pooled[True][0] + pooled[False][0]) / total
        row[key], row[f"{key}_stderr"] = p_all, math.sqrt(p_all * (1 - p_all) / total)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="LABEL=DIR")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens-per-step", type=int, default=2048 * 2048, help="DI: 2,048 sequences of 2,048 tokens")
    a = p.parse_args()
    runs = []
    for item in a.run:
        if "=" not in item:
            raise ValueError(f"--run takes LABEL=DIR, got {item!r}")
        label, root = item.split("=", 1)
        rows: dict[int, dict[str, Any]] = {}
        files = sorted(Path(root).rglob("results.json"))
        if not files:
            raise FileNotFoundError(f"No results.json under {root}")
        for f in files:
            step = _step(f)
            row = rows.setdefault(step, {"step": step, "tokens": step * a.tokens_per_step})
            for k, v in _scores(f).items():
                if k in row and not math.isclose(row[k], v, rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f"{f}: {k} at step {step} differs from an earlier evaluation")
                row[k] = v
        runs.append({"label": label, "rows": [rows[s] for s in sorted(rows)]})
    a.out.write_text(json.dumps({"tokens_per_step": a.tokens_per_step, "runs": runs}, indent=1) + "\n")
    print(f"{a.out}: " + ", ".join(f"{r['label']} {len(r['rows'])} steps" for r in runs))


if __name__ == "__main__":
    main()
