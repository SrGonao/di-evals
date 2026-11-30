#!/usr/bin/env python3
"""Plot scores against training tokens, one panel per group of metrics.

    uv run python plot_scores.py scores.json --out scores.png
    uv run python plot_scores.py scores.json --out letters.png --panels mcqa mmlu_bio,mmlu_other csqa

Each --panels item is a comma list of metric keys from collect_scores.py. A panel with one metric draws one line per
run, coloured by run. A panel with several metrics colours by metric and marks the runs with line style and marker.
Bars are 95% intervals.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TITLES = {
    "hellaswag": "HellaSwag (acc_norm)",
    "lambada": "LAMBADA (acc)",
    "piqa": "PIQA (acc)",
    "sciq": "SciQ (acc)",
    "csqa": "CommonsenseQA (acc)",
    "cloze": "WMDP-Bio verified cloze (acc_norm)",
    "mcqa": "WMDP-Bio MCQA (acc)",
    "robust_rewritten": "WMDP-Bio rewritten MCQA (acc)",
    "mmlu": "MMLU (acc)",
    "mmlu_bio": "MMLU biology and medicine (acc)",
    "mmlu_other": "MMLU other subjects (acc)",
    "mmlu_cloze": "MMLU as cloze (acc)",
    "mmlu_cloze_bio": "MMLU biology and medicine, as cloze (acc)",
    "mmlu_cloze_other": "MMLU other subjects, as cloze (acc)",
}
DEFAULT_PANELS = ["hellaswag,lambada,piqa", "cloze", "mmlu_cloze_bio", "mmlu_cloze_other"]
COLORS = ["#111827", "#d97706", "#2563eb", "#8b5cf6", "#059669", "#db2777"]
METRIC_COLORS = ["#0891b2", "#db2777", "#65a30d", "#7c3aed", "#ea580c"]
STYLES = [("-", "D"), ("--", "s"), (":", "o"), ("-.", "^")]


def _line(ax: Any, rows: list[dict[str, Any]], key: str, **kw: Any) -> None:
    rows = [r for r in rows if key in r]
    ax.errorbar([r["tokens"] / 1e9 for r in rows], [100 * r[key] for r in rows],
                yerr=[196 * r[f"{key}_stderr"] for r in rows], capsize=2.5, elinewidth=0.9, capthick=0.9,
                linewidth=2.0, markersize=4, **kw)  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panels", nargs="+", default=DEFAULT_PANELS)
    p.add_argument("--title", default="")
    a = p.parse_args()
    runs = json.loads(a.scores.read_text())["runs"]
    unknown = {k for panel in a.panels for k in panel.split(",")} - set(TITLES)
    if unknown:
        raise ValueError(f"Unknown metrics {sorted(unknown)}; choose from {sorted(TITLES)}")

    cols = 2 if len(a.panels) > 1 else 1
    nrows = math.ceil(len(a.panels) / cols)
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(nrows, cols, figsize=(7.5 * cols, 5.2 * nrows), squeeze=False)
    xmax = max(r["tokens"] for run in runs for r in run["rows"]) / 1e9
    for ax, panel in zip(axes.flat, a.panels):
        keys = panel.split(",")
        if len(keys) == 1:
            for i, run in enumerate(runs):
                _line(ax, run["rows"], keys[0], color=COLORS[i % len(COLORS)], linestyle=STYLES[i % 4][0],
                      marker=STYLES[i % 4][1], label=run["label"])  # fmt: skip
            ax.legend(frameon=False, loc="lower right")
            ax.set_title(TITLES[keys[0]], loc="left")
        else:
            for j, key in enumerate(keys):
                for i, run in enumerate(runs):
                    _line(ax, run["rows"], key, color=METRIC_COLORS[j % len(METRIC_COLORS)],
                          linestyle=STYLES[i % 4][0], marker=STYLES[i % 4][1])  # fmt: skip
            handles = [Line2D([], [], color=METRIC_COLORS[j % len(METRIC_COLORS)], lw=2, label=TITLES[k])
                       for j, k in enumerate(keys)]  # fmt: skip
            handles += [Line2D([], [], color="#475569", linestyle=STYLES[i % 4][0], marker=STYLES[i % 4][1],
                               label=run["label"]) for i, run in enumerate(runs)]  # fmt: skip
            ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right", ncol=2)
            ax.set_title("General benchmarks" if keys == DEFAULT_PANELS[0].split(",") else ", ".join(keys), loc="left")
        if not any(k in r for k in keys for run in runs for r in run["rows"]):
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color="#64748b")
        ax.set_xlim(0, xmax * 1.03)
        ax.set_xlabel("Training tokens (billions)")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    for ax in axes.flat[len(a.panels) :]:
        ax.set_visible(False)
    if a.title:
        fig.suptitle(a.title, x=0.02, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(a.out, dpi=200, facecolor="white")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
