#!/usr/bin/env python3
"""Create publication-ready pooled win-rate and cost-quality figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
REPORTS = {
    "Qwen3.7-Flash": ROOT / "reports/formal_combined_cq513_statistics_qwen37flash.json",
    "DeepSeek-V4-Flash": ROOT / "reports/formal_combined_cq513_statistics_deepseekv4flash.json",
}
PAIRWISE_MATRIX_REPORT = (
    ROOT / "reports/formal_contract_only_pairwise_matrix.json"
)
METHODS = [
    ("direct", "Direct"),
    ("plan_then_generate", "Plan-then-Generate"),
    ("best_of_n", r"Best-of-$3$"),
    ("self_refine", "Self-Refine"),
    ("eqpr", "EQPR"),
    ("cars_incumbent_anchored", "ARTS"),
]
COLORS = {
    "Direct": "#8C8C8C",
    "Plan-then-Generate": "#56B4E9",
    r"Best-of-$3$": "#009E73",
    "Self-Refine": "#D55E00",
    "EQPR": "#E69F00",
    "ARTS": "#0072B2",
}


def load_reports() -> dict[str, dict]:
    return {name: json.loads(path.read_text()) for name, path in REPORTS.items()}


def load_pairwise_matrices() -> dict[str, list[list[float]]]:
    report = json.loads(PAIRWISE_MATRIX_REPORT.read_text())
    expected_methods = [key for key, _ in METHODS]
    if report["methods"] != expected_methods:
        raise ValueError("pairwise matrix method order does not match METHODS")
    if report.get("reference_question_visible") is not False:
        raise ValueError("paper pairwise matrix must use the contract-only protocol")
    return report["tracks"]


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_win_rates(
    matrices: dict[str, list[list[float]]],
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.15), sharex=True, sharey=True)
    labels = [
        "Direct",
        "Plan",
        "Best-of-3",
        "Self-Refine",
        "EQPR",
        "ARTS",
    ]
    keys = [key for key, _ in METHODS]
    cmap = LinearSegmentedColormap.from_list(
        "win_rate",
        ["#2166AC", "#F7F7F7", "#B2182B"],
    )
    norm = TwoSlopeNorm(vmin=10, vcenter=50, vmax=90)
    image = None

    for ax, (track, values) in zip(axes, matrices.items()):
        matrix = np.array(values, dtype=float)
        if matrix.shape != (len(keys), len(keys)):
            raise ValueError(f"{track} pairwise matrix has shape {matrix.shape}")
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="equal")
        for row in range(len(keys)):
            for column in range(len(keys)):
                value = matrix[row, column]
                label = f"{value:.1f}%"
                text_color = (
                    "white" if value < 27 or value > 73 else "#222222"
                )
                ax.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    color=text_color,
                )
        ax.set_title(track)
        ax.set_xticks(np.arange(len(labels)), labels, rotation=38, ha="right")
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.set_xlabel("Method B")
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    axes[0].set_ylabel("Method A")
    colorbar_axis = fig.add_axes([0.91, 0.22, 0.015, 0.62])
    colorbar = fig.colorbar(
        image,
        cax=colorbar_axis,
        orientation="vertical",
        ticks=[10, 30, 50, 70, 90],
    )
    colorbar.set_label("A over B: decisive win rate (%)")
    colorbar.outline.set_linewidth(0.5)
    fig.subplots_adjust(left=0.115, right=0.87, bottom=0.19, top=0.90, wspace=0.24)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"cars_pairwise_win_rates.{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_cost_quality(reports: dict[str, dict], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45), sharey=True)
    for ax, (track, report) in zip(axes, reports.items()):
        for key, label in METHODS:
            summary = report["methods"][key]
            x = summary["natural_run_generation"]["tokens_per_item"]
            y = summary["mean_score"]
            lo, hi = summary["bootstrap_mean_95_ci"]
            ax.errorbar(
                x,
                y,
                yerr=[[y - lo], [hi - y]],
                fmt="o",
                ms=5.0 if label in ("EQPR", "ARTS") else 4.0,
                color=COLORS[label],
                ecolor=COLORS[label],
                elinewidth=0.9,
                capsize=2,
                zorder=3,
            )
            if track.startswith("Qwen"):
                offsets = {
                    "Direct": (-6, 9),
                    "Plan-then-Generate": (4, 8),
                    r"Best-of-$3$": (4, 6),
                    "Self-Refine": (4, 7),
                    "EQPR": (-28, 7),
                    "ARTS": (4, 7),
                }
            else:
                offsets = {
                    "Direct": (-5, 10),
                    "Plan-then-Generate": (4, 8),
                    r"Best-of-$3$": (4, 6),
                    "Self-Refine": (4, 7),
                    "EQPR": (-28, 7),
                    "ARTS": (4, 7),
                }
            ax.annotate(label, (x, y), xytext=offsets[label], textcoords="offset points", fontsize=6.2)

        eqpr = report["methods"]["eqpr"]["natural_run_generation"]["tokens_per_item"]
        cars = report["methods"]["cars_incumbent_anchored"]["natural_run_generation"]["tokens_per_item"]
        reduction = 100 * (1 - cars / eqpr)
        y_arrow = 7.02 if track.startswith("Qwen") else 5.98
        ax.annotate(
            "",
            xy=(cars, y_arrow),
            xytext=(eqpr, y_arrow),
            arrowprops={"arrowstyle": "<->", "lw": 0.8, "color": "#4D4D4D"},
        )
        ax.text(np.sqrt(cars * eqpr), y_arrow + 0.12, f"{reduction:.1f}% fewer", ha="center", fontsize=6.3)
        ax.set_xscale("log")
        ax.set_title(track)
        ax.set_xlabel("Generation tokens per contract (log scale)")
        ax.grid(color="#E1E1E1", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Independent quality score (0--10)")
    axes[0].set_ylim(4.75, 7.9)
    fig.tight_layout(w_pad=1.3)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"cars_cost_quality_frontier.{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_style()
    output_dir = ROOT / "paper/figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = load_reports()
    plot_win_rates(load_pairwise_matrices(), output_dir)
    plot_cost_quality(reports, output_dir)
    print(output_dir / "cars_pairwise_win_rates.pdf")
    print(output_dir / "cars_cost_quality_frontier.pdf")


if __name__ == "__main__":
    main()
