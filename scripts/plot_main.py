"""用已完成的 36 次记录作主实验图。不训练，不读测试集。"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ROOT as PROJECT_ROOT
from src.outputs import add_run_options, output_config, figures_dir
from src.plot_fonts import use_cjk_font

METHODS = ("ce", "label_smoothing", "gce", "sce")
METHOD_LABELS = {
    "ce": "交叉熵",
    "label_smoothing": "标签平滑",
    "gce": "广义交叉熵",
    "sce": "对称交叉熵",
}
COLORS = {
    "ce": "#0072B2",
    "label_smoothing": "#C67400",
    "gce": "#008365",
    "sce": "#B04783",
}
CURVE_FIELDS = (
    ("train_noisy_acc", "训练集（含噪标签）"),
    ("train_clean_acc", "训练集（原始标签）"),
    ("val_acc", "干净验证集"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    args = parser.parse_args()
    cfg = output_config(args)
    results = PROJECT_ROOT / cfg["paths"]["results_dir"] / "main"
    figures = figures_dir(cfg)
    figures.mkdir(exist_ok=True)
    use_cjk_font()
    plt.rcParams.update({
        "pdf.fonttype": 42, "font.size": 10, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#87919D", "axes.linewidth": 0.7,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.labelcolor": "#273341", "text.color": "#202C3A",
        "xtick.color": "#364350", "ytick.color": "#364350",
        "axes.axisbelow": True, "path.simplify": False,
    })
    summary = _read_csv(results / "summary_mean_std.csv")
    _plot_metric(summary, "accuracy", "测试准确率", figures / "test_accuracy_vs_noise.png")
    _plot_metric(summary, "macro_f1", "测试 Macro-F1", figures / "test_macro_f1_vs_noise.png")
    _plot_learning_curves(results, figures / "learning_curves_symmetric_40.png")
    print(f"figures: {figures}")


def _plot_metric(summary: list[dict[str, str]], metric: str, ylabel: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.32, 3.12), sharey=True)
    for ax, checkpoint, title in (
        (axes[0], "best", "主检查点"),
        (axes[1], "last", "最后一轮（第 80 轮）"),
    ):
        for index, method in enumerate(METHODS):
            rows = [row for row in summary if row["method"] == method]
            rows.sort(key=lambda row: float(row["noise_rate"]))
            x = [float(row["noise_rate"]) + (index - 1.5) * 0.012 for row in rows]
            y = [float(row[f"{checkpoint}_{metric}_mean"]) for row in rows]
            err = [float(row[f"{checkpoint}_{metric}_std"]) for row in rows]
            ax.errorbar(
                x,
                y,
                yerr=err,
                color=COLORS[method],
                marker=("o", "s", "^", "D")[index],
                markersize=4.6, markeredgewidth=0.8,
                linewidth=1.55, elinewidth=1.05, capsize=2.3,
                label=METHOD_LABELS[method],
            )
        ax.set_title(title)
        ax.set_xlabel("对称噪声比例")
        ax.set_xticks([0.0, 0.2, 0.4])
        ax.set_xticklabels(["0%", "20%", "40%"])
        ax.set_xlim(-0.05, 0.45)
        ax.set_ylim(0, 1.09)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        if metric == "accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#DCE2E8", linewidth=0.6)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend([h.lines[0] for h in handles], labels, loc="upper center",
               ncol=4, frameon=False, columnspacing=1.5, handletextpad=0.5, borderaxespad=0)
    fig.subplots_adjust(left=0.121, right=0.989, bottom=0.152, top=0.789, wspace=0.12)
    _save_plot(fig, path)


def _save_plot(fig, path: Path) -> None:
    """PNG 用于 Markdown 预览，PDF 保留可缩放的文字、标记与曲线。"""
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(path, dpi=360)
    plt.close(fig)


def _plot_learning_curves(results: Path, path: Path) -> None:
    records = {
        (method, seed): _read_csv(results / f"{method}_symmetric_0.40_seed{seed}" / "history.csv")
        for method in METHODS for seed in range(3)
    }
    report = path.parent / "report"
    report.mkdir(exist_ok=True)
    for methods, target in (
        (METHODS, path),
        (METHODS[:2], report / "curves_ce_ls.png"),
        (METHODS[2:], report / "curves_gce_sce.png"),
    ):
        _curve_panel(records, methods, target)


def _curve_panel(records: dict, methods: tuple[str, ...], path: Path) -> None:
    # 分行标注方法，让曲线的颜色和线型共同区分种子。
    styles = (("#243E77", "-"), ("#C25917", (0, (4, 2))), ("#00907B", (0, (1, 1.65))))
    height = 0.79 + 1.0 * len(methods)
    fig, axes = plt.subplots(len(methods), 3, figsize=(6.32, height), sharex=True, sharey=True)
    for row, method in enumerate(methods):
        for col, (field, label) in enumerate(CURVE_FIELDS):
            ax = axes[row, col]
            for seed, (color, style) in enumerate(styles):
                history = records[method, seed]
                ax.plot([int(item["epoch"]) for item in history],
                        [float(item[field]) for item in history],
                        linestyle=style, color=color, linewidth=1.12)
            if row == 0:
                ax.set_title(label, fontsize=10.2, pad=5)
            if col == 0:
                ax.set_ylabel(METHOD_LABELS[method], fontsize=9.6, labelpad=4)
            ax.set_xlim(0, 82)
            ax.set_xticks([1, 20, 40, 60, 80])
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(labelsize=8.5, pad=3)
            ax.grid(axis="y", color="#DCE2E8", linewidth=0.6)
    handles = [Line2D([], [], linestyle=style, color=color, linewidth=1.4,
                      label=f"种子 {seed}") for seed, (color, style) in enumerate(styles)]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=9, handlelength=2.2,
               columnspacing=1.4, frameon=False, borderaxespad=0, borderpad=0.15)
    fig.text(0.013, 1 - 0.1 / height, "纵轴为准确率，横轴为训练轮次", fontsize=9, va="center")
    fig.subplots_adjust(left=0.105, right=0.984, top=1 - 0.52 / height,
                        bottom=0.23 / height, hspace=0.21, wspace=0.12)
    _save_plot(fig, path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    main()
