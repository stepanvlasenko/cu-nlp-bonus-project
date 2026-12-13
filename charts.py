from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

INK = "#143146"
BLUE = "#126a92"
GREEN = "#008770"
ORANGE = "#cb581d"
GRAY = "#50667a"
OUTPUT = Path("results/figures")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": "#c7d4da", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.titleweight": "bold",
                     "xtick.color": GRAY, "ytick.color": GRAY, "xtick.major.size": 0, "ytick.major.size": 0,
                     "legend.frameon": False, "grid.color": "#e1e9ed", "axes.axisbelow": True})


def export(fig, name):
    fig.savefig(OUTPUT / (name + ".png"), dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def unseen():
    d = pd.read_csv("results/leave_one_out.csv")
    order = ["ensemble", "base_attention", "q3_attention", "features", "embedding", "judge"]
    z = d.pivot(index="generator", columns="method", values="tpr_at_fpr_1pct")[order].sort_values("features")
    n = d.groupby("generator").n_llm.first()
    labels = [i.replace("-FP8-fix", "").replace("-Instruct-v0.3", "").replace("-Instruct", "") + f"   ({n[i]})" for i in z.index]
    fig, ax = plt.subplots(figsize=(10.3, 4.1))
    cm = LinearSegmentedColormap.from_list("rate", ["#edf3f7", "#9fdacf", "#006453"])
    ax.imshow(z.to_numpy(), vmin=0, vmax=1.0, cmap=cm, aspect="auto")
    ax.set_xticks(range(len(order)), ["Ансамбль", "8B", "4B", "CatBoost", "E5", "Судья"])
    ax.set_yticks(range(len(labels)), labels)
    ax.xaxis.tick_top()
    ax.tick_params(pad=9)
    for (i, j), val in np.ndenumerate(z.to_numpy()):
        ax.text(j, i, f"{val:.1%}", ha="center", va="center", color="white" if val > 0.6 else INK, weight="bold")
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Найденные генерации при 1% ложных срабатываний", loc="left", pad=18)
    export(fig, "unseen")


def sensitivity():
    d = pd.read_csv("results/format_sensitivity.csv")
    order = ["original", "flipped_5", "flipped_15", "flipped_30", "stripped"]
    a = d.groupby("scenario").mean().loc[order]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for k, c, label, off in [("pr_auc", BLUE, "PR-AUC", 0.006), ("f1", ORANGE, "F1", -0.009)]:
        ax.plot(np.arange(5), a[k], "o-", color=c, lw=2.2, ms=7, label=label)
        for i, v in enumerate(a[k]):
            ax.text(i, v + off, f"{v:.3f}", ha="center", va="center", color=c, weight="bold", fontsize=10)
    ax.set_xticks(np.arange(5), ["Исходные", "5% замен", "15% замен", "30% замен", "Все очищены"])
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(0.90, 1.016)
    ax.set_yticks([0.9, 0.925, 0.95, 0.975, 1.0])
    ax.grid(axis="y")
    ax.legend(loc="lower left", ncol=2)
    ax.set_title("Что меняет один символ в конце документа", loc="left", pad=12)
    export(fig, "sensitivity")


def shares():
    d = pd.read_csv("cc_share.csv")
    d = d[d.domain == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, lang, label in zip(axes, ["en", "ru"], ["Английский", "Русский"]):
        z = d[d.lang == lang].sort_values("year")
        ax.fill_between(z.year, z.ci_low, z.ci_high, color=GREEN, alpha=0.14, label="95% интервал")
        ax.plot(z.year, z.raw_share, "o--", color=GRAY, ms=4, label="Срабатывания")
        ax.plot(z.year, z.corrected_share, "o-", color=GREEN, lw=2.4, ms=5, label="С поправкой")
        ax.grid(axis="y")
        ax.set_xticks(z.year)
        ax.tick_params(axis="x", labelsize=9, pad=7)
        ax.set_ylim(-0.012, max(0.10, d.raw_share.max() * 1.07, d.ci_high.max() * 1.06))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(label, loc="left", pad=10)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.subplots_adjust(wspace=0.12)
    export(fig, "shares")


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True, parents=True)
    unseen()
    sensitivity()
    shares()
