"""Plot five reported Control50 action-KL checkpoints from the public CSV.

Run from any directory with matplotlib installed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import rows

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "figures" / "control50-action-kl.png"


def main():
    checkpoints = sorted(
        (int(row["step"]), float(row["action_kl"]))
        for row in rows("diagnostic")
        if row["group"] == "Control50" and row["split"] == "train_out_diagnostic"
    )
    steps, values = zip(*checkpoints)
    decrease = 100 * (1 - values[-1] / values[0])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "#18283E", "axes.labelcolor": "#223851"})
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160, facecolor="white")
    fig.subplots_adjust(left=.13, right=.95, top=.73, bottom=.21)
    fig.text(.13, .89, "Action KL decreases during online distillation",
             fontsize=19, weight="bold")
    fig.text(.13, .81, "Control50 · 8 fixed out-of-training states · original screenshots",
             fontsize=11, color="#475C71")

    ax.plot(steps, values, color="#087F8C", marker="o", markersize=8, linewidth=2.7,
            markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    for i, (x, y) in enumerate(checkpoints):
        ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 10 if i != 3 else -18),
                    textcoords="offset points", ha="center", color="#17384D",
                    fontsize=10, weight="bold")
    ax.text(.98, .92, f"−{decrease:.2f}% vs. step 0", transform=ax.transAxes,
            ha="right", va="top", fontsize=11, color="#066672",
            bbox={"facecolor":"#E5F7F7", "edgecolor":"none", "boxstyle":"round,pad=0.55"})
    ax.set(xlabel="LoRA update steps", ylabel="Mean action KL per token",
           xticks=steps, xlim=(-13, 307), ylim=(1.82, 2.67))
    ax.grid(axis="y", color="#E1E9F0")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9FB0C0")
    ax.tick_params(color="#9FB0C0", labelcolor="#475C71")
    fig.text(.13, .055, "Checkpoint averages from diagnostic_report.csv. Task success is evaluated separately.",
             fontsize=9, color="#526980")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
