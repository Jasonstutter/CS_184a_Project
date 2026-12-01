"""Plots shared by notebooks/fusion.ipynb and project.ipynb."""

import matplotlib.pyplot as plt
import numpy as np

# One fixed color per model, the same in every chart (series slots 1-4 of the project palette).
COLORS = {"cnn_only": "#257de0", "metadata_only": "#f47230", "late_stacking": "#00b894",
          "intermediate": "#f2a600"}
GRAY, TEXT_SECONDARY = "#9c9c9c", "#6b6b6b"

LABELS = {
    "cnn_only": "CNN only",
    "metadata_only": "Metadata only",
    "late_average_equal": "Late: equal average",
    "late_average": "Late: weighted average",
    "late_stacking": "Late: stacking",
    "intermediate": "Intermediate",
    "cnn_restacked": "Control: CNN restacked",
    "embedding_only": "Control: embedding only",
}
FUSION = ["late_average_equal", "late_average", "late_stacking", "intermediate"]
CONTROLS = ["cnn_only", "cnn_restacked", "embedding_only"]


def style():
    """The look the metadata notebooks use: no top/right spines, light horizontal grid."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "axes.grid.axis": "y", "grid.color": "#e6e6e6", "axes.axisbelow": True})


def plot_gains(ci, metric="balanced_acc", vs="metadata_only", ax=None, xlabel=None):
    """Forest plot: each method's difference from `vs` with its 95% bootstrap interval.

    Fusion methods in blue, controls in gray; an interval clear of the dashed zero line means
    the difference holds up under resampling patients.
    """
    rows = ci[(ci["metric"] == metric) & (ci["vs"] == vs)].set_index("method")
    order = [m for m in FUSION + CONTROLS if m in rows.index][::-1]  # first method at the top
    ax = ax or plt.subplots(figsize=(8, 0.42 * len(order) + 1.2))[1]
    for y, m in enumerate(order):
        r = rows.loc[m]
        color = COLORS["cnn_only"] if m in FUSION else GRAY
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(r["estimate"], y, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(1.02, y, f"{r['estimate']:+.3f}  [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=TEXT_SECONDARY)
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(order)), [LABELS[m] for m in order])
    ax.set_xlabel(xlabel or f"{metric.replace('_', ' ')} minus {LABELS[vs].lower()} (95% CI)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.plot([], [], "o-", color=COLORS["cnn_only"], label="fusion")
    ax.plot([], [], "o-", color=GRAY, label="control")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    lo, hi = min(rows["ci_low"].min(), 0), max(rows["ci_high"].max(), 0)
    ax.set_xlim(lo - 0.01, hi + 0.01)  # the value labels sit just right of the axes
    return ax


def plot_recall(recalls: dict, classes, ax=None):
    """Grouped bars of per-class recall; recalls = {method: [recall per class]}."""
    ax = ax or plt.subplots(figsize=(9, 3.8))[1]
    x = np.arange(len(classes))
    w = 0.8 / len(recalls)
    for i, (m, r) in enumerate(recalls.items()):
        ax.bar(x + (i - (len(recalls) - 1) / 2) * w, r, w - 0.03, color=COLORS.get(m, GRAY), label=LABELS[m])
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall (out-of-fold)")
    ax.legend(frameon=False, ncol=len(recalls), loc="lower left", bbox_to_anchor=(0, 1))
    return ax
