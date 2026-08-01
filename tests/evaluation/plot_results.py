"""
plot_results.py
────────────────────────────────────────────────────────────────
Generates all dissertation-quality graphs from evaluation results.

Graphs produced:
  01 — MAE and RMSE vs training size
  02 — R² score vs training size
  03 — Accuracy bands vs training size
  04 — Pearson and Spearman correlation vs training size
  05 — All metrics combined (2×2 grid)
  06 — Human vs System scatter plot
  07 — Human vs System line graph (sorted)
  08 — Score difference distribution histogram
  09 — Bland-Altman agreement plot
  10 — Confusion matrix heatmap
  11 — Error analysis (over/under marking)
  12 — Per-round metrics table

Usage:
    python tests/evaluation/plot_results.py
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────
OUT_DIR      = Path("outputs/evaluation")
RESULTS_FILE = OUT_DIR / "incremental_results.json"
COMPARE_FILE = OUT_DIR / "human_vs_system.json"
PLOT_DIR     = OUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────
NAVY   = "#0f1e35"
BLUE   = "#3b82f6"
AMBER  = "#f5a623"
GREEN  = "#22c55e"
RED    = "#ef4444"
PURPLE = "#a855f7"
TEAL   = "#14b8a6"
WHITE  = "#e8f0f8"
GRAY   = "#64748b"

QUALITY_LABELS = ["NO_RESPONSE", "VERY_LIMITED", "BASIC", "GOOD", "EXCELLENT"]
QUALITY_COLORS = [GRAY, RED, AMBER, BLUE, GREEN]

plt.rcParams.update({
    "figure.facecolor":  NAVY,
    "axes.facecolor":    "#162840",
    "axes.edgecolor":    "#2d4a6b",
    "axes.labelcolor":   WHITE,
    "axes.titlecolor":   WHITE,
    "xtick.color":       "#8fadc8",
    "ytick.color":       "#8fadc8",
    "text.color":        WHITE,
    "grid.color":        "#1e3a52",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "legend.facecolor":  "#162840",
    "legend.edgecolor":  "#2d4a6b",
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
})


def save(fig, name):
    path = PLOT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=NAVY)
    plt.close(fig)
    print(f"  Saved: {path.name}")


def annotate_points(ax, xs, ys, color, offset=(0, 9)):
    for x, y in zip(xs, ys):
        ax.annotate(
            f"{y:.3f}", (x, y),
            textcoords="offset points",
            xytext=offset,
            ha="center", fontsize=8, color=color,
        )


# ── Graph 1 — MAE and RMSE ────────────────────────────────────

def plot_mae_rmse(data):
    sizes = [d["train_size"] for d in data]
    mae   = [d["mae"]        for d in data]
    rmse  = [d["rmse"]       for d in data]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sizes, mae,  "o-", color=AMBER, lw=2.5, ms=8, label="MAE",  zorder=3)
    ax.plot(sizes, rmse, "s-", color=RED,   lw=2.5, ms=8, label="RMSE", zorder=3)
    annotate_points(ax, sizes, mae,  AMBER, (0, 10))
    annotate_points(ax, sizes, rmse, RED,   (0, -16))
    ax.fill_between(sizes, mae, rmse, alpha=0.07, color=RED)
    ax.set_xlabel("Number of Training Records")
    ax.set_ylabel("Error (marks)")
    ax.set_title("Error Reduction — MAE and RMSE vs Training Size")
    ax.set_xticks(sizes)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    save(fig, "01_mae_rmse_vs_training_size")


# ── Graph 2 — R² ──────────────────────────────────────────────

def plot_r2(data):
    sizes = [d["train_size"] for d in data]
    r2    = [d["r2"]         for d in data]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sizes, r2, "D-", color=GREEN, lw=2.5, ms=8, label="R² Score", zorder=3)
    ax.fill_between(sizes, 0, r2, alpha=0.10, color=GREEN)
    ax.axhline(1.0, color=WHITE, lw=0.8, ls="--", alpha=0.3, label="Perfect R²=1.0")
    annotate_points(ax, sizes, r2, GREEN)
    ax.set_xlabel("Number of Training Records")
    ax.set_ylabel("R² Score")
    ax.set_title("R² Score vs Training Size — Human-AI Alignment")
    ax.set_xticks(sizes)
    ax.set_ylim(-0.1, 1.15)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    save(fig, "02_r2_vs_training_size")


# ── Graph 3 — Accuracy bands ──────────────────────────────────

def plot_accuracy(data):
    sizes = [d["train_size"]            for d in data]
    a05   = [d["accuracy_within_0.5"]*100 for d in data]
    a10   = [d["accuracy_within_1.0"]*100 for d in data]
    a15   = [d["accuracy_within_1.5"]*100 for d in data]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sizes, a05, "o-", color=GREEN,  lw=2.5, ms=8, label="Within ±0.5 marks")
    ax.plot(sizes, a10, "s-", color=BLUE,   lw=2.5, ms=8, label="Within ±1.0 marks")
    ax.plot(sizes, a15, "^-", color=PURPLE, lw=2.5, ms=8, label="Within ±1.5 marks")
    ax.set_xlabel("Number of Training Records")
    ax.set_ylabel("Percentage of Predictions (%)")
    ax.set_title("Prediction Accuracy Bands vs Training Size")
    ax.set_xticks(sizes)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    save(fig, "03_accuracy_bands_vs_training_size")


# ── Graph 4 — Correlation ─────────────────────────────────────

def plot_correlation(data):
    sizes    = [d["train_size"]  for d in data]
    pearson  = [d["pearson_r"]   for d in data]
    spearman = [d["spearman_r"]  for d in data]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sizes, pearson,  "o-", color=AMBER, lw=2.5, ms=8,
            label="Pearson r (linear agreement)")
    ax.plot(sizes, spearman, "s-", color=TEAL,  lw=2.5, ms=8,
            label="Spearman ρ (rank agreement)")
    ax.axhline(1.0, color=WHITE, lw=0.8, ls="--", alpha=0.3)
    annotate_points(ax, sizes, pearson,  AMBER)
    annotate_points(ax, sizes, spearman, TEAL, (0, -16))
    ax.set_xlabel("Number of Training Records")
    ax.set_ylabel("Correlation Coefficient")
    ax.set_title("Human-AI Score Correlation vs Training Size")
    ax.set_xticks(sizes)
    ax.set_ylim(-0.1, 1.15)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    save(fig, "04_correlation_vs_training_size")


# ── Graph 5 — All metrics combined ───────────────────────────

def plot_all_combined(data):
    sizes = [d["train_size"]              for d in data]
    mae   = [d["mae"]                     for d in data]
    rmse  = [d["rmse"]                    for d in data]
    r2    = [d["r2"]                      for d in data]
    a05   = [d["accuracy_within_0.5"]*100 for d in data]
    a10   = [d["accuracy_within_1.0"]*100 for d in data]
    pr    = [d["pearson_r"]               for d in data]
    qacc  = [d["quality_accuracy"]*100    for d in data]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "Learning Curve — Complete Evaluation Metrics",
        fontsize=15, fontweight="bold", y=1.01
    )

    # Top-left: Error metrics
    axes[0,0].plot(sizes, mae,  "o-", color=AMBER, lw=2.5, ms=7, label="MAE")
    axes[0,0].plot(sizes, rmse, "s-", color=RED,   lw=2.5, ms=7, label="RMSE")
    axes[0,0].set_title("Error Metrics (Lower = Better)")
    axes[0,0].set_ylabel("Error (marks)")
    axes[0,0].legend(); axes[0,0].grid(True); axes[0,0].set_xticks(sizes)

    # Top-right: R² and Pearson
    axes[0,1].plot(sizes, r2, "D-", color=GREEN, lw=2.5, ms=7, label="R²")
    axes[0,1].plot(sizes, pr, "^-", color=TEAL,  lw=2.5, ms=7, label="Pearson r")
    axes[0,1].fill_between(sizes, 0, r2, alpha=0.08, color=GREEN)
    axes[0,1].set_title("Model Fit (Higher = Better)")
    axes[0,1].set_ylabel("Score")
    axes[0,1].set_ylim(-0.1, 1.15)
    axes[0,1].legend(); axes[0,1].grid(True); axes[0,1].set_xticks(sizes)

    # Bottom-left: Accuracy bands
    axes[1,0].plot(sizes, a05, "o-", color=GREEN,  lw=2.5, ms=7,
                   label="Within ±0.5")
    axes[1,0].plot(sizes, a10, "s-", color=BLUE,   lw=2.5, ms=7,
                   label="Within ±1.0")
    axes[1,0].set_title("Accuracy Bands (%)")
    axes[1,0].set_ylabel("Accuracy (%)")
    axes[1,0].set_ylim(0, 105)
    axes[1,0].legend(); axes[1,0].grid(True); axes[1,0].set_xticks(sizes)

    # Bottom-right: Quality accuracy
    axes[1,1].plot(sizes, qacc, "^-", color=PURPLE, lw=2.5, ms=7,
                   label="Quality Label Accuracy")
    axes[1,1].fill_between(sizes, 0, qacc, alpha=0.08, color=PURPLE)
    axes[1,1].set_title("Quality Classification Accuracy (%)")
    axes[1,1].set_ylabel("Accuracy (%)")
    axes[1,1].set_ylim(0, 105)
    axes[1,1].legend(); axes[1,1].grid(True); axes[1,1].set_xticks(sizes)

    for ax in axes.flat:
        ax.set_xlabel("Training Size (records)")
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(30)

    fig.tight_layout()
    save(fig, "05_all_metrics_combined")


# ── Graph 6 — Scatter: Human vs System ───────────────────────

def plot_scatter(compare):
    human  = np.array([d["human_score"]  for d in compare])
    system = np.array([d["system_score"] for d in compare])

    mn = min(human.min(), system.min()) - 0.5
    mx = max(human.max(), system.max()) + 0.5
    m, b = np.polyfit(human, system, 1)
    r2   = np.corrcoef(human, system)[0,1] ** 2

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(human, system, color=BLUE, alpha=0.6, s=55,
               zorder=3, label="Test answers")
    ax.plot([mn, mx], [mn, mx], "--", color=AMBER, lw=2,
            label="Perfect agreement (y=x)")
    ax.fill_between([mn, mx], [mn-1, mx-1], [mn+1, mx+1],
                    alpha=0.07, color=GREEN, label="±1 mark tolerance band")
    ax.plot([mn, mx], [m*mn+b, m*mx+b], "-", color=RED, lw=1.8,
            label=f"Trend line (R²={r2:.3f})")

    ax.set_xlabel("Human Assigned Score")
    ax.set_ylabel("AI Predicted Score")
    ax.set_title("Human Score vs AI Predicted Score\n(Final Model — 800 Training Records)")
    ax.legend(loc="upper left")
    ax.grid(True)
    ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "06_scatter_human_vs_ai")


# ── Graph 7 — Line: Human vs System sorted ───────────────────

def plot_line_comparison(compare):
    human  = np.array([d["human_score"]  for d in compare])
    system = np.array([d["system_score"] for d in compare])

    idx      = np.argsort(human)
    h_sorted = human[idx]
    s_sorted = system[idx]
    x        = np.arange(len(h_sorted))

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, h_sorted, "o-", color=GREEN, lw=1.8, ms=5,
            alpha=0.9, label="Human Score")
    ax.plot(x, s_sorted, "s-", color=AMBER, lw=1.8, ms=5,
            alpha=0.9, label="AI Predicted Score")
    ax.fill_between(x, h_sorted, s_sorted,
                    alpha=0.12, color=RED, label="Score Difference")

    ax.set_xlabel("Test Answers (sorted by human score)")
    ax.set_ylabel("Score")
    ax.set_title("Human Score vs AI Predicted Score — Sequential Comparison")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    save(fig, "07_line_human_vs_ai_sorted")


# ── Graph 8 — Error distribution histogram ───────────────────

def plot_error_distribution(compare):
    diff = np.array([d["difference"] for d in compare])

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.arange(-3.25, 3.5, 0.25)
    ax.hist(diff, bins=bins, color=BLUE, alpha=0.75,
            edgecolor=NAVY, lw=0.8, zorder=3)
    ax.axvline(0,           color=GREEN, lw=2,   ls="--",
               label="Zero error")
    ax.axvline(diff.mean(), color=AMBER, lw=2,   ls="--",
               label=f"Mean error = {diff.mean():.3f}")
    ax.axvline( 0.5, color=WHITE, lw=1.2, ls=":", alpha=0.6)
    ax.axvline(-0.5, color=WHITE, lw=1.2, ls=":", alpha=0.6,
               label="±0.5 mark boundary")

    within_05 = np.mean(np.abs(diff) <= 0.5) * 100
    ax.text(0.98, 0.95, f"{within_05:.1f}% within ±0.5 marks",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=11, color=GREEN,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=NAVY,
                      edgecolor=GREEN, alpha=0.8))

    ax.set_xlabel("AI Score − Human Score")
    ax.set_ylabel("Number of Test Answers")
    ax.set_title("Prediction Error Distribution (AI − Human)")
    ax.legend()
    ax.grid(True, axis="y")
    fig.tight_layout()
    save(fig, "08_error_distribution")


# ── Graph 9 — Bland-Altman ────────────────────────────────────

def plot_bland_altman(compare):
    human  = np.array([d["human_score"]  for d in compare])
    system = np.array([d["system_score"] for d in compare])
    diff   = system - human
    means  = (human + system) / 2

    md  = diff.mean()
    sd  = diff.std()
    loa_upper = md + 1.96 * sd
    loa_lower = md - 1.96 * sd

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(means, diff, color=BLUE, alpha=0.6, s=55, zorder=3)
    ax.axhline(md,        color=AMBER, lw=2,   label=f"Mean diff = {md:.3f}")
    ax.axhline(loa_upper, color=RED,   lw=1.5, ls="--",
               label=f"+1.96 SD = {loa_upper:.3f}")
    ax.axhline(loa_lower, color=RED,   lw=1.5, ls="--",
               label=f"−1.96 SD = {loa_lower:.3f}")
    ax.axhline(0, color=WHITE, lw=0.8, ls=":", alpha=0.4)
    ax.fill_between(
        [means.min()-0.2, means.max()+0.2],
        loa_lower, loa_upper, alpha=0.05, color=RED
    )
    ax.set_xlabel("Mean of Human and AI Score")
    ax.set_ylabel("Difference (AI − Human)")
    ax.set_title("Bland-Altman Agreement Plot\n(Human vs AI Scoring)")
    ax.legend(loc="upper right")
    ax.grid(True)
    fig.tight_layout()
    save(fig, "09_bland_altman")


# ── Graph 10 — Confusion matrix ───────────────────────────────

def plot_confusion_matrix(compare):
    from sklearn.metrics import confusion_matrix

    tq = [d["true_quality"] for d in compare]
    pq = [d["pred_quality"] for d in compare]
    labels = [l for l in QUALITY_LABELS if l in tq or l in pq]

    cm      = confusion_matrix(tq, pq, labels=labels)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)

    short = [l.replace("_", "\n") for l in labels]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(short, fontsize=9)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(short, fontsize=9)
    ax.set_xlabel("Predicted Quality Label")
    ax.set_ylabel("True Quality Label")
    ax.set_title("Confusion Matrix — Quality Label Classification")

    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cm[i,j]; pv = cm_norm[i,j]
            c = "white" if pv > 0.5 else WHITE
            ax.text(j, i, f"{v}\n({pv:.0%})",
                    ha="center", va="center", fontsize=8.5,
                    color=c, fontweight="bold" if i==j else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Proportion", color=WHITE)
    fig.tight_layout()
    save(fig, "10_confusion_matrix")


# ── Graph 11 — Error analysis bar chart ───────────────────────

def plot_error_analysis(data):
    sizes     = [d["train_size"]      for d in data]
    over      = [d["overmark_count"]  for d in data]
    under     = [d["undermark_count"] for d in data]
    exact     = [d["exact_count"]     for d in data]
    large_err = [d["large_error_count"] for d in data]

    x = np.arange(len(sizes))
    w = 0.2

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - 1.5*w, over,      w, color=RED,    alpha=0.85, label="Over-marking  (>1 mark)")
    ax.bar(x - 0.5*w, under,     w, color=AMBER,  alpha=0.85, label="Under-marking (<-1 mark)")
    ax.bar(x + 0.5*w, exact,     w, color=GREEN,  alpha=0.85, label="Near-exact    (≤0.25 marks)")
    ax.bar(x + 1.5*w, large_err, w, color=PURPLE, alpha=0.85, label="Large error   (>2 marks)")

    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Training Size (records)")
    ax.set_ylabel("Number of Test Answers")
    ax.set_title("Error Analysis — Marking Behaviour per Training Round")
    ax.legend()
    ax.grid(True, axis="y")
    fig.tight_layout()
    save(fig, "11_error_analysis")


# ── Graph 12 — Summary metrics table ─────────────────────────

def plot_metrics_table(data):
    rows = []
    for d in data:
        rows.append([
            str(d["train_size"]),
            f"{d['mae']:.4f}",
            f"{d['mse']:.4f}",
            f"{d['rmse']:.4f}",
            f"{d['r2']:.4f}",
            f"{d['pearson_r']:.4f}",
            f"{d['accuracy_within_0.5']:.2%}",
            f"{d['quality_accuracy']:.2%}",
        ])

    cols = ["Train\nSize", "MAE", "MSE", "RMSE", "R²",
            "Pearson\nr", "Acc\n±0.5", "Q-Acc"]

    fig, ax = plt.subplots(figsize=(14, 0.5 + 0.55 * len(rows)))
    ax.axis("off")

    tbl = ax.table(
        cellText=rows,
        colLabels=cols,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_facecolor(NAVY if row == 0 else ("#162840" if row % 2 else "#1e3a52"))
        cell.set_text_props(color=AMBER if row == 0 else WHITE)
        cell.set_edgecolor("#2d4a6b")

    ax.set_title("Incremental Training — Evaluation Metrics Summary",
                 fontsize=13, fontweight="bold", pad=20, color=WHITE)
    fig.tight_layout()
    save(fig, "12_metrics_summary_table")


# ── Main ──────────────────────────────────────────────────────

def main():
    print("\n" + "="*55)
    print("  Generating evaluation graphs...")
    print("="*55)

    if not RESULTS_FILE.exists():
        print(f"ERROR: {RESULTS_FILE} not found.")
        print("Run incremental_training_pipeline.py first.")
        return

    with open(RESULTS_FILE) as f:
        data = json.load(f)
    with open(COMPARE_FILE) as f:
        compare = json.load(f)

    print(f"\nLoaded {len(data)} training rounds, {len(compare)} test comparisons")
    print("\nGenerating graphs:")

    plot_mae_rmse(data)
    plot_r2(data)
    plot_accuracy(data)
    plot_correlation(data)
    plot_all_combined(data)
    plot_scatter(compare)
    plot_line_comparison(compare)
    plot_error_distribution(compare)
    plot_bland_altman(compare)
    plot_confusion_matrix(compare)
    plot_error_analysis(data)
    plot_metrics_table(data)

    print(f"\n✅ All 12 graphs saved to: {PLOT_DIR.resolve()}")


if __name__ == "__main__":
    main()