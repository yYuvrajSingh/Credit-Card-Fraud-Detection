"""Create the figures from test scores."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from src.model import ROOT, evaluate

INK, TEAL, GOLD, GRAY = "#132d47", "#007969", "#c35a18", "#485f73"


def draw(y, scores):
    folder = ROOT / "images"
    folder.mkdir(exist_ok=True)
    stats = evaluate(y, scores)
    first, second = stats.iloc[0], stats.iloc[1]
    extra = int(second.detected - first.detected)
    false = int(second.false_alerts - first.false_alerts)
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": GRAY,
                         "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 11})
    fig = plt.figure(figsize=(12, 5.1))
    fig.text(.04, .93, "CREDIT CARD FRAUD DETECTION     /     YUVRAJ SINGH",
             fontsize=11, weight="bold", color=TEAL)
    fig.text(.04, .815, f"{extra} more frauds caught, {false} more false alerts",
             fontsize=26, weight="bold")
    fig.text(.04, .735, f"Lowering the cutoff from 0.50 to 0.20 on {len(y):,} test transactions",
             fontsize=14, color=GRAY)
    for left, metric, title, total, color in [
        (.04, "detected", "Frauds detected", int(y.sum()), TEAL),
        (.54, "false_alerts", "Genuine payments flagged", int((y == 0).sum()), GOLD),
    ]:
        ax = fig.add_axes([left, .215, .42, .33])
        ax.set_title(title, loc="left", weight="bold", pad=12, fontsize=14)
        for pos, (cut, row) in enumerate(stats.iterrows()):
            value = int(row[metric])
            ax.barh(1-pos, 1, height=.45, color="#edf2f5")
            ax.barh(1-pos, value / total, height=.45, color=color)
            ax.text(-.04, 1-pos, f"{cut:.2f}", ha="right", va="center", weight="bold")
            ax.text(1.04, 1-pos, f"{value:,} / {total:,}", va="center", weight="bold")
        ax.set(xlim=(-.23, 1.52), ylim=(-.5, 1.5))
        ax.axis("off")
    fig.text(.04, .085, f"Alerts to review rose from {first.alerts:,.0f} to {second.alerts:,.0f}.  "
             f"Fraud precision fell from {first.precision:.1%} to {second.precision:.1%}.",
             fontsize=14, weight="bold")
    fig.savefig(folder / "thresholds.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    axes[0].plot([0, 1], [0, 1], "--", color=GRAY, lw=1)
    axes[0].plot(fpr, tpr, color=TEAL, lw=2)
    axes[1].axhline(y.mean(), ls="--", color=GRAY, lw=1)
    axes[1].plot(recall, precision, color=TEAL, lw=2)
    axes[0].set(xlabel="False positive rate", ylabel="Recall",
                title=f"ROC curve   ·   AUC {first.roc_auc:.4f}")
    axes[1].set(xlabel="Recall", ylabel="Precision",
                title=f"Precision vs recall   ·   Average precision {first.average_precision:.3f}")
    for ax in axes:
        ax.set(xlim=(0, 1.01), ylim=(0, 1.02))
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(folder / "curves.png", dpi=155)
    plt.close(fig)
