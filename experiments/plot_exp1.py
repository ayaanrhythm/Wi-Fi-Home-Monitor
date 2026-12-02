"""Charts for experiment 1, drawn from the CSVs in results/exp1/.

Run after exp1_many_days.py:
    python experiments/plot_exp1.py

Writes results/exp1/fig1_fall_threshold.png ... fig4_steps_per_day.png and
overview.png (all four on one page).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "exp1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#999999",
    "axes.labelcolor": "#191919",
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#bdbdbd", "#191919", "#666666"
SAFE = "#e8f1fc"


def fall_threshold(ax_top, ax_bot, sweep, current=0.5):
    """Catch rate and false alerts share the x axis but each keeps its own y axis."""
    t = sweep["threshold"]
    safe = sweep[(sweep["fall_caught"] >= sweep["fall_caught"].max())
                 & (sweep["false_falls_confident"] == 0)]["threshold"]
    for ax in (ax_top, ax_bot):
        ax.axvspan(safe.min(), safe.max(), color=SAFE, zorder=0)
        ax.axvline(current, color=MUTED, ls="--", lw=1)
    ax_top.plot(t, sweep["fall_caught"] * 100, color=BLUE, lw=2, marker="o", ms=4)
    ax_top.set_ylim(0, 105)
    ax_top.set_ylabel("Real fall caught (%)")
    ax_top.set_title("Fall threshold 0.40–0.50: best catch, no false alarms")
    ax_top.annotate(f"Safe zone {safe.min():.2f}–{safe.max():.2f}", xy=(safe.min() - 0.015, 40),
                    ha="right", color=BLUE, fontsize=10)
    ax_top.annotate(f"Current default {current}", xy=(current, 8), xytext=(current + 0.03, 8),
                    color=MUTED, fontsize=10)
    ax_top.tick_params(labelbottom=False)
    ax_bot.plot(t, sweep["false_falls_confident"], color=ORANGE, lw=2, marker="o", ms=4)
    ax_bot.set_ylim(0, max(0.3, sweep["false_falls_confident"].max() * 1.2))
    ax_bot.set_ylabel("False red alerts / day")
    ax_bot.set_xlabel("Fall alert min confidence (fall_conf)")


def mistakes(ax, conf, n=8):
    top = conf.head(n).iloc[::-1]
    labels = [f"{a} → {b}" for a, b in zip(top["true"], top["predicted"])]
    colors = [ORANGE if p == "Fall" else BLUE for p in top["predicted"]]
    ax.barh(labels, top["per_day"], color=colors, height=0.55)
    for y, v in enumerate(top["per_day"]):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", color=INK, fontsize=10)
    ax.set_xlabel("Times per day (true → predicted)")
    ax.set_title("Top mistakes: Sit down read as Stand up or Fall")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, top["per_day"].max() * 1.18)


def step_accuracy(ax, steps):
    hours = steps["clock"].map(lambda c: int(c[:2]) + int(c[3:]) / 60)
    ax.axvspan(13 + 10 / 60, 16 + 20 / 60, color="#f2f2f2", zorder=0)
    ax.text(14.75, 0.715, "Quiet period\n13:10–16:20", ha="center", color=MUTED, fontsize=9)
    weak = steps["accuracy"] < 0.9
    ax.scatter(hours[~weak], steps["accuracy"][~weak],
               s=36, color=GRAY, zorder=3, edgecolor="white", linewidth=1)
    ax.scatter(hours[weak], steps["accuracy"][weak], s=48, color=BLUE, zorder=4,
               edgecolor="white", linewidth=1)
    fall = steps["true"] == "Fall"
    ax.scatter(hours[fall], steps["accuracy"][fall], s=80, color=ORANGE, zorder=5,
               edgecolor="white", linewidth=1.5)
    ax.annotate(f"19:30 Fall {steps['accuracy'][fall].iloc[0]:.0%}",
                xy=(hours[fall].iloc[0], steps["accuracy"][fall].iloc[0]),
                xytext=(0, -18), textcoords="offset points", ha="center", color=INK, fontsize=10)
    for h, a, name in zip(hours[weak], steps["accuracy"][weak], steps["true"][weak]):
        ax.annotate(name, xy=(h, a), xytext=(0, -14), textcoords="offset points",
                    ha="center", color=MUTED, fontsize=9)
    ax.set_xlim(6.5, 22.5)
    ax.set_xticks(range(7, 23, 3), [f"{h:02d}:00" for h in range(7, 23, 3)])
    ax.set_ylim(0.7, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Step accuracy")
    ax.set_title("Per-step accuracy: Sit down weakest (~80%)")


def steps_per_day(ax, days, n_steps):
    counts = days["correct_steps"].value_counts().sort_index()
    counts = counts.reindex(range(counts.index.min(), n_steps + 1), fill_value=0)
    colors = [BLUE if k == n_steps else GRAY for k in counts.index]
    ax.bar(counts.index, counts.values, color=colors, width=0.7)
    total = counts.sum()
    for k, v in counts.items():
        ax.text(k, v + total * 0.006, (f"{v / total:.1%}" if v / total < 0.01 else f"{v / total:.0%}"), ha="center", color=INK, fontsize=9)
    ax.set_xticks(counts.index)
    ax.set_xlabel(f"Correct steps out of {n_steps} in a day")
    ax.set_ylabel(f"Days (of {total})")
    ax.set_title(f"Only {counts[n_steps] / total:.0%} of days fully correct")
    ax.grid(axis="x", visible=False)


def main():
    sweep = pd.read_csv(OUT / "threshold_sweep.csv")
    conf = pd.read_csv(OUT / "confusions.csv")
    steps = pd.read_csv(OUT / "per_step.csv")
    days = pd.read_csv(OUT / "days.csv")
    summary = json.loads((OUT / "summary.json").read_text())
    n_steps, cur = summary["steps_per_day"], summary["threshold"]

    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, height_ratios=[3, 2])
    fall_threshold(a, b, sweep, cur)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_fall_threshold.png", dpi=160)

    for name, fn, args in [("fig2_mistakes", mistakes, (conf,)),
                           ("fig3_step_accuracy", step_accuracy, (steps,)),
                           ("fig4_steps_per_day", steps_per_day, (days, n_steps))]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        fn(ax, *args)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=160)

    fig = plt.figure(figsize=(15, 10))
    grid = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.45)
    left = grid[0, 0].subgridspec(2, 1, height_ratios=[3, 2], hspace=0.08)
    fall_threshold(fig.add_subplot(left[0]), fig.add_subplot(left[1]), sweep, cur)
    mistakes(fig.add_subplot(grid[0, 1]), conf)
    step_accuracy(fig.add_subplot(grid[1, 0]), steps)
    steps_per_day(fig.add_subplot(grid[1, 1]), days, n_steps)
    fig.suptitle(f"Experiment 1: alerts over {summary['days']} simulated days (fall caught "
                 f"{summary['fall_caught_rate']:.1%}, false red alerts {summary['false_confident_falls_per_day']:g}/day)",
                 x=0.06, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.06, 0.935, "UT-HAR test windows replayed on the simulate_day.py routine. Test and train windows overlap, so numbers are optimistic.",
             color=MUTED, fontsize=11)
    fig.savefig(OUT / "overview.png", dpi=130, bbox_inches="tight")
    plt.close("all")
    print(f"Wrote charts to {OUT}")


if __name__ == "__main__":
    main()
