"""
Results analysis and plotting for the async continual FL simulation.

Generates:
  1. Global accuracy + eval loss over rounds
  2. Per-client drift magnitude over rounds (heatmap + lines)
  3. Async delay distribution per client (violin / box)
  4. Staleness vs accuracy scatter
  5. EWC effect: forgetting curve comparison
"""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from collections import defaultdict

# Colour scheme
PALETTE = [
    "#E63946", "#457B9D", "#2DC653", "#F4A261",
    "#A8DADC", "#9B5DE5", "#F15BB5", "#00BBF9",
]
BG = "#0D1117"
FG = "#E6EDF3"
GRID = "#21262D"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    BG,
    "axes.edgecolor":    GRID,
    "axes.labelcolor":   FG,
    "axes.titlecolor":   FG,
    "xtick.color":       FG,
    "ytick.color":       FG,
    "text.color":        FG,
    "grid.color":        GRID,
    "legend.facecolor":  "#161B22",
    "legend.edgecolor":  GRID,
    "font.family":       "monospace",
})


def load_results(output_dir: str):
    def _load(fname):
        path = os.path.join(output_dir, fname)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return None

    return (
        _load("round_metrics.json"),
        _load("client_histories.json"),
        _load("eval_history.json"),
        _load("config.json"),
    )


def plot_all(output_dir: str = "./results"):
    round_metrics, client_hists, eval_hist, cfg = load_results(output_dir)

    if not round_metrics and not client_hists:
        print("No results found — run simulate.py first.")
        return

    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    fig.suptitle(
        "Async Continual Federated Learning — Drift & Staleness Analysis",
        fontsize=15, fontweight="bold", color=FG, y=0.98
    )

    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        hspace=0.48, wspace=0.35,
        left=0.06, right=0.97, top=0.93, bottom=0.06,
    )

    _plot_global_accuracy(fig.add_subplot(gs[0, :2]), eval_hist, round_metrics)
    _plot_drift_heatmap(fig.add_subplot(gs[0, 2]),    client_hists)
    _plot_per_client_drift(fig.add_subplot(gs[1, :2]), client_hists)
    _plot_async_delays(fig.add_subplot(gs[1, 2]),      client_hists)
    _plot_staleness_vs_acc(fig.add_subplot(gs[2, 0]),  client_hists)
    _plot_drift_type_acc(fig.add_subplot(gs[2, 1]),    client_hists)
    _plot_round_summary(fig.add_subplot(gs[2, 2]),     round_metrics)

    out_path = os.path.join(output_dir, "fl_analysis.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"Plot saved: {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Individual panel functions
# ---------------------------------------------------------------------------

def _plot_global_accuracy(ax, eval_hist, round_metrics):
    ax.set_title("Global Accuracy & Avg Drift Over Rounds", fontsize=10, pad=8)

    if eval_hist:
        rounds = [e["round"] for e in eval_hist]
        accs   = [e["eval_acc"] for e in eval_hist]
        ax.plot(rounds, accs, color=PALETTE[0], lw=2.5, marker="o", ms=5, label="Global Acc")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy", color=PALETTE[0])

    if round_metrics:
        ax2 = ax.twinx()
        rounds2 = [r["round"] for r in round_metrics]
        drifts  = [r["avg_drift"] for r in round_metrics]
        ax2.plot(rounds2, drifts, color=PALETTE[3], lw=2, ls="--", marker="s", ms=4, label="Avg Drift")
        ax2.set_ylabel("Avg Drift Magnitude", color=PALETTE[3])
        ax2.tick_params(colors=PALETTE[3])
        ax2.set_facecolor(BG)

    ax.set_xlabel("Round")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")


def _plot_drift_heatmap(ax, client_hists):
    ax.set_title("Drift Magnitude Heatmap\n(client × round)", fontsize=10, pad=8)
    if not client_hists:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    client_ids = sorted(client_hists.keys(), key=int)
    all_rounds = sorted({e["round"] for cid in client_ids for e in client_hists[cid]})

    matrix = np.zeros((len(client_ids), len(all_rounds)))
    round_idx = {r: i for i, r in enumerate(all_rounds)}
    for ci, cid in enumerate(client_ids):
        for entry in client_hists[cid]:
            ri = round_idx.get(entry["round"])
            if ri is not None:
                matrix[ci, ri] = entry["drift_magnitude"]

    cmap = LinearSegmentedColormap.from_list("drift", ["#0D1117", "#F4A261", "#E63946"])
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(range(len(client_ids)))
    ax.set_yticklabels([f"C{c}" for c in client_ids], fontsize=7)
    ax.set_xlabel("Round")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _plot_per_client_drift(ax, client_hists):
    ax.set_title("Per-Client Drift Magnitude Over Rounds", fontsize=10, pad=8)
    if not client_hists:
        return

    for i, (cid, history) in enumerate(sorted(client_hists.items(), key=lambda x: int(x[0]))):
        rounds  = [e["round"]           for e in history]
        drifts  = [e["drift_magnitude"] for e in history]
        dtype   = history[0].get("drift_type", "?")
        dpat    = history[0].get("drift_pattern", "?")
        color   = PALETTE[int(cid) % len(PALETTE)]
        ax.plot(rounds, drifts, color=color, lw=1.8, marker=".", ms=4,
                label=f"C{cid} ({dtype}/{dpat})")

    ax.set_xlabel("Round")
    ax.set_ylabel("Drift Magnitude")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.5, ncol=2, loc="upper left")


def _plot_async_delays(ax, client_hists):
    ax.set_title("Async Update Delay Distribution\nPer Client", fontsize=10, pad=8)
    if not client_hists:
        return

    cids   = sorted(client_hists.keys(), key=int)
    data   = [[e["async_delay"] for e in client_hists[c]] for c in cids]
    colors = [PALETTE[int(c) % len(PALETTE)] for c in cids]

    bp = ax.boxplot(
        data, patch_artist=True, notch=False,
        medianprops=dict(color=FG, lw=1.5),
        whiskerprops=dict(color=GRID),
        capprops=dict(color=GRID),
        flierprops=dict(marker=".", color=GRID, ms=3),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    ax.set_xticklabels([f"C{c}" for c in cids], fontsize=8)
    ax.set_ylabel("Delay (s)")
    ax.grid(True, alpha=0.3, axis="y")


def _plot_staleness_vs_acc(ax, client_hists):
    ax.set_title("Staleness vs Train Accuracy", fontsize=10, pad=8)
    if not client_hists:
        return

    delays, accs, colors = [], [], []
    for i, (cid, history) in enumerate(client_hists.items()):
        for e in history:
            delays.append(e["async_delay"])
            accs.append(e["train_acc"])
            colors.append(PALETTE[int(cid) % len(PALETTE)])

    ax.scatter(delays, accs, c=colors, alpha=0.55, s=20, edgecolors="none")

    # Trend line
    if len(delays) > 2:
        z = np.polyfit(delays, accs, 1)
        p = np.poly1d(z)
        xs = np.linspace(min(delays), max(delays), 100)
        ax.plot(xs, p(xs), color=FG, lw=1.5, ls="--", alpha=0.7, label="Trend")
        ax.legend(fontsize=7)

    ax.set_xlabel("Async Delay (s)")
    ax.set_ylabel("Train Accuracy")
    ax.grid(True, alpha=0.3)


def _plot_drift_type_acc(ax, client_hists):
    ax.set_title("Accuracy by Drift Type\n(final 5 rounds avg)", fontsize=10, pad=8)
    if not client_hists:
        return

    type_accs = defaultdict(list)
    for cid, history in client_hists.items():
        final = [e for e in history if e["round"] >= max(e["round"] for e in history) - 4]
        dtype = history[0].get("drift_type", "unknown")
        for e in final:
            type_accs[dtype].append(e["train_acc"])

    labels = sorted(type_accs.keys())
    means  = [np.mean(type_accs[l]) for l in labels]
    stds   = [np.std(type_accs[l])  for l in labels]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]

    bars = ax.bar(labels, means, yerr=stds, color=colors, alpha=0.8,
                  error_kw=dict(ecolor=FG, lw=1.5, capsize=4))
    ax.set_ylabel("Train Accuracy")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, m + 0.02,
                f"{m:.2f}", ha="center", fontsize=8, color=FG)


def _plot_round_summary(ax, round_metrics):
    ax.set_title("Round-Level Summary\n(respondents & failures)", fontsize=10, pad=8)
    if not round_metrics:
        return

    rounds    = [r["round"]      for r in round_metrics]
    n_clients = [r["n_clients"]  for r in round_metrics]
    n_fails   = [r["n_failures"] for r in round_metrics]

    ax.bar(rounds, n_clients, color=PALETTE[1], alpha=0.8, label="Responded")
    ax.bar(rounds, n_fails,   color=PALETTE[0], alpha=0.8, label="Failures", bottom=n_clients)
    ax.set_xlabel("Round")
    ax.set_ylabel("# Clients")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")


if __name__ == "__main__":
    plot_all("./results")
