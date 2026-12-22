"""Build all report figures from results/ (run after run_experiments.py)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from leadrl.env import DAYS, N_INTEREST, ACTIONS, INTEREST_NAMES, ANNOY_NAMES, encode

RES, FIG = "results", "figures"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
ALGO_COLOR = {"Q-learning": BLUE, "SARSA": ORANGE}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def load():
    s = json.load(open(f"{RES}/summary.json"))
    c = json.load(open(f"{RES}/learning_curves.json"))["curves"]
    mc = json.load(open(f"{RES}/monte_carlo.json"))
    tr = np.load(f"{RES}/train_returns.npz")
    return s, c, mc, tr


def fig_learning_curves(s, curves):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, runs in curves.items():
        x = np.array([p[0] for p in runs[0]])
        Y = np.array([[p[1] for p in run] for run in runs])
        m, sd = Y.mean(0), Y.std(0, ddof=1)
        ax.fill_between(x, m - sd, m + sd, color=ALGO_COLOR[label], alpha=0.18, lw=0)
        ax.plot(x, m, color=ALGO_COLOR[label], lw=2, label=f"{label} (mean ± SD, {len(runs)} seeds)")
    ref = s["reference_exact"]
    xmax = x[-1]
    for name, style in [("Optimal (DP, knows model)", "--"), ("Hand-written heuristic", ":"),
                        ("Fixed sales script", ":")]:
        ax.axhline(ref[name], color=INK2, ls=style, lw=1.2)
        ax.text(xmax * 1.01, ref[name], f"{name.split(' (')[0]}  {ref[name]:.2f}", va="center",
                color=INK2, fontsize=8.5)
    ax.set_xlabel("Training episodes (leads)")
    ax.set_ylabel("Expected profit per lead (greedy policy)")
    ax.set_title("Learning curves: exact value of the greedy policy", loc="left", color=INK)
    ax.legend(loc="lower right")
    ax.set_xlim(0, xmax)
    fig.savefig(f"{FIG}/fig1_learning_curves.png"); plt.close(fig)


def fig_training_return(tr, window=500):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for label in ["Q-learning", "SARSA"]:
        R = tr[label]
        k = np.ones(window) / window
        sm = np.array([np.convolve(r, k, mode="valid") for r in R])
        x = np.arange(sm.shape[1]) + window
        m, sd = sm.mean(0), sm.std(0, ddof=1)
        ax.fill_between(x, m - sd, m + sd, color=ALGO_COLOR[label], alpha=0.18, lw=0)
        ax.plot(x, m, color=ALGO_COLOR[label], lw=1.6, label=label)
    ax.set_xlabel("Training episodes")
    ax.set_ylabel(f"Return during training\n({window}-episode moving average)")
    ax.set_title("Online return while exploring (ε-greedy, ε: 1.0 → 0.05)", loc="left", color=INK)
    ax.legend(loc="lower right")
    fig.savefig(f"{FIG}/fig2_training_return.png"); plt.close(fig)


ORDER = ["Optimal (DP, knows model)", "Q-learning", "SARSA", "Hand-written heuristic",
         "Fixed sales script", "Always invite", "Random"]


def fig_final(mc):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names = ORDER[::-1]
    m = [np.mean([r["mean_return"] for r in mc[n]]) for n in names]
    sd = [np.std([r["mean_return"] for r in mc[n]], ddof=1) for n in names]
    colors = [ALGO_COLOR.get(n, "#b3b3b3") for n in names]
    ax.barh(names, m, xerr=sd, color=colors, height=0.6, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    for i, (v, e) in enumerate(zip(m, sd)):
        ax.text(max(v, 0) + e + 0.06, i, f"{v:.2f}", va="center", color=INK, fontsize=9)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean profit per lead, 10,000 simulated leads per seed (± SD over 5 seeds)")
    ax.set_title("Final comparison in the simulator", loc="left", color=INK)
    fig.savefig(f"{FIG}/fig3_final_comparison.png"); plt.close(fig)


def fig_outcomes(mc):
    cats = [("sale_rate", "Sale", BLUE), ("competitor_rate", "Went to competitor", AQUA),
            ("timeout_rate", "No decision in 14 days", YELLOW), ("blocked_rate", "Blocked us", ORANGE)]
    names = ORDER[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    left = np.zeros(len(names))
    for key, lab, col in cats:
        v = np.array([np.mean([r[key] for r in mc[n]]) * 100 for n in names])
        ax.barh(names, v, left=left, color=col, height=0.6, label=lab, edgecolor="white", linewidth=1.5)
        for i, (l, w) in enumerate(zip(left, v)):
            if w >= 7:
                ax.text(l + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=8, color=INK)
        left += v
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of leads (%)")
    ax.set_title("How each policy's leads end", loc="left", color=INK)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.16), fontsize=8.5)
    fig.savefig(f"{FIG}/fig4_outcomes.png"); plt.close(fig)


def fig_policy_maps(seed=0):
    Q_opt = np.load(f"{RES}/q_tables/optimal_Q.npy")
    Q_rl = np.load(f"{RES}/q_tables/qlearning_seed{seed}.npy")
    cmap = ListedColormap(["#ededed", "#9ec5f0", BLUE, "#00a07f"])
    fig, axes = plt.subplots(3, 2, figsize=(9, 5.6), sharex=True)
    for col, (title, Q) in enumerate([("Optimal (dynamic programming)", Q_opt),
                                      (f"Learned by Q-learning (seed {seed})", Q_rl)]):
        pi = Q.argmax(1)
        for A in range(3):
            ax = axes[A, col]
            grid = np.array([[pi[encode(d, I, A)] for d in range(DAYS)] for I in range(N_INTEREST)])
            ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto", origin="lower")
            for I in range(N_INTEREST):
                for d in range(DAYS):
                    a = grid[I, d]
                    ax.text(d, I, ACTIONS[a][0], ha="center", va="center", fontsize=8,
                            color="white" if a in (2, 3) else INK)
            ax.set_yticks(range(3)); ax.set_yticklabels(INTEREST_NAMES, fontsize=8)
            ax.set_xticks(range(DAYS)); ax.set_xticklabels(range(DAYS), fontsize=7)
            ax.grid(False)
            for sp in ax.spines.values(): sp.set_visible(False)
            if col == 0:
                ax.set_ylabel(f"annoyance:\n{ANNOY_NAMES[A]}", fontsize=8.5)
            if A == 0:
                ax.set_title(title, fontsize=10, color=INK, loc="left")
        axes[2, col].set_xlabel("Day")
    fig.text(0.01, -0.02, "W = wait, M = WhatsApp message, C = call, I = invite to paid consultation",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig5_policy_maps.png"); plt.close(fig)


def fig_ablation(s):
    ab = s["ablation_exact"]
    names = list(ab)[::-1]
    m = [np.mean(ab[n]) for n in names]
    sd = [np.std(ab[n], ddof=1) for n in names]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.barh(names, m, xerr=sd, color=[BLUE if "main" in n else "#9ec5f0" for n in names], height=0.55,
            error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    for i, (v, e) in enumerate(zip(m, sd)):
        ax.text(v + e + 0.04, i, f"{v:.2f}", va="center", fontsize=9, color=INK)
    opt = s["reference_exact"]["Optimal (DP, knows model)"]
    ax.axvline(opt, color=INK2, ls="--", lw=1.2)
    ax.text(opt, len(names) - 0.4, f" optimal {opt:.2f}", color=INK2, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, opt * 1.18)
    ax.set_xlabel("Exact profit per lead of final Q-learning policy (± SD over seeds)")
    ax.set_title("Ablation: learning-rate schedule", loc="left", color=INK)
    fig.savefig(f"{FIG}/fig6_ablation_step_size.png"); plt.close(fig)


def main(results_dir="results", figures_dir="figures"):
    global RES, FIG
    RES, FIG = results_dir, figures_dir
    import os
    os.makedirs(FIG, exist_ok=True)
    s, c, mc, tr = load()
    fig_learning_curves(s, c)
    fig_training_return(tr)
    fig_final(mc)
    fig_outcomes(mc)
    fig_policy_maps()
    fig_ablation(s)
    print(f"figures written to {FIG}/")


if __name__ == "__main__":
    main()
