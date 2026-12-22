"""Visual demo: the trained Q-learning agent vs the fixed sales script on the same leads.

    python demo.py                    # live window, press any key / wait to advance
    python demo.py --save demo/demo.mp4   # record video (needs ffmpeg)
    python demo.py --leads 5 --seed 7     # other leads

Both policies get an identical copy of each lead (same random seed), so the
difference you see comes from the decisions, not from luck at the start.
"""
import argparse, os, shutil, subprocess, tempfile
import numpy as np
import matplotlib

from leadrl.env import LeadEnv, decode, ACTIONS, INTEREST_NAMES, ANNOY_NAMES, DAYS
from leadrl.baselines import script_policy

ACOL = {0: "#d9d9d9", 1: "#9ec5f0", 2: "#257de0", 3: "#00a07f"}
OUTCOME_TXT = {"sale": "SALE  +10", "blocked": "BLOCKED  -1", "competitor": "went to a competitor",
               "timeout": "no decision after 14 days"}


def run_episode(policy, seed):
    env = LeadEnv(seed=seed)
    s = env.reset()
    hist, G, done = [], 0.0, False
    while not done:
        d, I, A = decode(s)
        a = int(policy(s))
        s2, r, done, info = env.step(a)
        G += r
        hist.append(dict(day=d, I=I, A=A, a=a, r=r, G=G, outcome=info["outcome"]))
        s = s2
    return hist


def draw(ax, title, hist, t):
    ax.clear(); ax.set_xlim(-0.6, DAYS - 0.4); ax.set_ylim(-1.8, 4.2); ax.axis("off")
    ax.text(-0.5, 4.0, title, fontsize=13, weight="bold", color="#191919")
    step = hist[min(t, len(hist) - 1)]
    ax.text(-0.5, 3.4, f"interest: {INTEREST_NAMES[step['I']]}     annoyance: {ANNOY_NAMES[step['A']]}",
            fontsize=10, color="#444444")
    for d in range(DAYS):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((d - 0.42, 1.2), 0.84, 1.3,
                     boxstyle="round,pad=0.02", fc="#f5f5f5", ec="#e0e0e0"))
        ax.text(d, 0.9, str(d), ha="center", fontsize=8, color="#888888")
    for h in hist[: t + 1]:
        ax.add_patch(matplotlib.patches.FancyBboxPatch((h["day"] - 0.42, 1.2), 0.84, 1.3,
                     boxstyle="round,pad=0.02", fc=ACOL[h["a"]], ec="white"))
        ax.text(h["day"], 1.85, ACTIONS[h["a"]][0], ha="center", va="center", fontsize=11,
                color="white" if h["a"] in (2, 3) else "#191919", weight="bold")
        ax.text(h["day"], 2.7, "▲" * (h["I"] + 1), ha="center",
                fontsize=6, color="#00a07f")
    ax.text(-0.5, 0.1, f"profit so far: {step['G']:+.1f}", fontsize=11, color="#191919")
    if t >= len(hist) - 1:
        last = hist[-1]
        col = "#00a07f" if last["outcome"] == "sale" else ("#e0533a" if last["outcome"] == "blocked" else "#666666")
        ax.text(-0.5, -1.0, f"result: {OUTCOME_TXT[last['outcome']]}", fontsize=12, weight="bold", color=col)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", type=int, default=3)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--qtable", default="results/q_tables/qlearning_seed0.npy")
    ap.add_argument("--save", default=None, help="path to .mp4 to record instead of showing")
    ap.add_argument("--delay", type=float, default=0.9)
    args = ap.parse_args()
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches as _p; matplotlib.patches = _p

    if not os.path.exists(args.qtable):
        raise SystemExit("No trained Q-table found. Run: python run_experiments.py")
    Q = np.load(args.qtable)
    rl_policy = lambda s: Q[s].argmax()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.4))
    fig.patch.set_facecolor("white")
    frames_dir = tempfile.mkdtemp() if args.save else None
    k = 0
    total = {"rl": 0.0, "script": 0.0}
    for lead in range(args.leads):
        seed = args.seed * 1000 + lead
        h_rl, h_sc = run_episode(rl_policy, seed), run_episode(script_policy, seed)
        T = max(len(h_rl), len(h_sc))
        for t in range(T + 2):
            draw(ax1, f"Lead {lead+1}/{args.leads} — Q-learning agent", h_rl, t)
            draw(ax2, "Same lead — fixed sales script (baseline)", h_sc, t)
            fig.text(0.5, 0.01, "W wait   M WhatsApp   C call   I invite to paid consultation    ▲ = lead interest",
                     ha="center", fontsize=9, color="#666666")
            if args.save:
                fig.savefig(f"{frames_dir}/f{k:04d}.png", dpi=100); k += 1
            else:
                plt.pause(args.delay)
            fig.texts.clear()
        total["rl"] += h_rl[-1]["G"]; total["script"] += h_sc[-1]["G"]
    print(f"Total profit over {args.leads} leads: Q-learning {total['rl']:+.1f} | script {total['script']:+.1f}")
    if args.save:
        if shutil.which("ffmpeg") is None:
            raise SystemExit(f"ffmpeg not found; frames are in {frames_dir}")
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(1 / args.delay),
                        "-i", f"{frames_dir}/f%04d.png", "-vf", "fps=25,format=yuv420p",
                        "-c:v", "libx264", "-preset", "veryfast", args.save], check=True)
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
