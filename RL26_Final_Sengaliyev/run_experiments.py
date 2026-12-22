"""Main experiment: Q-learning vs SARSA vs baselines on the lead follow-up MDP.

    python run_experiments.py            # full run: 5 seeds, 30,000 episodes (~1-2 min)
    python run_experiments.py --quick    # smoke test: 3 seeds, 3,000 episodes

Writes results/*.json, results/*.csv, results/q_tables/*.npy and figures/*.png.
"""
import argparse, json, csv, os, time
import numpy as np

from leadrl.env import LeadEnv
from leadrl.agents import train
from leadrl.dp import value_iteration, policy_value
from leadrl.baselines import BASELINES
from leadrl.evaluate import monte_carlo

ALGOS = {"Q-learning": "qlearning", "SARSA": "sarsa"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=30_000)
    ap.add_argument("--omega", type=float, default=0.8)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--mc-episodes", type=int, default=10_000)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:   # smoke test writes to separate folders so it never overwrites the real results
        args.seeds, args.episodes, args.mc_episodes, args.eval_every = 3, 3000, 2000, 300
    RES = "results_quick" if args.quick else "results"
    FIG = "figures_quick" if args.quick else "figures"

    os.makedirs(f"{RES}/q_tables", exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    seeds = list(range(args.seeds))

    # ---------- reference points (analysis only) ----------
    _, Q_opt = value_iteration()
    pi_opt = Q_opt.argmax(axis=1)
    np.save(f"{RES}/q_tables/optimal_Q.npy", Q_opt)
    ref = {"Optimal (DP, knows model)": policy_value(pi_opt)}
    for name, fn in BASELINES.items():
        ref[name] = policy_value(fn)
    print("Exact expected profit per lead:")
    for k, v in ref.items():
        print(f"  {k:28s} {v:6.3f}")

    # ---------- main experiment ----------
    curves, train_returns, final_exact, agreement, policies = {}, {}, {}, {}, {}
    for label, algo in ALGOS.items():
        curves[label], train_returns[label], final_exact[label], agreement[label] = [], [], [], []
        policies[label] = []
        for seed in seeds:
            env = LeadEnv(seed=seed)
            Q, R, curve = train(env, algo, args.episodes, omega=args.omega, seed=seed,
                                eval_fn=policy_value, eval_every=args.eval_every)
            pi = Q.argmax(axis=1)
            np.save(f"{RES}/q_tables/{algo}_seed{seed}.npy", Q)
            curves[label].append(curve)
            train_returns[label].append(R.tolist())
            final_exact[label].append(policy_value(pi))
            # agreement on states that matter: reachable states, weighted equally
            agreement[label].append(float((pi == pi_opt).mean()))
            policies[label].append(pi.tolist())
            print(f"{label:10s} seed {seed}: exact profit {final_exact[label][-1]:.3f}"
                  f"  | agrees with optimal on {agreement[label][-1]*100:.0f}% of states")

    # ---------- Monte Carlo business metrics, same 5 seeds ----------
    mc = {}
    for label in ALGOS:
        mc[label] = [monte_carlo(lambda s, p=np.array(policies[label][i]): p[s],
                                 args.mc_episodes, seed=sd) for i, sd in enumerate(seeds)]
    mc["Optimal (DP, knows model)"] = [monte_carlo(lambda s: pi_opt[s], args.mc_episodes, seed=sd) for sd in seeds]
    for name, fn in BASELINES.items():
        mc[name] = [monte_carlo(fn, args.mc_episodes, seed=sd) for sd in seeds]
    mc["Random"] = [monte_carlo("random", args.mc_episodes, seed=sd) for sd in seeds]

    # ---------- ablation: step-size choice for Q-learning ----------
    ablation = {}
    settings = [("constant a=0.05", dict(alpha=0.05)), ("constant a=0.1", dict(alpha=0.1)),
                ("1/N^0.6", dict(omega=0.6)), ("1/N^0.8 (main)", dict(omega=0.8))]
    for name, kw in settings:
        vals = []
        for seed in seeds:
            Q, _, _ = train(LeadEnv(seed=seed), "qlearning", args.episodes, seed=seed, **kw)
            vals.append(policy_value(Q.argmax(axis=1)))
        ablation[name] = vals
        print(f"ablation {name:16s} {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}")

    # ---------- save ----------
    summary = {"config": vars(args), "seeds": seeds, "reference_exact": ref,
               "final_exact": final_exact, "agreement_with_optimal": agreement,
               "ablation_exact": ablation, "runtime_sec": round(time.time() - t0, 1)}
    json.dump(summary, open(f"{RES}/summary.json", "w"), indent=2)
    json.dump({"curves": curves}, open(f"{RES}/learning_curves.json", "w"))
    np.savez_compressed(f"{RES}/train_returns.npz", **{k: np.array(v) for k, v in train_returns.items()})
    json.dump(mc, open(f"{RES}/monte_carlo.json", "w"), indent=2)

    keys = ["mean_return", "sale_rate", "blocked_rate", "competitor_rate", "timeout_rate",
            "contacts_per_lead", "calls_per_lead"]
    with open(f"{RES}/results_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "exact_expected_profit"] + [f"{k}_mean" for k in keys] + [f"{k}_std" for k in keys])
        for name, runs in mc.items():
            exact = (np.mean(final_exact[name]) if name in final_exact else ref.get(name, float("nan")))
            row = [name, round(float(exact), 4)]
            row += [round(float(np.mean([r[k] for r in runs])), 4) for k in keys]
            row += [round(float(np.std([r[k] for r in runs], ddof=1)), 4) for k in keys]
            w.writerow(row)
    print(f"done in {time.time()-t0:.0f}s -> {RES}/")

    import make_figures
    make_figures.main(RES, FIG)


if __name__ == "__main__":
    main()
