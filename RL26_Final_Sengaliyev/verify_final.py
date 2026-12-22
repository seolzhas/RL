"""Checks added after the Endterm (for the Final defense).

1. 10 seeds instead of 5 - are the results stable?
2. Robustness: what if the market changes (competitors twice as aggressive)?
   Compare the old trained policy, a retrained policy and the heuristic.
3. Failure cases: sale rate by the lead's starting interest.

    python verify_final.py      # ~2 min, writes results/final_checks.json
"""
import json
import numpy as np
import leadrl.env as E
import leadrl.dp as DP
from leadrl.env import LeadEnv
from leadrl.agents import train
from leadrl.dp import policy_value, value_iteration
from leadrl.baselines import heuristic_policy, script_policy

out = {}

# 1. ten seeds
vals = {"Q-learning": [], "SARSA": []}
for algo, key in [("qlearning", "Q-learning"), ("sarsa", "SARSA")]:
    for seed in range(10):
        Q, _, _ = train(LeadEnv(seed), algo, 30_000, omega=0.8, seed=seed)
        vals[key].append(policy_value(Q.argmax(1)))
out["ten_seeds"] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                        "min": float(min(v)), "max": float(max(v))} for k, v in vals.items()}
print("10 seeds:", out["ten_seeds"])

# trained policies from the main experiment
pis = [np.load(f"results/q_tables/qlearning_seed{s}.npy").argmax(1) for s in range(5)]

# 3. failure cases: exact value and sale rate by starting interest (normal market)
def by_start(policy_fn, n=20000, seed=0):
    env = LeadEnv(seed + 777)
    res = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    for _ in range(n):
        s = env.reset(); I0 = E.decode(s)[1]; done = False
        while not done:
            s, r, done, info = env.step(int(policy_fn(s)))
        res[I0][0] += info["outcome"] == "sale"; res[I0][1] += 1
    return {E.INTEREST_NAMES[k]: v[0] / v[1] for k, v in res.items()}
out["sale_rate_by_start"] = {
    "Q-learning (seed 0)": by_start(lambda s: pis[0][s]),
    "Hand-written heuristic": by_start(heuristic_policy),
    "Fixed sales script": by_start(script_policy),
}
print("by start:", out["sale_rate_by_start"])

# 2. robustness: competitors twice as aggressive
orig = list(E.P_CHURN)
E.P_CHURN[:] = [min(1, 2 * p) for p in orig]
DP._MODEL = None
_, Qopt = value_iteration()
rob = {"Optimal for new market": policy_value(Qopt.argmax(1)),
       "Old Q-learning policy (not retrained)": [policy_value(p) for p in pis],
       "Hand-written heuristic": policy_value(heuristic_policy),
       "Fixed sales script": policy_value(script_policy)}
re = []
for seed in range(5):
    Q, _, _ = train(LeadEnv(seed), "qlearning", 30_000, omega=0.8, seed=seed)
    re.append(policy_value(Q.argmax(1)))
rob["Q-learning retrained on new market"] = re
out["robustness_churn_x2"] = rob
E.P_CHURN[:] = orig
DP._MODEL = None
print("robustness:", {k: (np.mean(v), np.std(v, ddof=1)) if isinstance(v, list) else v for k, v in rob.items()})

json.dump(out, open("results/final_checks.json", "w"), indent=2)
