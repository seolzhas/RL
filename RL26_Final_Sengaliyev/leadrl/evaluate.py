"""Monte Carlo evaluation of a policy in the simulator (business metrics)."""
import numpy as np
from .env import LeadEnv, N_ACTIONS


def monte_carlo(policy, n_episodes=10_000, seed=0):
    """policy: callable(s)->a, or 'random'. Returns dict of business metrics."""
    env = LeadEnv(seed=seed + 50_000)
    rng = np.random.default_rng(seed + 60_000)
    returns = np.zeros(n_episodes)
    outcomes = {"sale": 0, "blocked": 0, "competitor": 0, "timeout": 0}
    contacts = np.zeros(n_episodes)
    calls = np.zeros(n_episodes)
    for i in range(n_episodes):
        s, done, G = env.reset(), False, 0.0
        while not done:
            a = int(rng.integers(N_ACTIONS)) if policy == "random" else int(policy(s))
            contacts[i] += a != 0
            calls[i] += a == 2
            s, r, done, info = env.step(a)
            G += r
        returns[i] = G
        outcomes[info["outcome"]] += 1
    res = {
        "mean_return": float(returns.mean()),
        "se_return": float(returns.std(ddof=1) / np.sqrt(n_episodes)),
        "contacts_per_lead": float(contacts.mean()),
        "calls_per_lead": float(calls.mean()),
    }
    for k, v in outcomes.items():
        res[f"{k}_rate"] = v / n_episodes
    return res
