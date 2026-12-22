"""Tabular Q-learning and SARSA with epsilon-greedy exploration."""
import numpy as np
from .env import N_STATES, N_ACTIONS


def epsilon_schedule(ep, n_episodes, eps_start=1.0, eps_end=0.05, frac=0.7):
    """Linear decay from eps_start to eps_end over the first `frac` of training."""
    t = min(1.0, ep / (frac * n_episodes))
    return eps_start + t * (eps_end - eps_start)


def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(N_ACTIONS))
    q = Q[s]
    best = np.flatnonzero(q == q.max())          # random tie-break
    return int(best[rng.integers(len(best))])


def train(env, algo, n_episodes, alpha=None, omega=0.6, gamma=1.0, seed=0,
          eval_fn=None, eval_every=500):
    """Train 'qlearning' or 'sarsa'. Returns Q, per-episode returns, eval curve.

    Step size: constant `alpha` if given, otherwise the visit-count schedule
    alpha(s,a) = 1 / (1 + N(s,a))**omega  (satisfies the Robbins-Monro
    conditions for 0.5 < omega <= 1 and averages out the noisy +10 sale reward).
    """
    rng = np.random.default_rng(seed + 10_000)
    Q = np.zeros((N_STATES, N_ACTIONS))
    N = np.zeros((N_STATES, N_ACTIONS))
    returns = np.zeros(n_episodes)
    curve = []
    for ep in range(n_episodes):
        eps = epsilon_schedule(ep, n_episodes)
        s = env.reset()
        a = eps_greedy(Q, s, eps, rng)
        G, done = 0.0, False
        while not done:
            s2, r, done, _ = env.step(a)
            G += r
            if done:
                target = r
                a2 = None
            else:
                a2 = eps_greedy(Q, s2, eps, rng)
                if algo == "qlearning":
                    target = r + gamma * Q[s2].max()      # off-policy
                elif algo == "sarsa":
                    target = r + gamma * Q[s2, a2]        # on-policy
                else:
                    raise ValueError(algo)
            N[s, a] += 1
            step = alpha if alpha is not None else 1.0 / (1.0 + N[s, a]) ** omega
            Q[s, a] += step * (target - Q[s, a])
            s, a = s2, a2
        returns[ep] = G
        if eval_fn is not None and ((ep + 1) % eval_every == 0 or ep == 0):
            curve.append((ep + 1, eval_fn(Q.argmax(axis=1))))
    return Q, returns, curve
