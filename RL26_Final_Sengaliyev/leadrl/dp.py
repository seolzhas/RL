"""Exact dynamic programming on the known model.

Used ONLY for analysis: (1) the optimal policy as an upper bound and
(2) exact expected profit of any policy (no Monte Carlo noise).
"""
import numpy as np
from .env import N_STATES, N_ACTIONS, DAYS, N_INTEREST, N_ANNOY, decode, transitions, start_distribution

_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = {(s, a): transitions(s, a) for s in range(N_STATES) for a in range(N_ACTIONS)}
    return _MODEL


def _states_backward():
    # day is part of the state and always increases, so one backward sweep is exact
    return sorted(range(N_STATES), key=lambda s: -decode(s)[0])


def value_iteration(gamma=1.0):
    M = model()
    V = np.zeros(N_STATES)
    Q = np.zeros((N_STATES, N_ACTIONS))
    for s in _states_backward():
        for a in range(N_ACTIONS):
            Q[s, a] = sum(p * (r + (0 if d else gamma * V[s2])) for p, s2, r, d, _ in M[(s, a)])
        V[s] = Q[s].max()
    return V, Q


def policy_value(policy, gamma=1.0):
    """Exact expected return from the start distribution. policy: array[N_STATES] or callable(s)."""
    M = model()
    pi = policy if callable(policy) else (lambda s: int(policy[s]))
    V = np.zeros(N_STATES)
    for s in _states_backward():
        V[s] = sum(p * (r + (0 if d else gamma * V[s2])) for p, s2, r, d, _ in M[(s, pi(s))])
    return sum(p * V[s] for s, p in start_distribution().items())
