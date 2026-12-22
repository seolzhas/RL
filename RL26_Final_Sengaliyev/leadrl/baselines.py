"""Baseline policies a sales team could use without RL."""
import numpy as np
from .env import decode, N_STATES, N_ACTIONS

WAIT, MESSAGE, CALL, INVITE = 0, 1, 2, 3

# Fixed "sales script" that ignores the lead's state (typical CRM cadence)
SCRIPT = {0: CALL, 1: MESSAGE, 2: INVITE, 4: MESSAGE, 6: INVITE, 8: MESSAGE, 10: INVITE, 12: MESSAGE}


def script_policy(s):
    day, _, _ = decode(s)
    return SCRIPT.get(day, WAIT)


def heuristic_policy(s):
    """Hand-written state-aware rule: back off when annoyed, close when hot."""
    day, I, A = decode(s)
    if A == 2:
        return WAIT
    if I == 2:
        return INVITE
    if I == 1:
        return CALL if A == 0 else MESSAGE
    return MESSAGE if A == 0 else WAIT


def always_invite(s):
    return INVITE


def as_table(fn):
    return np.array([fn(s) for s in range(N_STATES)])


BASELINES = {
    "Fixed sales script": script_policy,
    "Hand-written heuristic": heuristic_policy,
    "Always invite": always_invite,
}
