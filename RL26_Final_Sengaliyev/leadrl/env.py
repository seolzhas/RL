"""Lead follow-up MDP.

A sales manager has one new lead (a family asking about studying abroad).
Every day for 14 days the manager chooses one action:
    0 WAIT     - do nothing today
    1 MESSAGE  - send a WhatsApp message (cheap, mild effect)
    2 CALL     - phone call (costs manager time, strong effect, annoys more)
    3 INVITE   - invite to a paid consultation / ask for the deal

State = (day, interest, annoyance)
    day       0..13
    interest  0 cold, 1 warm, 2 hot     (hidden "temperature" of the lead)
    annoyance 0 calm, 1 irritated, 2 about to block us

Episode ends when the lead buys (+10), blocks us (-1), goes to a competitor (0)
or the 14 days run out (0). Contact actions have small costs.

All dynamics are written as explicit probability tables so that
(a) the environment can be sampled for RL and
(b) the exact optimal policy can be computed by dynamic programming
    for analysis only (the RL agents never see the model).
"""
from itertools import product
import numpy as np

DAYS = 14
N_INTEREST = 3
N_ANNOY = 3
N_STATES = DAYS * N_INTEREST * N_ANNOY      # 126
N_ACTIONS = 4
ACTIONS = ["WAIT", "MESSAGE", "CALL", "INVITE"]
INTEREST_NAMES = ["cold", "warm", "hot"]
ANNOY_NAMES = ["calm", "irritated", "near block"]

# ---- parameters (documented in the report, section 2) ----
R_SALE = 10.0
R_BLOCK = -1.0
COST = {0: 0.0, 1: -0.1, 2: -0.3, 3: -0.3}

P_COOL_WAIT = 0.25            # interest drops by 1 if we stay silent
P_CALM_WAIT = 0.5             # annoyance drops by 1 if we stay silent
P_UP = {1: 0.25, 2: 0.55}     # interest rises by 1 after message / call
P_ANNOY = {1: 0.30, 2: 0.50, 3: 0.50}   # annoyance rises by 1 after contact
P_BLOCK = {1: 0.20, 2: 0.35, 3: 0.30}   # block chance when annoyance == 2
P_SALE_BY_INTEREST = [0.02, 0.12, 0.40]
SALE_MULT_BY_ANNOY = [1.0, 0.7, 0.4]
P_INVITE_FAIL_COOL = 0.30     # failed invite cools the lead
P_CHURN = [0.06, 0.04, 0.02]  # daily chance the lead leaves for a competitor
P_START_INTEREST = [0.50, 0.35, 0.15]


def encode(day, interest, annoy):
    return (day * N_INTEREST + interest) * N_ANNOY + annoy


def decode(s):
    annoy = s % N_ANNOY
    interest = (s // N_ANNOY) % N_INTEREST
    day = s // (N_ANNOY * N_INTEREST)
    return day, interest, annoy


def _bern(p):
    """Two outcomes of a coin with P(True)=p, dropping zero-probability ones."""
    out = []
    if p > 0:
        out.append((True, p))
    if p < 1:
        out.append((False, 1 - p))
    return out


def transitions(s, a):
    """Exact model: list of (prob, next_state, reward, done, outcome_label)."""
    day, I, A = decode(s)
    cost = COST[a]
    out = []

    def finish_day(p, I2, A2, r):
        # after today's action: competitor churn, then next day / timeout
        pc = P_CHURN[I2]
        if pc > 0:
            out.append((p * pc, None, r, True, "competitor"))
        p_stay = p * (1 - pc)
        if day + 1 >= DAYS:
            out.append((p_stay, None, r, True, "timeout"))
        else:
            out.append((p_stay, encode(day + 1, I2, A2), r, False, "continue"))

    if a == 0:  # WAIT
        for cool, pc in _bern(P_COOL_WAIT if I > 0 else 0.0):
            for calm, pa in _bern(P_CALM_WAIT if A > 0 else 0.0):
                finish_day(pc * pa, I - cool, A - calm, cost)
        return out

    # contact actions may make the lead block us if they are already annoyed
    p_block = P_BLOCK[a] if A == 2 else 0.0
    if p_block > 0:
        out.append((p_block, None, cost + R_BLOCK, True, "blocked"))
    p_ok = 1 - p_block

    if a in (1, 2):  # MESSAGE / CALL
        for up, pu in _bern(P_UP[a] if I < 2 else 0.0):
            for ann, pa in _bern(P_ANNOY[a] if A < 2 else 0.0):
                finish_day(p_ok * pu * pa, I + up, A + ann, cost)
        return out

    # a == 3 INVITE
    p_sale = P_SALE_BY_INTEREST[I] * SALE_MULT_BY_ANNOY[A]
    out.append((p_ok * p_sale, None, cost + R_SALE, True, "sale"))
    p_fail = p_ok * (1 - p_sale)
    for cool, pc in _bern(P_INVITE_FAIL_COOL if I > 0 else 0.0):
        for ann, pa in _bern(P_ANNOY[3] if A < 2 else 0.0):
            finish_day(p_fail * pc * pa, I - cool, A + ann, cost)
    return out


class LeadEnv:
    """Gym-style environment: reset() -> s, step(a) -> (s', r, done, info)."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        # pre-compute sampling tables for speed
        self.table = {}
        for s, a in product(range(N_STATES), range(N_ACTIONS)):
            outs = transitions(s, a)
            probs = np.array([o[0] for o in outs])
            assert abs(probs.sum() - 1) < 1e-9, (s, a, probs.sum())
            self.table[(s, a)] = (np.cumsum(probs), outs)
        self.s = None

    def reset(self):
        I = int(self.rng.choice(N_INTEREST, p=P_START_INTEREST))
        self.s = encode(0, I, 0)
        return self.s

    def step(self, a):
        cum, outs = self.table[(self.s, a)]
        k = int(np.searchsorted(cum, self.rng.random(), side="right"))
        k = min(k, len(outs) - 1)
        _, s2, r, done, label = outs[k]
        self.s = s2
        return s2, r, done, {"outcome": label}


def start_distribution():
    return {encode(0, I, 0): P_START_INTEREST[I] for I in range(N_INTEREST)}
