---
title: "When to Call a Lead? Learning a Sales Follow-up Policy with Tabular Reinforcement Learning"
---

<p class="meta">RL26 Endterm project · Olzhas Sengaliyev (individual project) · KBTU · December 2026</p>

## 1. Problem and why RL fits

In an education-agency sales department, every new lead (a family asking about studying abroad) gets a sequence of follow-ups over roughly two weeks: WhatsApp messages, phone calls, and finally an invitation to a paid consultation (the "ask for the deal"). Each touch has a cost and a side effect. A call warms the lead up more than a message but annoys more; asking for the deal too early lowers interest and can make the family block the manager; waiting too long lets a competitor take the lead. Today these decisions are made by a fixed CRM cadence ("call on day 0, message on day 1, invite on day 2 …") or by the manager's intuition.

This is a **sequential decision problem under uncertainty with delayed reward**: the only big payoff (a sale) comes at the end, and it depends on the whole sequence of earlier actions, which change the lead's hidden state. That is exactly the setting reinforcement learning is built for. A one-step classifier ("will this lead buy?") cannot answer *what to do today* given what doing it will change tomorrow.

Because experimenting on real leads is expensive, the project uses a **simulator** of a lead, designed from the author's experience running a sales team. Its parameters are assumptions, not values fitted to CRM data (see Section 7).

## 2. MDP formulation

**State** s = (d, I, A), 14 × 3 × 3 = **126 states**:

* d ∈ {0, …, 13} — day since the lead arrived;
* I ∈ {cold, warm, hot} — the lead's interest;
* A ∈ {calm, irritated, near block} — how annoyed the lead is by contacts.

The day is part of the state, so the problem is a finite-horizon MDP and the optimal policy may depend on time.

**Actions** (one per day): `WAIT`, `MESSAGE` (WhatsApp), `CALL`, `INVITE` (invite to a paid consultation / ask for the deal).

**Rewards.** Sale +10 (contract margin in arbitrary units); the family blocks the manager −1 (lost lead, damage to the brand); contact costs: message −0.1, call −0.3, invite −0.3 (manager time). Going to a competitor or running out of time gives 0. Objective: maximise expected total profit per lead (undiscounted, γ = 1, since every episode ends within 14 steps).

**Transitions** (probabilities, all in `leadrl/env.py`):

| Action | Effect on interest | Effect on annoyance | Other |
|---|---|---|---|
| WAIT | −1 w.p. 0.25 | −1 w.p. 0.5 | — |
| MESSAGE | +1 w.p. 0.25 | +1 w.p. 0.3 | block w.p. 0.20 if near block |
| CALL | +1 w.p. 0.55 | +1 w.p. 0.5 | block w.p. 0.35 if near block |
| INVITE | if no sale: −1 w.p. 0.3 | +1 w.p. 0.5 | sale w.p. {0.02, 0.12, 0.40} by interest × {1, 0.7, 0.4} by annoyance; block w.p. 0.30 if near block |

After every non-terminal step the lead leaves for a competitor with daily probability 0.06 / 0.04 / 0.02 (cold / warm / hot). The start state is day 0, calm, with interest cold / warm / hot w.p. 0.50 / 0.35 / 0.15.

**Termination:** sale, block, competitor, or end of day 13.

The model is written as explicit probability tables. The RL agents only interact with it through `reset()`/`step()`; the tables are used separately for analysis (exact optimal policy and exact policy evaluation by backward induction).

## 3. Algorithms

**Q-learning** (off-policy TD control) and **SARSA** (on-policy TD control), both tabular with a 126 × 4 Q-table initialised to 0:

* Q-learning: Q(s,a) ← Q(s,a) + α·[ r + γ·max<sub>a′</sub> Q(s′,a′) − Q(s,a) ]
* SARSA: Q(s,a) ← Q(s,a) + α·[ r + γ·Q(s′,a′) − Q(s,a) ], where a′ is the action actually taken next.

Exploration: ε-greedy, ε decays linearly from 1.0 to 0.05 over the first 70% of training, with random tie-breaking. Step size: α(s,a) = 1 / (1 + N(s,a))<sup>0.8</sup>, where N counts updates of that pair. The sale reward is large and rare (+10 with probability 0.02–0.40), so a constant step size keeps reacting to single lucky sales; the visit-count schedule averages them out and satisfies the Robbins–Monro conditions (0.5 < ω ≤ 1). Section 5.3 shows this choice matters more than the algorithm.

**Reference policy (not RL).** Since the simulator is fully specified, value iteration (a single backward sweep over days) gives the exact optimal policy. It is an upper bound for what the agents can reach and is used only to score them.

## 4. Experimental setup

* **Training:** 30,000 episodes (simulated leads) per run, γ = 1.
* **Seeds:** 5 independent seeds (0–4) per algorithm. A seed fixes both the environment's and the agent's random generators.
* **Evaluation 1 — exact value.** Every 500 episodes the greedy policy π(s) = argmax<sub>a</sub> Q(s,a) is scored by exact policy evaluation on the model (expected profit per lead from the start distribution). This gives learning curves with no Monte Carlo noise.
* **Evaluation 2 — business metrics.** Each final policy is run on 10,000 fresh simulated leads per seed (separate evaluation seeds) to measure sale rate, block rate, contacts and calls per lead.
* **Baselines:**
    1. *Fixed sales script* — a typical CRM cadence that ignores the state: call (day 0), message (1), invite (2), message (4), invite (6), message (8), invite (10), message (12), wait otherwise.
    2. *Hand-written heuristic* — a sensible state-aware rule: wait if near block; invite if hot; call if warm and calm, message if warm and irritated; message if cold and calm, otherwise wait.
    3. *Always invite* and 4. *Random* — lower bounds.
* **Variability:** mean ± sample standard deviation across the 5 seeds.
* **Runtime:** the full experiment takes about 1 minute on a laptop CPU (`python run_experiments.py`).

## 5. Results

### 5.1 Main comparison

| Policy | Exact profit / lead | Simulated profit / lead | Sale rate | Blocked | Contacts / lead | Calls / lead |
|---|---|---|---|---|---|---|
| Optimal (DP, knows model) | 4.09 | 4.11 ± 0.07 | 55.3% | 0.9% | 4.73 | 3.11 |
| **Q-learning** | **4.06 ± 0.01** | **4.08 ± 0.05** | **54.9%** | 1.2% | 4.71 | 3.08 |
| **SARSA** | **3.93 ± 0.02** | **3.96 ± 0.05** | **52.5%** | 1.1% | 4.67 | 2.40 |
| Hand-written heuristic | 3.56 | 3.57 ± 0.06 | 45.6% | 0.0% | 5.38 | 0.85 |
| Fixed sales script | 1.39 | 1.39 ± 0.02 | 26.3% | 13.1% | 5.29 | 1.00 |
| Always invite | 0.26 | 0.28 ± 0.05 | 22.7% | 52.8% | 4.89 | 0.00 |
| Random | — | 0.45 ± 0.06 | 21.2% | 36.2% | 5.62 | 1.88 |

*Exact profit for RL is the mean ± SD of the 5 final greedy policies; simulated columns are averages over 5 × 10,000 leads. Full table: `results/results_table.csv`.*

![Figure 1. Exact expected profit of the greedy policy during training, mean ± SD over 5 seeds.](../figures/fig1_learning_curves.png)

**Q-learning reaches 99.3% of the optimal profit** (4.06 vs 4.09) with very low variance across seeds (SD 0.008). Its learning curve passes the hand-written heuristic after about 2,500 leads and is within 5% of optimal after about 6,000. **SARSA reaches 96.1%** (3.93) and learns more slowly: it passes the heuristic after about 9,500 leads and gets within 5% of optimal after about 16,500. Both RL agents beat the strongest baseline by +0.37 to +0.50 profit per lead (+10% to +14%) and the fixed script by roughly 3×.

![Figure 2. Profit per simulated lead for every policy.](../figures/fig3_final_comparison.png)

![Figure 3. How leads end under each policy.](../figures/fig4_outcomes.png)

The outcome breakdown explains the gap. The fixed script asks for the deal on fixed days regardless of the lead's mood, so 13% of leads block the manager. "Always invite" is the extreme case: over half of the leads block. The heuristic never gets blocked but is too timid: it rarely calls (0.85 calls per lead) and lets more leads go to competitors or run out of time (55% vs 44% for Q-learning). The learned policy calls about three times per lead, mostly on warm leads, and converts more of them.

### 5.2 What the agent learned

![Figure 4. Best action by day, interest and annoyance: optimal vs learned.](../figures/fig5_policy_maps.png)

The learned policy recovers the structure of the optimal one:

* **calm leads:** call cold and warm leads every day to warm them up, invite as soon as the lead is hot;
* **irritated leads:** wait while the lead is cold (let annoyance fall); with a hot but irritated lead, *wait first and ask later* — the optimal policy waits until day 8 because the sale chance is lower while annoyed;
* **near block:** stop contacting, except a last-chance invite on the final day when there is nothing left to lose;
* **end of horizon:** on day 13 invite warm leads too — the future value of waiting is zero.

The Q-learning greedy action matches the optimal action in 92% of all 126 states (SARSA: 80%). Most disagreements are in rarely visited states (for example *warm + irritated* in the middle of the period), where few samples were collected and several actions have almost equal value, so the mistake costs little.

**Why SARSA ends lower.** SARSA is on-policy: it learns the value of the ε-greedy policy it follows, including its random exploratory actions. In this MDP a random contact while the lead is near block can cause a block, so SARSA learns that calling is riskier than it really is under a greedy policy and calls less (2.40 vs 3.08 calls per lead). This is the same effect as in the classic cliff-walking example: SARSA prefers the "safe path". Q-learning learns the value of the greedy policy directly and gets closer to the optimum. If exploration were left on in deployment, SARSA's caution would be an advantage.

### 5.3 Ablation: step-size schedule

![Figure 5. Effect of the step-size schedule on Q-learning.](../figures/fig6_ablation_step_size.png)

| Q-learning step size | Exact profit (5 seeds) |
|---|---|
| constant α = 0.1 | 3.14 ± 0.19 |
| constant α = 0.05 | 3.50 ± 0.26 |
| α = 1/(1+N)<sup>0.6</sup> | 3.97 ± 0.04 |
| **α = 1/(1+N)<sup>0.8</sup> (used)** | **4.06 ± 0.01** |

With a constant step size, Q-learning ends *below* the hand-written heuristic, and results vary a lot between seeds: the rare +10 rewards keep shaking the Q-values of "invite" in rare states. The decaying schedule is the main reason the final policy is stable. In a short preliminary run (not part of the main results), increasing training from 30,000 to 100,000 episodes with α = 0.05 only raised Q-learning from 3.50 to 3.61, so the step-size schedule mattered more than training length.

## 6. Reproducibility

```
pip install -r requirements.txt
python run_experiments.py      # ~1 min: trains 2 algorithms × 5 seeds, writes results/ and figures/
python demo.py                 # live visual demo
```

Seeds are fixed in code (training seeds 0–4, evaluation seeds offset by 50,000), so the numbers above are regenerated exactly. `python run_experiments.py --quick` is a 10-second smoke test that writes to separate folders.

## 7. Limitations and possible improvements

* **The simulator is hand-designed.** All probabilities are the author's estimates from sales practice, not fitted to data. The conclusions are about this model. The policy's *shape* (warm up by calls, back off when annoyed, ask when hot) is plausible, but the exact numbers should not be used for real decisions before calibration. **Improvement:** estimate transition and sale probabilities from CRM history (amoCRM stage changes, call logs, "blocked/unsubscribed" tags) and re-run the same pipeline.
* **Interest and annoyance are observed** here. In reality they are hidden: a manager only sees replies, call duration and similar signals. A more realistic version is a POMDP, using recent reply history as the state or a belief state.
* **One lead at a time.** Managers have limited hours per day, so actions on different leads compete for the same time. A multi-lead version with a daily capacity constraint would be closer to real work, but its state space grows quickly and would need function approximation (e.g. DQN) instead of a table.
* **Reward design.** The +10 / −1 scale and contact costs are assumptions; another business could value a block or a manager's hour differently, which would change the policy. Sensitivity analysis over these values is a natural next step.
* **Exact evaluation needs the model.** The learning curves use the known model for exact scoring; in a real deployment only off-policy evaluation from logged data would be possible.
* **Tabular methods** work here only because there are 126 states. Adding features (lead source, country, budget) would need function approximation.

## 8. AI-use statement and contribution

See `AI_USE.md` and `CONTRIBUTIONS.md` in the package. This is an individual project; all parts were done by Olzhas Sengaliyev with the AI assistance described there.
