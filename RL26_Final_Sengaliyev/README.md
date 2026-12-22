# When to call a lead? Tabular RL for sales follow-up (RL26 Endterm)

Author: **Olzhas Sengaliyev** (individual project)

A sales manager has 14 days to turn a new lead into a sale. Each day they can **wait**, send a **WhatsApp message**, **call**, or **invite the lead to a paid consultation**. Contacts warm the lead up but also annoy them. Annoyed leads can block the manager, and slow follow-up loses leads to competitors. We model this as a 126-state MDP and learn a follow-up policy with **Q-learning** and **SARSA**. We compare them with a fixed CRM script, a hand-written heuristic, and the exact optimal policy computed by dynamic programming.

**Headline result (5 seeds):** Q-learning earns **4.06 ± 0.01** profit per lead, which is 99.3% of the optimum (4.09). SARSA earns 3.93 ± 0.02, the best hand-written heuristic 3.56, and the fixed sales script 1.39.

## Quick start

```bash
pip install -r requirements.txt        # numpy, matplotlib (Python 3.9+)
python run_experiments.py              # full experiment, ~1 min on a laptop CPU
python demo.py                         # live visual demo (opens a window)
```

Other options:

```bash
python run_experiments.py --quick      # ~10-second smoke test (3 seeds, 3,000 episodes),
                                       # writes to results_quick/ and figures_quick/
python run_experiments.py --seeds 5 --episodes 30000   # defaults, written out
python make_figures.py                 # rebuild figures from saved results
python demo.py --leads 5 --seed 7      # other leads in the demo
python demo.py --save demo/demo.mp4    # record the demo video (needs ffmpeg)
```

All randomness is seeded: training seeds are 0–4 and evaluation seeds are offset by 50,000, so re-running reproduces the numbers in the report exactly.

## Project structure

```
leadrl/
  env.py         MDP: states, actions, rewards, transition tables, LeadEnv (reset/step)
  agents.py      tabular Q-learning and SARSA, epsilon-greedy, visit-count step size
  baselines.py   fixed sales script, hand-written heuristic, always-invite
  dp.py          value iteration + exact policy evaluation (analysis only)
  evaluate.py    Monte Carlo business metrics (sale / block / competitor / timeout rates)
run_experiments.py   main experiment (2 algorithms x 5 seeds + baselines + ablation)
make_figures.py      figures/ from results/
demo.py              visual demo: RL agent vs fixed script on the same leads
results/             summary.json, results_table.csv, monte_carlo.json,
                     learning_curves.json, train_returns.npz, q_tables/*.npy
figures/             fig1–fig6 (PNG)
report/report.pdf    the report (source: report/report.md)
demo/demo.mp4        recorded backup demonstration
AI_USE.md            AI-use statement
CONTRIBUTIONS.md     contribution of each member
```

## MDP in one paragraph

State = (day 0–13, interest cold/warm/hot, annoyance calm/irritated/near block). Actions = WAIT, MESSAGE, CALL, INVITE. Rewards: sale +10, blocked −1, contact costs −0.1 (message), −0.3 (call), −0.3 (invite). Episodes end on a sale, a block, the lead leaving for a competitor, or the end of day 13. All probabilities are in `leadrl/env.py` and Section 2 of the report.

## Results

| Policy | Expected profit / lead | Sale rate | Blocked |
|---|---|---|---|
| Optimal (DP, knows the model) | 4.09 | 55.3% | 0.9% |
| **Q-learning** | **4.06 ± 0.01** | 54.9% | 1.2% |
| **SARSA** | **3.93 ± 0.02** | 52.5% | 1.1% |
| Hand-written heuristic | 3.56 | 45.6% | 0.0% |
| Fixed sales script | 1.39 | 26.3% | 13.1% |
| Random | 0.45 | 21.2% | 36.2% |

See `report/report.pdf` for the full analysis, figures, ablation and limitations.
