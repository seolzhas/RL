# AI-use statement

I used an AI assistant (Claude, by Anthropic) during this project.

**What the AI was used for**
- Turning my problem idea (follow-up decisions for leads in a sales department) into a formal MDP, and suggesting the parameter values of the simulator.
- Writing the first version of the code: environment, Q-learning/SARSA, baselines, dynamic-programming reference, experiment and plotting scripts, demo.
- Drafting the report text and README from the experiment results.

**What I did myself**
- Chose the problem and checked that the simulator's behaviour (warming up leads, annoyance, blocking, competitors) matches how leads behave in real sales work.
- Ran the experiments and checked that the numbers in the report match `results/`.
- Reviewed and edited the code and the report, and made sure I can explain every part (MDP, update rules, exploration, step size, why SARSA is more cautious, limitations).

**Verification**
- All results in the report come from running `python run_experiments.py` with fixed seeds. No numbers were typed in by hand or produced by the AI without running the code.
- The RL agents are scored against the exact optimal policy computed by dynamic programming. This independently confirms that the learned policies are correct.

I take full responsibility for the submitted work.
