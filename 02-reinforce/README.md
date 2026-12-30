# 02 · REINFORCE from scratch

A single-file REINFORCE (Monte-Carlo policy gradient) in PyTorch, `reinforce.py`. Each update collects 8 complete episodes with the current policy, computes the discounted return-to-go for every step, subtracts a baseline to get an advantage, takes one gradient step on `-mean(log π(a|s) · advantage)`, then discards the data.

The experiment compares three baselines, 3 seeds each, on CartPole-v1:

| Baseline | Advantage | Idea |
|---|---|---|
| `none` | G | Raw returns. On CartPole every return is positive, so every sampled action is pushed up. |
| `mean` | G − mean(G over the batch) | A constant baseline. |
| `value` | G − V(s) | A learned critic V(s), trained with MSE on G. This is the actor-critic idea PPO builds on. |

Budget: 300,000 environment steps per run, learning rate 3e-3, γ = 0.99, 128-unit networks. The same settings are used for every baseline.

## Results

![Curves](results/CartPole-v1_curves.png)

Left: mean return of the episodes each update collected, with the sampled (stochastic) policy, smoothed. Thick line is the mean of 3 seeds and the band is min to max. Right: the policy-gradient norm per update (log scale).

| Baseline | Final greedy return (20 episodes), per seed | Sampled-policy batch return, last 10 updates, per seed | Worst batch in the second half of training |
|---|---|---|---|
| none | 500, 500, 500 | 492, 464, 436 (mean 464) | **34**, 274, 355 |
| mean | 499, 500, 500 | 475, 499, 487 (mean 487) | 388, 355, 303 |
| value | 500, 500, 500 | 484, 500, 496 (mean 493) | 378, 415, 411 |

Median gradient norm, first 30 updates → last 30 updates: `none` 2.9→4.3, 2.0→4.3, 1.7→3.0; `mean` 1.9→1.3, 1.9→1.4, 1.5→0.8; `value` 2.2→1.2, 2.3→0.9, 1.7→1.1.

**What this shows**

- **All nine runs solve CartPole** when evaluated greedily (500 is the maximum). Greedy evaluation hides the differences below.
- **Without a baseline, training is rougher.** The `none` runs have deeper and longer dips in the sampled-policy return (the red band in the left plot), including one batch of 34 late in training in seed 0, and end lower on average than the other two.
- **The gradient norm is about 3–4× larger without a baseline and stays large**, while it falls to about 1 with `mean` or `value`. That fits the idea that raw positive returns add noise to the gradient, but gradient norm alone does not prove less variance, because the norm contains both signal and noise.
- **No clear learning-speed difference.** The first batch to average at least 475 came at about 48,000–91,000 steps for all three baselines, with no ordering across seeds. That is one noisy batch per run.
- **`mean` and `value` look similar here.** `value` has the best late-training numbers, but with 3 seeds that gap is small compared with the seed-to-seed spread.

**What it does not show**

- **Which baseline is best.** 3 seeds each, and the gap between `mean` and `value` is within the spread.
- **That REINFORCE beats DQN.** The two projects used different budgets (300,000 steps here against 60,000 for the DQN CartPole run) and neither was tuned. This only shows REINFORCE with these settings solves CartPole reliably.
- **That baselines matter on harder tasks.** CartPole returns are bounded at 500 and the task is easy.
- The returns-to-go treat the 500-step time limit as the end of the episode. That biases the estimates slightly for episodes that hit the limit, and it was not corrected.

## Run it

```bash
pip install modal matplotlib
python -m modal setup                                  # one time
python -m modal run --detach modal_reinforce.py        # 3 baselines x seeds 0,1,2, T4 GPU, about 4 min each
python -m modal volume get rl-runs /reinforce_CartPole-v1 results/CartPole-v1 --force   # only if your connection dropped
python plot_results.py results/CartPole-v1
```

A quick local run on CPU: `python reinforce.py --baseline value --seed 0 --env-steps 50000 --device cpu`.

Pinned versions (same as 01-dqn): torch 2.16.0, numpy 2.5.5, gymnasium 1.4.0, Python 3.12, T4.

## Cost and time

Each run took 3.1–4.5 minutes. In total 33.5 container-minutes, roughly $0.30 GPU-only at the T4 list price. The Modal dashboard has the real bill. A GPU does not help here; the time goes into the simulator.

## Files

```
reinforce.py          REINFORCE, the three baselines, gradient-norm logging, greedy evaluation
modal_reinforce.py    Modal runner, one container per (baseline, seed), saves to the rl-runs Volume
plot_results.py       curves per baseline across seeds
results/CartPole-v1/  raw per-seed JSON for each baseline (results/_smoke is a 5,000-step test run)
```

## Next

- PPO from scratch: add GAE and the clipped objective to this code, check it on CartPole, then try continuous control (Pendulum, HalfCheetah).
- Repeat the baseline comparison on a harder task, where the differences may be larger.
