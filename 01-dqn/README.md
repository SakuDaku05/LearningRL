# 01 · DQN from scratch

A single-file DQN in PyTorch (`dqn.py`: replay buffer, Q-network, epsilon-greedy exploration, target network, Huber loss) with a Modal runner that trains one seed per GPU container, in parallel.

## Result so far: CartPole-v1

3 seeds, 60,000 environment steps each, one hyperparameter setting (see `PRESETS` in `dqn.py`). Final score is the greedy policy (no exploration) averaged over 20 fresh episodes. The maximum possible return is 500.

| Seed | Final greedy return | Best 5-episode evaluation during training |
|---|---|---|
| 0 | 335 ± 4 | 335 |
| 1 | 252 ± 11 | 500 (at steps 42,000, 51,000 and 57,000) |
| 2 | 364 ± 11 | 390 |

![Curves](results/CartPole-v1_curves.png)

**What this shows**

- DQN learns CartPole, but unreliably. No seed holds 500 at the end of training.
- Seed 1 reached 500 three times and ended at 258, so the policy forgets as well as learns.
- Seed 0's training-episode return fell late in training, while its final greedy evaluation scored 335. Training episodes include 5% random actions and the evaluation does not.
- Each point on the evaluation curve averages only 5 episodes and is noisy. The 20-episode final numbers are more reliable than any single curve point.

**What it does not show**

- Why it is unstable. Candidates are the target-update interval, learning rate, exploration schedule and the short budget. None has been tested yet.
- How good DQN can be on CartPole. This is one untuned configuration with 3 seeds.

## Run it

```bash
pip install modal matplotlib
python -m modal setup                       # one time
python -m modal run --detach modal_dqn.py   # CartPole-v1, seeds 0,1,2, T4 GPU
python -m modal volume get rl-runs /CartPole-v1 results/ --force
python plot_results.py results/CartPole-v1
```

Other options: `--env LunarLander-v3`, `--seeds 0,1,2`, `--steps N` (override the step count; use a small number as a smoke test), `--device cpu`. A quick local CPU run without Modal: `python dqn.py --env CartPole-v1 --seed 0 --steps 20000 --device cpu`.

Pinned versions (resolved by the first Modal run on 2026-12-27): torch 2.16.0, numpy 2.5.5, gymnasium 1.4.0, Python 3.12, T4 GPU.

## What went wrong along the way

- **A blocking Modal run died when the laptop's DNS dropped** during the container image build. Nothing had trained yet. The fix was to launch with `--detach` and to have each seed also write its JSON to a Modal Volume. Detaching does not protect the image-build phase: if the connection drops before the function starts, relaunch.
- **A 3,000-step smoke test scored 284 greedy return** with the agent still exploring about 72% of the time. CartPole is easy enough for a barely trained network to balance for a while, and a 5-episode evaluation is noisy. That is why results here use 3 seeds and a 20-episode final evaluation.
- A GPU does not speed up this workload. The network is tiny and the time goes into the simulator and small batches. The GPU is used here for consistency with later projects; `--device cpu` runs the same code.

## Cost

About 6.7 container-minutes in total for the 3-seed run, roughly $0.06 GPU-only at the T4 list price. The Modal dashboard has the real bill.

## Files

```
dqn.py            DQN, training loop and greedy evaluation
modal_dqn.py      Modal runner, one container per seed, saves to the rl-runs Volume
plot_results.py   curves across seeds from results/<env>/seed*.json
results/          raw per-seed JSON, the plot, and the 3,000-step smoke test (results/_smoke)
```

## Next

- A one-variable ablation on CartPole (target-update interval), 3 seeds per value.
- LunarLander, where DQN is harder.
