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

## Result so far: LunarLander-v3

3 seeds, 200,000 environment steps each, one hyperparameter setting (close to common DQN settings for this task, not tuned). Same final evaluation as above. A return of about 200 or more counts as solved.

| Seed | Final greedy return | Best 5-episode evaluation during training | Wall time |
|---|---|---|---|
| 0 | 279 ± 28 | 294 (at the final step) | 10.7 min |
| 1 | 248 ± 67 | 269 | 7.8 min |
| 2 | −58 ± 20 | 274 (step 150,000) | 8.0 min |

![LunarLander curves](results/LunarLander-v3_curves.png)

**What this shows**

- All three seeds reached the solved range (greedy evaluation above 200) before the end. Seed 2 sat at about 260 from step 70,000 to 150,000.
- Seed 2 then **collapsed** (greedy return −497 at step 170,000, −615 at step 180,000) and had only recovered to −65 at the last evaluation. Its final score of −58 is where the budget happened to end, not a seed that never learned.
- Seeds 0 and 1 also dipped, to 85 (seed 0, step 110,000) and 160 (seed 1, step 170,000), and recovered.
- Greedy returns swing a lot between neighbouring evaluations (5 episodes each), so single points are noisy.

**What it does not show**

- Whether the collapse is an unlucky stretch or typical late in a long DQN run. Candidate causes are a replay buffer full of "everything is fine" states, a high learning rate late in training, or the fixed 250-step target update. None was tested.
- Which checkpoint to deploy. This run only keeps the final weights, so seed 2's good policy from step 150,000 was not saved. A real setup would evaluate and keep the best checkpoint, or lower the learning rate over time.
- Anything about DQN's reliability from 3 seeds.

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

CartPole: about 6.7 container-minutes for the 3-seed run, roughly $0.06 GPU-only at the T4 list price. LunarLander: 26.4 container-minutes, roughly $0.24 GPU-only. The Modal dashboard has the real bill.

## Files

```
dqn.py            DQN, training loop and greedy evaluation
modal_dqn.py      Modal runner, one container per seed, saves to the rl-runs Volume
plot_results.py   curves across seeds from results/<env>/seed*.json
results/          raw per-seed JSON, the plot, and the 3,000-step smoke test (results/_smoke)
```

## Next

- Save the best checkpoint by evaluation, and test whether that removes the late collapse.
- A one-variable ablation on CartPole (target-update interval), 3 seeds per value.
