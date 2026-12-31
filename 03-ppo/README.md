# 03 · PPO from scratch

A single-file PPO in PyTorch (`ppo.py`, discrete actions) that builds on [02-reinforce](../02-reinforce). It adds, one at a time: a critic with GAE advantages, several epochs of minibatch updates on each batch, and the clipped objective. The environment loop is written by hand (8 environments, 256 steps each per update) and time-limit truncations are bootstrapped from the final state's value.

Stage 1 is CartPole-v1. Continuous actions (Pendulum, then HalfCheetah) come next.

Variants compared, 3 seeds each, 200,000 environment steps per run:

| Variant | What it is | Why |
|---|---|---|
| `ppo` | defaults, clip ε = 0.2, GAE λ = 0.95 | the implementation |
| `noclip` | same, but the plain `ratio × advantage` objective, same number of epochs | what clipping protects against |
| `lam1` | GAE λ = 1.0 (full Monte-Carlo return minus V(s)) | what GAE's bias/variance knob does |
| `sb3` | Stable-Baselines3 PPO, matched hyperparameters (CPU container) | an independent check of my implementation |

## Experiment 1: conservative settings (learning rate 2.5e-4, 4 epochs)

![Experiment 1](results/CartPole-v1_curves.png)

| Variant | Final greedy return (20 episodes), per seed | Sampled-policy return, last 10 updates, per seed |
|---|---|---|
| ppo | 484, 454, 486 | 313, 271, 248 |
| noclip | 484, 454, 489 | 313, 271, 255 |
| lam1 | 489, 482, 475 | 199, 213, 173 |
| sb3 | 464, 427, 471 | 256, 227, 250 |

**What it shows**

- **My PPO and Stable-Baselines3 behave alike** (sampled return rising to about 250–280, overlapping spreads). That is a sanity check against a gross bug, not an exact match.
- **`lam1` learns more slowly** than the λ = 0.95 variants.
- **`ppo` and `noclip` are the same algorithm in practice.** Clipping almost never engaged: the clipped fraction peaked at about 0.01% for a short stretch and was zero otherwise, and the policy moved only about 1e-4 in KL per update. Seeds 0 and 1 give identical scores to the decimal.

**What it does not show**

- Anything about clipping. The ablation was uninformative at these settings, which is why experiment 2 exists.
- None of the runs is converged after 200,000 steps (sampled return about 250–310). The critic is barely tracking the returns (explained variance about 0.02). A likely cause is that this setup makes only about 1,500 gradient steps in total, but that was not tested.

## Experiment 2: aggressive settings (learning rate 1e-3, 10 epochs)

`lam1` was not rerun. Learning rate and epochs were changed together, so their effects are not separated.

![Experiment 2](results/CartPole-v1_lr1e-3_ep10_curves.png)
![Experiment 2, per seed](results/CartPole-v1_lr1e-3_ep10_per_seed.png)

| | ppo | noclip | sb3 |
|---|---|---|---|
| Final greedy return, per seed | 500, 500, 500 | 500, 500, 500 | 500, 500, 500 |
| Mean KL per update (largest single update) | 0.0027 (0.009) | **0.063 (0.807)** | not logged |
| Fraction of samples outside ±0.2 (mean) | 2.5% | 18% | not logged |
| Env step when the batch return first reached 400 | 32.8k, 32.8k, 67.6k | **22.5k, 26.6k, 22.5k** | 59.4k, 47.1k, 34.8k |
| Lowest batch return after that | 145, 128, 422 | **10, 27, 41** | 365, 307, 221 |

For `noclip` the "outside ±0.2" fraction is how many samples would have been clipped; nothing was actually clipped.

**What this shows**

- **All nine runs end at 500**, including `noclip`. Clipping is not needed to solve CartPole here.
- **Without clipping the policy moves about 20 times further per update** (KL 0.063 against 0.0027), and training collapses repeatedly. `noclip` reaches a return of 400 sooner than the other variants, then falls back to a batch return of 10–41 and recovers, several times per seed.
- **Clipping reduces the collapses but does not remove them.** `ppo` still dipped to 128 and 145 on two seeds before settling at 500.
- **My PPO and Stable-Baselines3 differ in the details.** Mine reached 400 sooner on two seeds and then dipped lower afterwards. Both end at 500 on every seed. I did not find what causes the difference.

**What it does not show**

- That clipping makes training faster. `noclip` reached 400 first.
- Why `noclip` collapses. Large per-update policy changes are the obvious suspect, but I did not isolate it.
- Anything general. One environment, two hyperparameter settings, 3 seeds each. "Lowest batch return after 400" is a single noisy number: the mean over the episodes that finished in one rollout. The critic's explained variance late in these runs (negative for `ppo`) is not meaningful, because nearly every return is the same once the policy reaches 500.

## What went wrong along the way

- **The first ablation was uninformative** (above). I only saw this after looking at the clipping diagnostics, which is why `approx_kl` and `clipfrac` are logged for every update.
- The smoke test showed `ppo` and `noclip` with identical scores. That looked like a bug until the logs showed a clipped fraction of exactly 0, with the configs differing as intended.
- The Stable-Baselines3 container resolves its own library versions: stable-baselines3 2.9.2, numpy 2.6.0 (mine uses the pinned numpy 2.5.5).

## Run it

```bash
pip install modal matplotlib
python -m modal setup                                  # one time
python -m modal run --detach modal_ppo.py              # experiment 1: ppo, noclip, lam1, sb3 x seeds 0,1,2
python -m modal run --detach modal_ppo.py --variants ppo,noclip,sb3 --lr 0.001 --epochs 10 --tag _lr1e-3_ep10   # experiment 2
python -m modal volume get rl-runs /ppo_CartPole-v1 results/CartPole-v1 --force    # only if your connection dropped
python plot_results.py results/CartPole-v1
```

A quick local run on CPU: `python ppo.py --variant ppo --seed 0 --steps 50000 --device cpu`.

Pinned versions (same as the other projects): torch 2.16.0, numpy 2.5.5, gymnasium 1.4.0, Python 3.12, T4.

## Cost and time

Each run took about 0.5–1 minute. Experiment 1: 7.4 GPU-container-minutes (about $0.07 GPU-only) plus 1.7 CPU-minutes. Experiment 2: 5.4 GPU-minutes (about $0.05) plus 2.2 CPU-minutes. The Modal dashboard has the real bill.

## Files

```
ppo.py                 PPO, GAE, clipped objective, per-update diagnostics (KL, clip fraction, entropy, explained variance)
modal_ppo.py           Modal runner (--variants, --lr, --epochs, --tag); also runs the Stable-Baselines3 reference
plot_results.py        returns, KL and clip-fraction curves, plus a per-seed figure
results/CartPole-v1/             experiment 1, raw per-seed JSON per variant
results/CartPole-v1_lr1e-3_ep10/ experiment 2
results/_smoke/                  5,000-step test run
```

## Next

- Continuous actions (Gaussian policy, observation and reward normalisation) and Pendulum, then HalfCheetah.
- Separate learning rate from epochs in the aggressive setting.
- Try the same collapse test with a smaller `noclip` learning rate, to see whether clipping matters at moderate step sizes.
