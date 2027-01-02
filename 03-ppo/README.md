# 03 · PPO from scratch

A single-file PPO in PyTorch (`ppo.py`, discrete actions) that builds on [02-reinforce](../02-reinforce). It adds, one at a time: a critic with GAE advantages, several epochs of minibatch updates on each batch, and the clipped objective. The environment loop is written by hand (8 environments, 256 steps each per update) and time-limit truncations are bootstrapped from the final state's value.

Stage 1 is CartPole-v1 (discrete actions). Stage 2 is Pendulum-v1 (continuous actions, [below](#stage-2-continuous-actions-pendulum-v1)). Stage 3 is [HalfCheetah-v5](#stage-3-halfcheetah-v5-mujoco).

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

## Stage 2: continuous actions (Pendulum-v1)

`ppo_continuous.py` is the same algorithm with four changes: a Gaussian policy (network gives the mean, log-std is a free parameter, log-probs summed over action dimensions; actions are clipped to the bounds only when stepping the env), running **observation normalisation**, **reward scaling** (divide by the running std of the discounted return), and the same time-limit bootstrapping. Pendulum never terminates, so every episode ends at the 200-step limit and the bootstrap matters on every one.

Settings: 500,000 steps, 8 envs × 256 steps, 10 epochs, 32 minibatches, lr 3e-4 (annealed), γ 0.99, λ 0.95, no entropy bonus. 5 seeds per variant, CPU containers. A random policy scores about −1200; about −150 counts as solved.

![Pendulum](results/Pendulum-v1_curves.png)
![Pendulum, per seed](results/Pendulum-v1_per_seed.png)

| Variant | Final greedy return, 20 episodes, per seed | Env steps until the (3-update smoothed) return first reached −250 |
|---|---|---|
| `ppo`: obs norm + reward scaling | −119, −147, −119, −157, −141 | 84k, 76k, 78k, 70k, 70k |
| `noobs`: reward scaling only | −115, −128, −120, −140, −140 | 72k, 72k, 63k, 68k, 59k |
| `norew`: obs norm only | −167, −154, −168, −283, −182 | **340k, 371k, 309k, 365k, 336k** |
| `norew_nogc`: no reward scaling, no grad clipping | −131, −134, −143, −149, −178 | 291k, 272k, 186k, 215k, 213k |
| `sb3`: Stable-Baselines3 + VecNormalize | −120, −117, −118, −137, −142 | 70k, 76k, 78k, 66k, 68k |

**What it shows**

- **Reward scaling is what makes Pendulum fast.** With it, every seed reaches −250 in 60–85k steps. Without it, 310–370k, about 4–5 times slower, and the final result is worse and more spread out (one seed at −283).
- **Observation normalisation did not matter here.** `noobs` is, if anything, slightly ahead, but the ranges overlap (−140 to −115 against −157 to −119 in final greedy return). Pendulum's observations are already small numbers, so this is not surprising.
- **My implementation and Stable-Baselines3 agree closely** this time: same speed, same final scores, overlapping on every seed.
- **Part of the reason is gradient clipping.** Unscaled rewards make the early value loss about 3,400 instead of 0.02. The loss is policy + value and clipping acts on the global gradient norm (0.5), so the huge value gradient shrinks the policy gradient as well. Consistent with that, the policy moved about 2.4 times less per update early on (KL 0.0017 against 0.0041), and removing gradient clipping from the unscaled setting shortens the delay by about a third (−250 reached at 186–291k, median 215k, instead of 309–371k, median 340k).

**What it does not show**

- That gradient clipping is the whole explanation. Even without it, the unscaled runs are about 3 times slower than the scaled ones (median 215k steps to −250 against about 75k). I did not test what the rest is (the critic chasing targets of about −1000 is my suspicion).
- Anything about other environments. One task, one hyperparameter setting, 5 seeds. Reward scaling may matter much less where rewards are already small.
- That the final ordering within the three good variants is real. Their final scores are within each other's seed-to-seed spread.
- The greedy-eval spread (std of 70–140 over 20 episodes) is mostly Pendulum's random start states, not noise in training.

## Stage 3: HalfCheetah-v5 (MuJoCo)

Same code, 1,000,000 steps, everything else unchanged. A harder task: 6-dimensional actions, 17-dimensional observations, 1,000-step episodes that only ever end at the time limit. Variants as in stage 2. I first ran 5 seeds per variant, saw a surprising split (below), and added seeds 5–9 for `ppo` and `noobs` to check it, so those two have 10 seeds and `norew` and `sb3` have 5.

![HalfCheetah](results/HalfCheetah-v5_curves.png)
![HalfCheetah, per seed](results/HalfCheetah-v5_per_seed.png)

Final greedy return, mean of 20 episodes, per seed:

| Variant | Seeds | Runs above 2,500 | The rest: mean (range) | Median, all seeds | Mean, all seeds |
|---|---|---|---|---|---|
| `ppo`: obs norm + reward scaling | 10 | **1** (5,206) | 1,796 (1,620–1,894) | 1,805 | 2,137 |
| `noobs`: reward scaling only | 10 | **3** (3,699, 3,523, 3,083) | 1,530 (1,280–1,681) | 1,614 | 2,102 |
| `norew`: obs norm only | 5 | 0 | 1,967 (1,759–2,484) | 1,861 | 1,967 |
| `sb3`: Stable-Baselines3 + VecNormalize | 5 | 0 | 1,710 (1,631–1,764) | 1,723 | 1,710 |

**What it shows**

- **Most runs plateau at about 1,500–1,900, and a few break away.** In the per-seed plot, runs follow a common slow climb and a minority fork off around 300–400k steps onto a much steeper one, ending at 3,000–5,200 and still rising. This happened in both variants with 10 seeds (1 of 10 and 3 of 10). Whatever makes it happen is mostly luck of the seed.
- **So the variant comparison on the mean is not meaningful.** Mean 2,137 against 2,102 is one run against three. With a 1-in-10 against 3-in-10 rate of break-aways, the data can't separate the two variants. My first 5-seed look (2 of 5 against 0 of 5) suggested `noobs` was better, and the extra seeds showed it was not.
- **Reward scaling did not matter here.** `norew` (no reward scaling) is on par with `ppo` at 1M steps, unlike Pendulum, where it was 4–5 times slower. HalfCheetah's per-step rewards are already small, so returns are in the hundreds rather than thousands. This was the caveat I wrote after Pendulum, and it holds.
- **Mine and Stable-Baselines3 agree** on the typical run (about 1,700; mine 1,796 on non-break-away seeds, SB3 1,710), with SB3 showing no break-away in 5 seeds, which is not evidence either way.

**What it does not show**

- **Why some runs break away.** I did not investigate. The gait the policy finds is the obvious suspect, and I can't say anything without rendering it, which I'm deferring to the end along with the other videos.
- That obs normalisation helps or not. Among runs that did not break away, `ppo` (1,620–1,894) is above `noobs` (1,280–1,681) with barely overlapping ranges. That is a post-hoc comparison of 9 against 7 runs, so only suggestive.
- That 1M steps is enough. The break-away runs were still climbing, and the plateaued ones had almost stopped (about +50 over the last 250k steps), so the typical ending level is a budget artefact.
- Anything about `norew` or `sb3` versus the others beyond the typical run: 5 seeds each, and no break-away in 5 seeds is weak evidence (with a 10–30% break-away rate, 5 seeds with none happen 17–59% of the time).

## What went wrong along the way

- **Stage 3:** my first conclusion (`noobs` is better, 2 seeds of 5 broke away against none) reversed once I added 5 more seeds per variant. 5 seeds is too few when outcomes are bimodal. My local connection also dropped during the main run (`getaddrinfo failed`); all 20 result files had already been saved to the Volume, so I downloaded them from there.
- **Stage 2:** Modal's CLI crashed at launch on Windows (`'charmap' codec can't encode '✓'`) before anything ran. Setting `PYTHONUTF8=1` fixed it.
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

# stage 2 (on Windows set PYTHONUTF8=1 first)
python -m modal run --detach modal_ppo_continuous.py --seeds 0,1,2,3,4                       # ppo, noobs, norew, sb3
python -m modal run --detach modal_ppo_continuous.py --variants norew_nogc --seeds 0,1,2,3,4  # the grad-clipping follow-up
python plot_continuous.py results/Pendulum-v1

# stage 3 (1M steps by default for HalfCheetah)
python -m modal run --detach modal_ppo_continuous.py --env HalfCheetah-v5 --seeds 0,1,2,3,4
python -m modal run --detach modal_ppo_continuous.py --env HalfCheetah-v5 --variants ppo,noobs --seeds 5,6,7,8,9
python -m modal volume get rl-runs /ppo_HalfCheetah-v5 results/HalfCheetah-v5 --force   # if your connection dropped; it nests one folder deeper
python plot_continuous.py results/HalfCheetah-v5
```

A quick local run on CPU: `python ppo.py --variant ppo --seed 0 --steps 50000 --device cpu`.

Pinned versions (same as the other projects): torch 2.16.0, numpy 2.5.5, gymnasium 1.4.0, Python 3.12, T4.

## Cost and time

Each CartPole run took about 0.5–1 minute. Experiment 1: 7.4 GPU-container-minutes (about $0.07 GPU-only) plus 1.7 CPU-minutes. Experiment 2: 5.4 GPU-minutes (about $0.05) plus 2.2 CPU-minutes. Pendulum (stage 2) used CPU containers only: about 3–5 minutes per run, 90 container-minutes for the main 20 runs and 20 for the 5 grad-clipping runs. HalfCheetah: 8–11 minutes per run on CPU, about 280 container-minutes for all 30 runs. The Modal dashboard has the real bill.

## Files

```
ppo.py                 PPO, GAE, clipped objective, per-update diagnostics (KL, clip fraction, entropy, explained variance)
modal_ppo.py           Modal runner (--variants, --lr, --epochs, --tag); also runs the Stable-Baselines3 reference
plot_results.py        returns, KL and clip-fraction curves, plus a per-seed figure
ppo_continuous.py      stage 2: Gaussian policy, observation normalisation, reward scaling
modal_ppo_continuous.py  Modal runner for stage 2 (CPU containers; also the Stable-Baselines3 + VecNormalize reference)
plot_continuous.py     Pendulum curves (return, policy std, KL) plus a per-seed figure
results/CartPole-v1/             experiment 1, raw per-seed JSON per variant
results/CartPole-v1_lr1e-3_ep10/ experiment 2
results/Pendulum-v1/             stage 2, 5 seeds per variant
results/HalfCheetah-v5/          stage 3, 10 seeds for ppo and noobs, 5 for norew and sb3
results/_smoke/                  short test runs (5,000 steps CartPole, 20,480 steps Pendulum and HalfCheetah); not results
```

## Next

- Render the policies (including a HalfCheetah break-away run against a typical one) with the other videos at the end.
- If worth the time: more seeds for `norew` and `sb3`, or a longer budget, to see whether the plateaued runs ever break away.
- Find out what is left of the unscaled-reward slowdown on Pendulum once gradient clipping is removed.
- Separate learning rate from epochs in the aggressive setting.
- Try the same collapse test with a smaller `noclip` learning rate, to see whether clipping matters at moderate step sizes.
