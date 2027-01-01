# LearningRL

Hands-on reinforcement learning practice, one folder per project. Each algorithm is written from scratch in PyTorch, run on [Modal](https://modal.com) GPUs, and reported with several seeds and the problems hit along the way.

The goal is to build up to reinforcement learning on vision-language-action (VLA) robot policies, after an earlier project that fine-tuned SmolVLA with LoRA on LIBERO-Spatial.

## Projects

| # | Project | Status |
|---|---|---|
| 01 | [DQN from scratch](01-dqn) | CartPole and LunarLander done |
| 02 | [REINFORCE](02-reinforce) | done (baseline comparison on CartPole) |
| 03 | [PPO from scratch](03-ppo) | CartPole and Pendulum done; HalfCheetah next |
| 04 | SAC + HER on a sparse-reward task | planned |
| 05 | Group-relative advantages (GRPO / leave-one-out) | planned |
| 06 | Imitation, then RL fine-tuning on a manipulation task | planned |
| 07 | RL on a flow or diffusion policy | optional |
| 08 | RL on a VLA (SmolVLA / LIBERO) | planned |

## Conventions

- Every project runs with at least 3 seeds, and the raw per-seed results are committed.
- Library versions are pinned in the runner once a first run has resolved them.
- Modal jobs are launched detached (`modal run --detach`) and save results to a Modal Volume.
- Each project README says what the results do and do not show, and what went wrong.
