"""
REINFORCE (Monte-Carlo policy gradient) from scratch, with three ways to handle the baseline.

The whole algorithm, per update:
  1. run the CURRENT policy for `batch_episodes` complete episodes
  2. for every step t, compute the discounted return-to-go  G_t = r_t + gamma * G_{t+1}
  3. advantage_t = G_t - baseline_t          (this is the only thing that differs between variants)
  4. loss = - mean( log pi(a_t | s_t) * advantage_t )     -> one gradient step, then throw the data away

Variants (--baseline):
  none   advantage = G_t                        raw returns. On CartPole every return is positive, so every
                                                action taken gets pushed up. Valid but noisy.
  mean   advantage = G_t - mean(G over batch)   a constant baseline
  value  advantage = G_t - V(s_t)               a learned critic V(s), trained with MSE on G_t
                                                (this is the actor-critic idea that PPO builds on)

Run locally (CPU):  python reinforce.py --baseline value --seed 0 --env-steps 50000 --device cpu
Run on Modal GPUs:  see modal_reinforce.py
"""
import argparse
import json
import platform
import random
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULTS = dict(env_steps=300_000, batch_episodes=8, lr=3e-3, value_lr=3e-3, gamma=0.99, hidden=128)


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


@torch.no_grad()
def greedy_eval(pi, env_id, device, n_eps, seed0):
    env = gym.make(env_id)
    rets = []
    for k in range(n_eps):
        obs, _ = env.reset(seed=seed0 + k)
        done, total = False, 0.0
        while not done:
            a = pi(torch.as_tensor(obs, dtype=torch.float32, device=device)[None]).argmax(1).item()
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        rets.append(total)
    env.close()
    return rets


def returns_to_go(rewards, gamma):
    out, g = np.zeros(len(rewards), np.float32), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def run(env_id="CartPole-v1", baseline="value", seed=0, device="cpu", **overrides):
    assert baseline in ("none", "mean", "value")
    cfg = {**DEFAULTS, **overrides}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.time()

    env = gym.make(env_id)
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n
    pi = mlp(obs_dim, n_act, cfg["hidden"]).to(device)
    v = mlp(obs_dim, 1, cfg["hidden"]).to(device) if baseline == "value" else None
    opt = torch.optim.Adam(pi.parameters(), lr=cfg["lr"])
    vopt = torch.optim.Adam(v.parameters(), lr=cfg["value_lr"]) if v is not None else None

    env_steps, ep_counter = 0, 0
    updates = []  # one row per gradient update
    while env_steps < cfg["env_steps"]:
        # ---- 1. collect complete episodes with the current policy ----
        S, A, G, ep_rets = [], [], [], []
        for _ in range(cfg["batch_episodes"]):
            o, _ = env.reset(seed=seed * 100_000 + ep_counter)
            ep_counter += 1
            obs_l, act_l, rew_l, done = [], [], [], False
            while not done:
                with torch.no_grad():
                    logits = pi(torch.as_tensor(o, dtype=torch.float32, device=device)[None])
                a = torch.distributions.Categorical(logits=logits).sample().item()
                o2, r, term, trunc, _ = env.step(a)
                obs_l.append(o); act_l.append(a); rew_l.append(r)
                o, done = o2, term or trunc
            # ---- 2. discounted return-to-go for every step ----
            # (a time-limit cut at 500 steps is treated as the end of the episode: a small bias, noted in the README)
            G.append(returns_to_go(rew_l, cfg["gamma"]))
            S.append(np.array(obs_l, np.float32)); A.append(np.array(act_l, np.int64))
            ep_rets.append(sum(rew_l))
            env_steps += len(rew_l)
        S = torch.as_tensor(np.concatenate(S), device=device)
        A = torch.as_tensor(np.concatenate(A), device=device)
        G = torch.as_tensor(np.concatenate(G), device=device)

        # ---- 3. advantage = return - baseline ----
        if baseline == "none":
            adv = G
        elif baseline == "mean":
            adv = G - G.mean()
        else:
            with torch.no_grad():
                adv = G - v(S).squeeze(1)

        # ---- 4. policy-gradient step ----
        logp = torch.distributions.Categorical(logits=pi(S)).log_prob(A)
        loss = -(logp * adv).mean()
        opt.zero_grad()
        loss.backward()
        gnorm = nn.utils.clip_grad_norm_(pi.parameters(), 1e9).item()   # huge max-norm: measures, does not clip
        opt.step()
        if v is not None:
            vloss = F.mse_loss(v(S).squeeze(1), G)
            vopt.zero_grad(); vloss.backward(); vopt.step()

        updates.append([env_steps, float(np.mean(ep_rets)), gnorm, float(adv.std().item())])
        if len(updates) % 20 == 0:
            print(f"[{baseline} seed={seed}] update {len(updates):>4}  steps {env_steps:>7}  "
                  f"batch return {np.mean(ep_rets):6.1f}  grad-norm {gnorm:7.2f}", flush=True)

    final = greedy_eval(pi, env_id, device, 20, seed0=2_000_000 + seed * 1000)
    env.close()
    return {
        "algo": "reinforce", "env": env_id, "baseline": baseline, "seed": seed, "config": cfg, "device": device,
        # columns: env_steps, mean undiscounted return of the batch's episodes (sampled policy), gradient norm, advantage std
        "update_columns": ["env_steps", "batch_return", "grad_norm", "adv_std"], "updates": updates,
        "final_eval_returns": final, "final_eval_mean": float(np.mean(final)), "final_eval_std": float(np.std(final)),
        "wall_seconds": time.time() - t0,
        "versions": {
            "python": platform.python_version(), "torch": torch.__version__, "gymnasium": gym.__version__,
            "numpy": np.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--baseline", default="value", choices=["none", "mean", "value"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env-steps", type=int, default=0, help="override the environment-step budget (0 = default)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="")
    a = p.parse_args()
    res = run(a.env, a.baseline, a.seed, a.device, **({"env_steps": a.env_steps} if a.env_steps else {}))
    print(f"final greedy eval over 20 episodes: {res['final_eval_mean']:.1f} +/- {res['final_eval_std']:.1f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)
