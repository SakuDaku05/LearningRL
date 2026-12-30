"""
DQN from scratch (PyTorch + Gymnasium). One file, no RL library.

Pieces to understand, in the order they appear:
  1. ReplayBuffer      - stores (s, a, r, s', terminated); sampling breaks correlation between consecutive steps
  2. QNet              - small MLP: state -> one Q-value per action
  3. epsilon-greedy    - explore early, exploit later (linear decay)
  4. target network    - a slowly-updated copy of the Q-net used to build the TD target (stabilises learning)
  5. TD update         - loss = Huber(Q(s,a), r + gamma * (1 - terminated) * max_a' Q_target(s', a'))
  6. greedy evaluation - separate episodes with epsilon = 0 (training returns are noisy because of exploration)

Run locally (CPU):   python dqn.py --env CartPole-v1 --seed 0 --steps 20000 --device cpu
Run on Modal GPUs:   see modal_dqn.py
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

# Starting points. CartPole is a quick sanity check; LunarLander is where DQN gets interesting (values are close to
# the RL-Zoo / SB3 DQN settings for these environments). They are NOT tuned, which is part of the exercise.
PRESETS = {
    "CartPole-v1": dict(
        total_steps=60_000, lr=1e-3, buffer=50_000, batch=64, gamma=0.99, learning_starts=1_000,
        train_freq=1, grad_steps=1, target_every=500, eps_decay_steps=10_000, eps_end=0.05, hidden=128,
    ),
    "LunarLander-v3": dict(
        total_steps=200_000, lr=6.3e-4, buffer=50_000, batch=128, gamma=0.99, learning_starts=5_000,
        train_freq=4, grad_steps=4, target_every=250, eps_decay_steps=24_000, eps_end=0.1, hidden=256,
    ),
}


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, rng):
        self.cap, self.rng, self.n, self.i = capacity, rng, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.nobs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.term = np.zeros(capacity, np.float32)

    def add(self, o, a, r, no, term):
        j = self.i
        self.obs[j], self.act[j], self.rew[j], self.nobs[j], self.term[j] = o, a, r, no, term
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch, device):
        idx = self.rng.integers(0, self.n, size=batch)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.obs), t(self.act), t(self.rew), t(self.nobs), t(self.term)


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
        )

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def greedy_eval(q, env_id, device, n_eps, seed0):
    env = gym.make(env_id)
    rets = []
    for k in range(n_eps):
        obs, _ = env.reset(seed=seed0 + k)
        done, total = False, 0.0
        while not done:
            a = q(torch.as_tensor(obs, dtype=torch.float32, device=device)[None]).argmax(1).item()
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        rets.append(total)
    env.close()
    return rets


def run(env_id, seed, device="cpu", **overrides):
    cfg = {**PRESETS[env_id], **overrides}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n

    q = QNet(obs_dim, n_act, cfg["hidden"]).to(device)
    tgt = QNet(obs_dim, n_act, cfg["hidden"]).to(device)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["lr"])
    buf = ReplayBuffer(cfg["buffer"], obs_dim, rng)

    total = cfg["total_steps"]
    eval_every = max(1, total // 20)
    train_eps, eval_curve, losses = [], [], []
    ep_ret, ep_len = 0.0, 0

    for step in range(1, total + 1):
        eps = max(cfg["eps_end"], 1.0 - (1.0 - cfg["eps_end"]) * step / cfg["eps_decay_steps"])
        if rng.random() < eps:
            a = int(env.action_space.sample())
        else:
            with torch.no_grad():
                a = q(torch.as_tensor(obs, dtype=torch.float32, device=device)[None]).argmax(1).item()

        nobs, r, term, trunc, _ = env.step(a)
        # store `term` only: a time-limit truncation is not a real end of the task, so we still bootstrap through it
        buf.add(obs, a, r, nobs, float(term))
        obs = nobs
        ep_ret += r
        ep_len += 1
        if term or trunc:
            train_eps.append([step, ep_ret, ep_len])
            obs, _ = env.reset()
            ep_ret, ep_len = 0.0, 0

        if step >= cfg["learning_starts"] and step % cfg["train_freq"] == 0:
            for _ in range(cfg["grad_steps"]):
                o, act, rew, no, tm = buf.sample(cfg["batch"], device)
                with torch.no_grad():
                    y = rew + cfg["gamma"] * (1.0 - tm) * tgt(no).max(1).values
                qsa = q(o).gather(1, act[:, None]).squeeze(1)
                loss = F.smooth_l1_loss(qsa, y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                opt.step()
            if step % 1000 == 0:
                losses.append([step, loss.item(), qsa.mean().item()])

        if step % cfg["target_every"] == 0:
            tgt.load_state_dict(q.state_dict())

        if step % eval_every == 0:
            r5 = greedy_eval(q, env_id, device, 5, seed0=1_000_000 + seed * 1000)
            eval_curve.append([step, float(np.mean(r5)), float(np.std(r5))])
            recent = [e[1] for e in train_eps[-10:]]
            print(f"[{env_id} seed={seed}] step {step:>7}/{total}  eval {np.mean(r5):7.1f}  "
                  f"train(last10) {np.mean(recent) if recent else float('nan'):7.1f}  eps {eps:.2f}", flush=True)

    final = greedy_eval(q, env_id, device, 20, seed0=2_000_000 + seed * 1000)
    env.close()
    return {
        "env": env_id, "seed": seed, "config": cfg, "device": device,
        "final_eval_returns": final, "final_eval_mean": float(np.mean(final)), "final_eval_std": float(np.std(final)),
        "eval_curve": eval_curve, "train_episodes": train_eps, "loss_log": losses,
        "wall_seconds": time.time() - t0,
        "versions": {
            "python": platform.python_version(), "torch": torch.__version__, "gymnasium": gym.__version__,
            "numpy": np.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1", choices=list(PRESETS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=0, help="override total_steps (0 = preset)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="")
    a = p.parse_args()
    res = run(a.env, a.seed, a.device, **({"total_steps": a.steps} if a.steps else {}))
    print(f"final greedy eval over 20 episodes: {res['final_eval_mean']:.1f} +/- {res['final_eval_std']:.1f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)
