"""
PPO from scratch (discrete actions, PyTorch + Gymnasium). One file, no RL library.

Builds directly on 02-reinforce. What PPO adds, in the order it appears below:
  1. a critic V(s) and GAE advantages     (low-noise advantage estimates, one knob: gae_lambda)
  2. several epochs of minibatch updates on the SAME batch of data   (data is expensive, so reuse it)
  3. the clipped objective                 (what makes step 2 safe: stop pushing once the policy moved ~clip away)
  4. small extras: advantage normalisation, entropy bonus, learning-rate annealing, gradient clipping

Per update:  collect num_steps steps from each of num_envs environments -> GAE -> `epochs` passes of minibatch
steps on  L = -L_clip + vf_coef * L_value - ent_coef * entropy   -> throw the batch away.

Variants used in the experiment (see modal_ppo.py):
  ppo     the defaults below
  noclip  clip=None: plain ratio*advantage objective, same number of epochs   (what clipping protects against)
  lam1    gae_lambda=1.0: advantage = full Monte-Carlo return minus V(s)       (what GAE's bias/variance knob does)

Time limits: when an episode ends only because of the 500-step limit (truncation, not a real failure), the value of the
final state is added to the last reward, so the return is not wrongly treated as "the game ended here".

Run locally (CPU):  python ppo.py --variant ppo --seed 0 --steps 50000 --device cpu
Run on Modal GPUs:  see modal_ppo.py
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

DEFAULTS = dict(
    total_steps=200_000, num_envs=8, num_steps=256, epochs=4, minibatches=4, lr=2.5e-4, gamma=0.99, gae_lambda=0.95,
    clip=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, hidden=64, anneal_lr=True, norm_adv=True,
)
VARIANTS = {"ppo": {}, "noclip": {"clip": None}, "lam1": {"gae_lambda": 1.0}}


def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.constant_(l.bias, 0.0)
    return l


class Agent(nn.Module):
    def __init__(self, obs_dim, n_act, hidden):
        super().__init__()
        self.actor = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(), layer(hidden, n_act, 0.01))
        self.critic = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(), layer(hidden, 1, 1.0))

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        return torch.distributions.Categorical(logits=self.actor(x))


@torch.no_grad()
def greedy_eval(agent, env_id, device, n_eps, seed0):
    env = gym.make(env_id)
    rets = []
    for k in range(n_eps):
        obs, _ = env.reset(seed=seed0 + k)
        done, total = False, 0.0
        while not done:
            a = agent.actor(torch.as_tensor(obs, dtype=torch.float32, device=device)[None]).argmax(1).item()
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        rets.append(total)
    env.close()
    return rets


def run(env_id="CartPole-v1", variant="ppo", seed=0, device="cpu", **overrides):
    cfg = {**DEFAULTS, **VARIANTS[variant], **overrides}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.time()
    N, T = cfg["num_envs"], cfg["num_steps"]
    batch = N * T
    mb_size = batch // cfg["minibatches"]
    n_updates = cfg["total_steps"] // batch

    envs = [gym.make(env_id) for _ in range(N)]
    obs_np = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(envs)]).astype(np.float32)
    obs_dim, n_act = envs[0].observation_space.shape[0], envs[0].action_space.n
    agent = Agent(obs_dim, n_act, cfg["hidden"]).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg["lr"], eps=1e-5)

    b_obs = torch.zeros(T, N, obs_dim, device=device)
    b_act = torch.zeros(T, N, dtype=torch.long, device=device)
    b_logp = torch.zeros(T, N, device=device)
    b_rew = torch.zeros(T, N, device=device)
    b_done = torch.zeros(T, N, device=device)
    b_val = torch.zeros(T, N, device=device)

    ep_ret_run = np.zeros(N)
    finished = []                 # undiscounted returns of episodes that ended during the current rollout
    updates = []                  # one row per update
    env_steps = 0
    next_obs = torch.as_tensor(obs_np, device=device)

    for u in range(n_updates):
        if cfg["anneal_lr"]:
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * (1.0 - u / n_updates)
        finished.clear()

        # ---------- 1. collect a rollout with the current policy ----------
        for t in range(T):
            b_obs[t] = next_obs
            with torch.no_grad():
                d = agent.dist(next_obs)
                a = d.sample()
                b_logp[t] = d.log_prob(a)
                b_val[t] = agent.value(next_obs)
            b_act[t] = a
            a_np = a.cpu().numpy()
            new_obs, rew, done = np.zeros((N, obs_dim), np.float32), np.zeros(N, np.float32), np.zeros(N, np.float32)
            for i, e in enumerate(envs):
                o, r, term, trunc, _ = e.step(int(a_np[i]))
                ep_ret_run[i] += r
                if term or trunc:
                    if trunc and not term:     # time limit only: bootstrap from the value of the final state
                        with torch.no_grad():
                            r += cfg["gamma"] * agent.value(torch.as_tensor(o, dtype=torch.float32, device=device)[None]).item()
                    finished.append(ep_ret_run[i])
                    ep_ret_run[i] = 0.0
                    o, _ = e.reset()
                    done[i] = 1.0
                new_obs[i], rew[i] = o, r
            env_steps += N
            b_rew[t] = torch.as_tensor(rew, device=device)
            b_done[t] = torch.as_tensor(done, device=device)
            next_obs = torch.as_tensor(new_obs, device=device)

        # ---------- 2. GAE advantages ----------
        with torch.no_grad():
            next_val = agent.value(next_obs)
            adv = torch.zeros(T, N, device=device)
            last = 0.0
            for t in reversed(range(T)):
                nonterm = 1.0 - b_done[t]
                nv = next_val if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg["gamma"] * nv * nonterm - b_val[t]
                last = delta + cfg["gamma"] * cfg["gae_lambda"] * nonterm * last
                adv[t] = last
            ret = adv + b_val

        f_obs, f_act, f_logp = b_obs.reshape(-1, obs_dim), b_act.reshape(-1), b_logp.reshape(-1)
        f_adv, f_ret, f_val = adv.reshape(-1), ret.reshape(-1), b_val.reshape(-1)

        # ---------- 3. several epochs of minibatch updates on this batch ----------
        kls, clipfracs, pgl, vl, ents = [], [], [], [], []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(batch, device=device)
            for s in range(0, batch, mb_size):
                idx = perm[s:s + mb_size]
                d = agent.dist(f_obs[idx])
                newlogp, ent = d.log_prob(f_act[idx]), d.entropy().mean()
                logratio = newlogp - f_logp[idx]
                ratio = logratio.exp()
                mb_adv = f_adv[idx]
                if cfg["norm_adv"]:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                if cfg["clip"] is None:
                    pg_loss = -(ratio * mb_adv).mean()
                else:
                    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"])).mean()
                v_loss = 0.5 * ((agent.value(f_obs[idx]) - f_ret[idx]) ** 2).mean()
                loss = pg_loss + cfg["vf_coef"] * v_loss - cfg["ent_coef"] * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg["max_grad_norm"])
                opt.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - logratio).mean().item())
                    clipfracs.append(((ratio - 1).abs() > (cfg["clip"] if cfg["clip"] is not None else 0.2)).float().mean().item())
                    pgl.append(pg_loss.item()); vl.append(v_loss.item()); ents.append(ent.item())

        ev = 1.0 - ((f_ret - f_val).var() / (f_ret.var() + 1e-8)).item()    # explained variance of the critic
        updates.append([env_steps, float(np.mean(finished)) if finished else float("nan"), float(np.mean(kls)),
                        float(np.mean(clipfracs)), float(np.mean(ents)), float(np.mean(vl)), ev])
        if (u + 1) % 10 == 0:
            print(f"[{variant} seed={seed}] update {u + 1:>3}/{n_updates}  steps {env_steps:>7}  "
                  f"return {updates[-1][1]:6.1f}  kl {updates[-1][2]:.4f}  clipfrac {updates[-1][3]:.2f}", flush=True)

    final = greedy_eval(agent, env_id, device, 20, seed0=2_000_000 + seed * 1000)
    for e in envs:
        e.close()
    return {
        "algo": "ppo", "env": env_id, "variant": variant, "seed": seed, "config": cfg, "device": device,
        "update_columns": ["env_steps", "episode_return", "approx_kl", "clipfrac", "entropy", "value_loss", "explained_var"],
        "updates": updates,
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
    p.add_argument("--variant", default="ppo", choices=list(VARIANTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=0, help="override total_steps (0 = default)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="")
    a = p.parse_args()
    res = run(a.env, a.variant, a.seed, a.device, **({"total_steps": a.steps} if a.steps else {}))
    print(f"final greedy eval over 20 episodes: {res['final_eval_mean']:.1f} +/- {res['final_eval_std']:.1f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)
