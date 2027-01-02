"""
PPO for continuous actions (stage 2 of 03-ppo). Same algorithm as ppo.py; what changes:
  1. Policy is a Gaussian: the network outputs the mean, log-std is a free parameter (state-independent).
     log_prob / entropy are summed over action dimensions. Actions are sampled unbounded and clipped to the env's
     bounds only when stepping the env; the stored log-prob is of the UNclipped sample (so the ratio stays consistent).
  2. Running observation normalisation (mean/std of every obs seen so far, clipped to +-10).
  3. Reward scaling: divide rewards by the running std of the discounted return (not mean-shifted, so the sign and
     the reward shape are preserved). Pendulum's raw rewards reach -16 and returns about -1000, which a critic with
     unit-scale outputs handles badly.
  4. Time-limit truncation is bootstrapped from V(final obs), as in ppo.py. (Pendulum never terminates: every episode
     ends at the 200-step limit, so this matters for every single episode.)

Variants (ablate the two normalisers):
  ppo       obs norm + reward scaling
  noobs     reward scaling only
  norew     obs norm only

Run locally (CPU):  python ppo_continuous.py --variant ppo --seed 0 --steps 50000
Run on Modal:       see modal_ppo_continuous.py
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
    total_steps=500_000, num_envs=8, num_steps=256, epochs=10, minibatches=32, lr=3e-4, gamma=0.99, gae_lambda=0.95,
    clip=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, hidden=64, anneal_lr=True, norm_adv=True,
    obs_norm=True, rew_norm=True, init_log_std=0.0,
)
ENV_STEPS = {"HalfCheetah-v5": 1_000_000}      # default budget per env (others use DEFAULTS["total_steps"])
VARIANTS = {"ppo": {}, "noobs": {"obs_norm": False}, "norew": {"rew_norm": False},
            # follow-up test: does the huge un-scaled value loss hurt only because global grad-norm clipping shrinks the policy gradient too?
            "norew_nogc": {"rew_norm": False, "max_grad_norm": 1e9}}


class RunningMeanStd:
    """Streaming mean/variance (parallel/Chan update), float64."""

    def __init__(self, shape):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot


def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.constant_(l.bias, 0.0)
    return l


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden, init_log_std):
        super().__init__()
        self.actor = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(), layer(hidden, act_dim, 0.01))
        self.critic = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(), layer(hidden, hidden), nn.Tanh(), layer(hidden, 1, 1.0))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        return torch.distributions.Normal(self.actor(x), self.log_std.exp().expand(x.shape[0], -1))


@torch.no_grad()
def greedy_eval(agent, env_id, device, n_eps, seed0, norm_obs):
    """Deterministic policy (the mean action, clipped to bounds), observation stats frozen."""
    env = gym.make(env_id)
    lo, hi = env.action_space.low, env.action_space.high
    rets = []
    for k in range(n_eps):
        obs, _ = env.reset(seed=seed0 + k)
        done, total = False, 0.0
        while not done:
            x = torch.as_tensor(norm_obs(obs[None]), dtype=torch.float32, device=device)
            a = np.clip(agent.actor(x)[0].cpu().numpy(), lo, hi)
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        rets.append(total)
    env.close()
    return rets


def run(env_id="Pendulum-v1", variant="ppo", seed=0, device="cpu", **overrides):
    cfg = {**DEFAULTS, "total_steps": ENV_STEPS.get(env_id, DEFAULTS["total_steps"]), **VARIANTS[variant], **overrides}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.time()
    N, T = cfg["num_envs"], cfg["num_steps"]
    batch = N * T
    mb_size = batch // cfg["minibatches"]
    n_updates = cfg["total_steps"] // batch

    envs = [gym.make(env_id) for _ in range(N)]
    obs_raw = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(envs)]).astype(np.float64)
    obs_dim, act_dim = envs[0].observation_space.shape[0], envs[0].action_space.shape[0]
    lo, hi = envs[0].action_space.low, envs[0].action_space.high
    obs_rms, ret_rms = RunningMeanStd(obs_dim), RunningMeanStd(())
    ret_acc = np.zeros(N)          # discounted return so far in each env, used only to estimate the reward scale

    def norm_obs(x):
        if not cfg["obs_norm"]:
            return np.asarray(x, dtype=np.float64)
        return np.clip((x - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10)

    def rew_scale():
        return float(np.sqrt(ret_rms.var + 1e-8)) if cfg["rew_norm"] else 1.0

    obs_rms.update(obs_raw)
    agent = Agent(obs_dim, act_dim, cfg["hidden"], cfg["init_log_std"]).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg["lr"], eps=1e-5)

    b_obs = torch.zeros(T, N, obs_dim, device=device)
    b_act = torch.zeros(T, N, act_dim, device=device)
    b_logp = torch.zeros(T, N, device=device)
    b_rew = torch.zeros(T, N, device=device)
    b_done = torch.zeros(T, N, device=device)
    b_val = torch.zeros(T, N, device=device)

    ep_ret_run = np.zeros(N)
    finished = []
    updates = []
    env_steps = 0

    def tt(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    for u in range(n_updates):
        if cfg["anneal_lr"]:
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * (1.0 - u / n_updates)
        finished.clear()

        # ---------- 1. rollout ----------
        for t in range(T):
            x = tt(norm_obs(obs_raw))
            b_obs[t] = x
            with torch.no_grad():
                d = agent.dist(x)
                a = d.sample()
                b_logp[t] = d.log_prob(a).sum(-1)
                b_val[t] = agent.value(x)
            b_act[t] = a
            a_env = np.clip(a.cpu().numpy(), lo, hi)
            new_raw, rew_raw, done = np.zeros((N, obs_dim)), np.zeros(N), np.zeros(N)
            trunc_final = {}
            for i, e in enumerate(envs):
                o, r, term, trunc, _ = e.step(a_env[i])
                ep_ret_run[i] += r
                ret_acc[i] = ret_acc[i] * cfg["gamma"] + r
                rew_raw[i] = r
                if term or trunc:
                    if trunc and not term:
                        trunc_final[i] = o
                    finished.append(ep_ret_run[i])
                    ep_ret_run[i] = 0.0
                    o, _ = e.reset()
                    done[i] = 1.0
                new_raw[i] = o
            ret_rms.update(ret_acc)
            rew = np.clip(rew_raw / rew_scale(), -10, 10) if cfg["rew_norm"] else rew_raw.copy()
            ret_acc[done == 1.0] = 0.0
            obs_rms.update(new_raw)
            for i, o in trunc_final.items():       # time limit only: bootstrap from the value of the final state
                with torch.no_grad():
                    rew[i] += cfg["gamma"] * agent.value(tt(norm_obs(o[None]))).item()
            env_steps += N
            b_rew[t] = tt(rew)
            b_done[t] = tt(done)
            obs_raw = new_raw

        # ---------- 2. GAE ----------
        with torch.no_grad():
            next_val = agent.value(tt(norm_obs(obs_raw)))
            adv = torch.zeros(T, N, device=device)
            last = 0.0
            for t in reversed(range(T)):
                nonterm = 1.0 - b_done[t]
                nv = next_val if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg["gamma"] * nv * nonterm - b_val[t]
                last = delta + cfg["gamma"] * cfg["gae_lambda"] * nonterm * last
                adv[t] = last
            ret = adv + b_val

        f_obs, f_act, f_logp = b_obs.reshape(-1, obs_dim), b_act.reshape(-1, act_dim), b_logp.reshape(-1)
        f_adv, f_ret, f_val = adv.reshape(-1), ret.reshape(-1), b_val.reshape(-1)

        # ---------- 3. epochs of minibatch updates ----------
        kls, clipfracs, vl, ents = [], [], [], []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(batch, device=device)
            for s in range(0, batch, mb_size):
                idx = perm[s:s + mb_size]
                d = agent.dist(f_obs[idx])
                newlogp, ent = d.log_prob(f_act[idx]).sum(-1), d.entropy().sum(-1).mean()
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
                    vl.append(v_loss.item()); ents.append(ent.item())

        ev = 1.0 - ((f_ret - f_val).var() / (f_ret.var() + 1e-8)).item()
        updates.append([env_steps, float(np.mean(finished)) if finished else float("nan"), float(np.mean(kls)),
                        float(np.mean(clipfracs)), float(np.mean(ents)), float(np.mean(vl)), ev,
                        float(agent.log_std.exp().mean().item())])
        if (u + 1) % 10 == 0:
            print(f"[{variant} seed={seed}] update {u + 1:>3}/{n_updates}  steps {env_steps:>7}  "
                  f"return {updates[-1][1]:8.1f}  kl {updates[-1][2]:.4f}  std {updates[-1][7]:.3f}", flush=True)

    final = greedy_eval(agent, env_id, device, 20, 2_000_000 + seed * 1000, norm_obs)
    for e in envs:
        e.close()
    return {
        "algo": "ppo_continuous", "env": env_id, "variant": variant, "seed": seed, "config": cfg, "device": device,
        "update_columns": ["env_steps", "episode_return", "approx_kl", "clipfrac", "entropy", "value_loss",
                           "explained_var", "action_std"],
        "updates": updates,
        "final_eval_returns": final, "final_eval_mean": float(np.mean(final)), "final_eval_std": float(np.std(final)),
        "wall_seconds": time.time() - t0,
        "versions": {
            "python": platform.python_version(), "torch": torch.__version__, "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Pendulum-v1")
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
