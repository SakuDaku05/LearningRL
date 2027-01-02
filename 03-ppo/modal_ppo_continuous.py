"""
Run ppo_continuous.py on Modal: one CPU container per (variant, seed), all in parallel.
Variants: ppo, noobs, norew (mine) and sb3 (Stable-Baselines3 with VecNormalize, hyperparameters matched).
CPU containers: the networks are tiny, a GPU never sped up the earlier projects.
Results go to ./results/<env><tag>/<variant>/seed<k>.json and to the Modal Volume "rl-runs".

    python -m modal run --detach modal_ppo_continuous.py                                      # 4 variants x seeds 0,1,2 on Pendulum-v1
    python -m modal run --detach modal_ppo_continuous.py --steps 20000 --seeds 0 --variants ppo,sb3   # smoke test
    python -m modal volume get rl-runs /ppo_Pendulum-v1 results/Pendulum-v1 --force           # fetch if your connection dropped
"""
import json
import os

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", "numpy==2.5.5", "gymnasium[mujoco]==1.4.0")   # same pins as the earlier projects; [mujoco] for HalfCheetah
    .add_local_python_source("ppo_continuous")
)
sb3_image = modal.Image.debian_slim(python_version="3.12").pip_install("stable-baselines3", "torch", "gymnasium[mujoco]")

app = modal.App("rl-practice-ppo-continuous")
runs = modal.Volume.from_name("rl-runs", create_if_missing=True, version=2)


def _save(res, env_id, variant, seed, steps, tag=""):
    tag = f"ppo_{env_id}{tag}" + (f"_{steps}steps" if steps else "")
    os.makedirs(f"/runs/{tag}/{variant}", exist_ok=True)
    with open(f"/runs/{tag}/{variant}/seed{seed}.json", "w") as f:
        json.dump(res, f)
    runs.commit()


@app.function(image=image, cpu=2, timeout=2 * 3600, volumes={"/runs": runs})
def train(env_id: str, variant: str, seed: int, steps: int, extra: dict, tag: str):
    import ppo_continuous
    res = ppo_continuous.run(env_id, variant, seed, "cpu", **({"total_steps": steps} if steps else {}), **extra)
    _save(res, env_id, variant, seed, steps, tag)
    return res


@app.function(image=sb3_image, cpu=2, timeout=2 * 3600, volumes={"/runs": runs})
def train_sb3(env_id: str, seed: int, steps: int, extra: dict, tag: str):
    import platform
    import time

    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    steps_eff = steps or {"HalfCheetah-v5": 1_000_000}.get(env_id, 500_000)   # keep in step with ENV_STEPS in ppo_continuous.py
    t0 = time.time()

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.cur, self.rows = [], []

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.cur.append(float(info["episode"]["r"]))     # Monitor sits below VecNormalize: raw return
            return True

        def _on_rollout_end(self):
            self.rows.append([self.num_timesteps, float(np.mean(self.cur)) if self.cur else float("nan")])
            self.cur = []

    env = VecNormalize(make_vec_env(env_id, n_envs=8, seed=seed), norm_obs=True, norm_reward=True, gamma=0.99, clip_obs=10.0, clip_reward=10.0)
    lr0 = extra.get("lr", 3e-4)
    # rollout batch = 8 envs * 256 steps = 2048; mine uses 32 minibatches -> 64 samples per minibatch
    cfg = dict(n_steps=256, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
               ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, lr0=lr0)
    model = PPO("MlpPolicy", env, n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"],
                learning_rate=lambda progress: cfg["lr0"] * progress, gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
                clip_range=cfg["clip_range"], ent_coef=cfg["ent_coef"], vf_coef=cfg["vf_coef"],
                max_grad_norm=cfg["max_grad_norm"], policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh),
                seed=seed, device="cpu", verbose=0)
    cb = Log()
    model.learn(total_timesteps=steps_eff, callback=cb)

    env.training = False
    e = gym.make(env_id)
    final = []
    for k in range(20):
        o, _ = e.reset(seed=2_000_000 + seed * 1000 + k)
        done, tot = False, 0.0
        while not done:
            a, _ = model.predict(env.normalize_obs(o[None]), deterministic=True)
            o, r, term, trunc, _ = e.step(a[0])
            tot += r
            done = term or trunc
        final.append(tot)
    res = {
        "algo": "ppo_continuous", "env": env_id, "variant": "sb3", "seed": seed, "config": cfg, "device": "cpu",
        "update_columns": ["env_steps", "episode_return"], "updates": cb.rows,
        "final_eval_returns": final, "final_eval_mean": float(np.mean(final)), "final_eval_std": float(np.std(final)),
        "wall_seconds": time.time() - t0,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "gymnasium": gym.__version__,
                     "numpy": np.__version__, "stable_baselines3": sb3.__version__},
    }
    _save(res, env_id, "sb3", seed, steps, tag)
    return res


@app.local_entrypoint()
def main(env: str = "Pendulum-v1", variants: str = "ppo,noobs,norew,sb3", seeds: str = "0,1,2",
         steps: int = 0, lr: float = 0.0, tag: str = ""):
    extra = {"lr": lr} if lr else {}
    handles = []
    for v in variants.split(","):
        for s in seeds.split(","):
            if v == "sb3":
                handles.append(train_sb3.spawn(env, int(s), steps, extra, tag))
            else:
                handles.append(train.spawn(env, v, int(s), steps, extra, tag))
    results = [h.get() for h in handles]
    root = os.path.join("results", f"{env}{tag}" + (f"_{steps}steps" if steps else ""))
    for r in results:
        d = os.path.join(root, r["variant"])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"seed{r['seed']}.json"), "w") as f:
            json.dump(r, f)
        print(f"{r['variant']:>6} seed {r['seed']}: final greedy eval {r['final_eval_mean']:.1f} +/- "
              f"{r['final_eval_std']:.1f}  ({r['wall_seconds'] / 60:.1f} min, {len(r['updates'])} updates)")
    print(f"\ncontainer time: {sum(r['wall_seconds'] for r in results) / 60:.1f} min on 2-CPU containers. "
          "The Modal dashboard has the real bill.")
    print("versions (mine):", next((r["versions"] for r in results if r["variant"] != "sb3"), None))
    print("versions (sb3): ", next((r["versions"] for r in results if r["variant"] == "sb3"), None))
    print(f"saved to {root}/")
