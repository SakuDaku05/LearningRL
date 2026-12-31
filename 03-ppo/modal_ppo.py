"""
Run ppo.py on Modal: one container per (variant, seed), everything in parallel.
Variants: ppo, noclip, lam1 (my implementation, T4 GPU container) and sb3 (Stable-Baselines3 reference, CPU container,
hyperparameters matched as closely as the library allows).
Results go to ./results/<env>/<variant>/seed<k>.json and to the Modal Volume "rl-runs".

    python -m modal run --detach modal_ppo.py                                           # 4 variants x seeds 0,1,2 on CartPole-v1
    python -m modal run --detach modal_ppo.py --steps 5000 --seeds 0 --variants ppo,sb3  # smoke test
    python -m modal volume get rl-runs /ppo_CartPole-v1 results/CartPole-v1 --force       # fetch if your connection dropped
Then:  python plot_results.py results/CartPole-v1
"""
import json
import os

import modal

GPU = os.environ.get("RL_GPU", "T4")
GPU_RATE = {"T4": 0.000150, "L4": 0.000206}   # $/s GPU only (modal.com/pricing); CPU/memory are extra

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", "numpy==2.5.5", "gymnasium==1.4.0")   # same pins as 01-dqn and 02-reinforce
    .add_local_python_source("ppo")
)
# the reference library resolves its own compatible versions; they are recorded in each result file
sb3_image = modal.Image.debian_slim(python_version="3.12").pip_install("stable-baselines3", "torch")

app = modal.App("rl-practice-ppo")
runs = modal.Volume.from_name("rl-runs", create_if_missing=True, version=2)


def _save(res, env_id, variant, seed, steps, tag=""):
    tag = f"ppo_{env_id}{tag}" + (f"_{steps}steps" if steps else "")
    os.makedirs(f"/runs/{tag}/{variant}", exist_ok=True)
    with open(f"/runs/{tag}/{variant}/seed{seed}.json", "w") as f:
        json.dump(res, f)
    runs.commit()


@app.function(image=image, gpu=GPU, timeout=2 * 3600, volumes={"/runs": runs})
def train(env_id: str, variant: str, seed: int, steps: int, device: str, extra: dict, tag: str):
    import ppo
    res = ppo.run(env_id, variant, seed, device, **({"total_steps": steps} if steps else {}), **extra)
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

    steps = steps or 200_000
    t0 = time.time()

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.cur, self.rows = [], []

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.cur.append(float(info["episode"]["r"]))
            return True

        def _on_rollout_end(self):
            self.rows.append([self.num_timesteps, float(np.mean(self.cur)) if self.cur else float("nan")])
            self.cur = []

    env = make_vec_env(env_id, n_envs=8, seed=seed)
    cfg = dict(n_steps=256, batch_size=512, n_epochs=4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
               vf_coef=0.5, max_grad_norm=0.5, lr0=extra.get("lr", 2.5e-4))
    cfg["n_epochs"] = extra.get("epochs", 4)
    model = PPO("MlpPolicy", env, n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"],
                learning_rate=lambda progress: cfg["lr0"] * progress, gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
                clip_range=cfg["clip_range"], ent_coef=cfg["ent_coef"], vf_coef=cfg["vf_coef"],
                max_grad_norm=cfg["max_grad_norm"], policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
                seed=seed, device="cpu", verbose=0)
    cb = Log()
    model.learn(total_timesteps=steps, callback=cb)

    e = gym.make(env_id)
    final = []
    for k in range(20):
        o, _ = e.reset(seed=2_000_000 + seed * 1000 + k)
        done, tot = False, 0.0
        while not done:
            a, _ = model.predict(o, deterministic=True)
            o, r, term, trunc, _ = e.step(int(a))
            tot += r
            done = term or trunc
        final.append(tot)
    res = {
        "algo": "ppo", "env": env_id, "variant": "sb3", "seed": seed, "config": cfg, "device": "cpu",
        "update_columns": ["env_steps", "episode_return"], "updates": cb.rows,
        "final_eval_returns": final, "final_eval_mean": float(np.mean(final)), "final_eval_std": float(np.std(final)),
        "wall_seconds": time.time() - t0,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "gymnasium": gym.__version__,
                     "numpy": np.__version__, "stable_baselines3": sb3.__version__},
    }
    _save(res, env_id, "sb3", seed, steps if steps != 200_000 else 0, tag)
    return res


@app.local_entrypoint()
def main(env: str = "CartPole-v1", variants: str = "ppo,noclip,lam1,sb3", seeds: str = "0,1,2",
         steps: int = 0, device: str = "cuda", lr: float = 0.0, epochs: int = 0, tag: str = ""):
    """--lr and --epochs override the defaults for every variant; --tag names the results folder (e.g. _lr1e-3_ep10)."""
    extra = {k: v for k, v in (("lr", lr), ("epochs", epochs)) if v}
    handles = []
    for v in variants.split(","):
        for s in seeds.split(","):
            if v == "sb3":
                handles.append(train_sb3.spawn(env, int(s), steps, extra, tag))
            else:
                handles.append(train.spawn(env, v, int(s), steps, device, extra, tag))
    results = [h.get() for h in handles]
    root = os.path.join("results", f"{env}{tag}" + (f"_{steps}steps" if steps else ""))
    for r in results:
        d = os.path.join(root, r["variant"])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"seed{r['seed']}.json"), "w") as f:
            json.dump(r, f)
        print(f"{r['variant']:>6} seed {r['seed']}: final greedy eval {r['final_eval_mean']:.1f} +/- "
              f"{r['final_eval_std']:.1f}  ({r['wall_seconds'] / 60:.1f} min, {len(r['updates'])} updates)")
    secs_gpu = sum(r["wall_seconds"] for r in results if r["variant"] != "sb3")
    secs_cpu = sum(r["wall_seconds"] for r in results if r["variant"] == "sb3")
    print(f"\ncontainer time: {secs_gpu / 60:.1f} min on GPU (~${secs_gpu * GPU_RATE.get(GPU, 0.0002):.2f} GPU-only) "
          f"+ {secs_cpu / 60:.1f} min on CPU. The Modal dashboard has the real bill.")
    print("versions (mine):", next((r["versions"] for r in results if r["variant"] != "sb3"), None))
    print("versions (sb3): ", next((r["versions"] for r in results if r["variant"] == "sb3"), None))
    print(f"saved to {root}/")
