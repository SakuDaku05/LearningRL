"""
Run reinforce.py on Modal GPUs: one container per (baseline, seed), all in parallel.
Results go to ./results/<baseline>/seed<k>.json and also to the Modal Volume "rl-runs".

    python -m modal run --detach modal_reinforce.py                          # 3 baselines x seeds 0,1,2 on CartPole-v1
    python -m modal run --detach modal_reinforce.py --env-steps 5000 --seeds 0 --baselines value   # smoke test
    python -m modal volume get rl-runs /reinforce_CartPole-v1 results/ --force   # fetch if your connection dropped

Then:  python plot_results.py
"""
import json
import os

import modal

GPU = os.environ.get("RL_GPU", "T4")
GPU_RATE = {"T4": 0.000150, "L4": 0.000206}   # $/s GPU only (see modal.com/pricing); CPU/memory are extra

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", "numpy==2.5.5", "gymnasium==1.4.0")   # same pins as 01-dqn
    .add_local_python_source("reinforce")
)
app = modal.App("rl-practice-reinforce")
runs = modal.Volume.from_name("rl-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, timeout=2 * 3600, volumes={"/runs": runs})
def train(env_id: str, baseline: str, seed: int, env_steps: int, device: str):
    import reinforce
    res = reinforce.run(env_id, baseline, seed, device, **({"env_steps": env_steps} if env_steps else {}))
    tag = f"reinforce_{env_id}" + (f"_{env_steps}steps" if env_steps else "")
    os.makedirs(f"/runs/{tag}/{baseline}", exist_ok=True)
    with open(f"/runs/{tag}/{baseline}/seed{seed}.json", "w") as f:
        json.dump(res, f)
    runs.commit()
    return res


@app.local_entrypoint()
def main(env: str = "CartPole-v1", baselines: str = "none,mean,value", seeds: str = "0,1,2",
         env_steps: int = 0, device: str = "cuda"):
    jobs = [(env, b, int(s), env_steps, device) for b in baselines.split(",") for s in seeds.split(",")]
    results = list(train.starmap(jobs))
    root = os.path.join("results", env if not env_steps else f"{env}_{env_steps}steps")
    for r in results:
        d = os.path.join(root, r["baseline"])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"seed{r['seed']}.json"), "w") as f:
            json.dump(r, f)
        print(f"{r['baseline']:>5} seed {r['seed']}: final greedy eval {r['final_eval_mean']:.1f} +/- "
              f"{r['final_eval_std']:.1f}  ({r['wall_seconds'] / 60:.1f} min, {len(r['updates'])} updates)")
    secs = sum(r["wall_seconds"] for r in results)
    print(f"\ntotal container time {secs / 60:.1f} min  ~ ${secs * GPU_RATE.get(GPU, 0.0002):.2f} GPU-only estimate "
          f"(the Modal dashboard has the real bill)")
    print("versions:", results[0]["versions"])
    print(f"saved to {root}/")
