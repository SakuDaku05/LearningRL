"""
Run dqn.py on Modal GPUs, one container per seed, all seeds in parallel. Results are written to ./results/<env>/seed<k>.json.

    python -m modal run modal_dqn.py                                   # CartPole-v1, seeds 0,1,2
    python -m modal run modal_dqn.py --env LunarLander-v3 --seeds 0,1,2
    python -m modal run modal_dqn.py --steps 3000 --seeds 0            # quick smoke test (cents)
    python -m modal run modal_dqn.py --device cpu                      # same code on the container's CPU, to compare speed

Then:  python plot_results.py
Use --detach so the run keeps going on Modal even if your laptop's network drops (it happened once):
    python -m modal run --detach modal_dqn.py
Each seed also saves to the Modal Volume "rl-runs"; fetch with:
    python -m modal volume get rl-runs /CartPole-v1 results/        (add --force to overwrite)
"""
import json
import os

import modal

GPU = os.environ.get("RL_GPU", "T4")
GPU_RATE = {"T4": 0.000150, "L4": 0.000206}   # $/s, modal.com/pricing as used in modal_vla.py (GPU only; CPU/mem extra)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("swig", "build-essential")        # needed to build box2d (LunarLander)
    # versions resolved by the first smoke test (2026-12-27); pinned so later runs are comparable
    .pip_install("torch==2.16.0", "numpy==2.5.5", "gymnasium[box2d]==1.4.0")
    .add_local_python_source("dqn")
)
app = modal.App("rl-practice-dqn")
runs = modal.Volume.from_name("rl-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, timeout=3 * 3600, volumes={"/runs": runs})
def train(env_id: str, seed: int, steps: int, device: str):
    import dqn
    res = dqn.run(env_id, seed, device, **({"total_steps": steps} if steps else {}))
    # save inside Modal too, so the result survives if your own connection drops while the run is going
    tag = env_id + ("" if device == "cuda" else f"_{device}") + (f"_{steps}steps" if steps else "")
    os.makedirs(f"/runs/{tag}", exist_ok=True)
    with open(f"/runs/{tag}/seed{seed}.json", "w") as f:
        json.dump(res, f)
    runs.commit()
    return res


@app.local_entrypoint()
def main(env: str = "CartPole-v1", seeds: str = "0,1,2", steps: int = 0, device: str = "cuda"):
    seed_list = [int(s) for s in seeds.split(",")]
    results = list(train.starmap([(env, s, steps, device) for s in seed_list]))
    out = os.path.join("results", env + ("" if device == "cuda" else f"_{device}"))
    os.makedirs(out, exist_ok=True)
    for r in results:
        with open(os.path.join(out, f"seed{r['seed']}.json"), "w") as f:
            json.dump(r, f)
        print(f"seed {r['seed']}: final greedy eval {r['final_eval_mean']:.1f} +/- {r['final_eval_std']:.1f}  "
              f"({r['wall_seconds'] / 60:.1f} min)")
    secs = sum(r["wall_seconds"] for r in results)
    print(f"\ntotal container time {secs / 60:.1f} min  ~ ${secs * GPU_RATE.get(GPU, 0.0002):.2f} GPU-only estimate "
          f"(check the Modal dashboard for the real bill)")
    print("versions:", results[0]["versions"])
    print(f"saved to {out}/")
