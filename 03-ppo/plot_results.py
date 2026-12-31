"""PPO variants on CartPole: episode return and policy-change diagnostics (mean over seeds, band = min..max), plus a
per-seed figure. Usage: python plot_results.py [results/CartPole-v1]"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"ppo": "#0e7c86", "noclip": "#c0334d", "lam1": "#b7791f", "sb3": "#566377"}
LABELS = {"ppo": "ppo (mine)", "noclip": "no clipping", "lam1": "GAE lambda = 1", "sb3": "Stable-Baselines3"}


def col(run, name):
    cols = run["update_columns"]
    if name not in cols:
        return None
    u = np.array(run["updates"], float)
    return u[:, 0], u[:, cols.index(name)]


def on_grid(run, name, grid):
    x, y = col(run, name)
    ok = ~np.isnan(y)
    return np.interp(grid, x[ok], y[ok])


def smooth(y, k=5):
    return np.convolve(np.pad(y, (k - 1, 0), mode="edge"), np.ones(k) / k, mode="valid") if len(y) >= k else y


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("results/*"))[0]
    variants = [v for v in ("ppo", "noclip", "lam1", "sb3") if os.path.isdir(os.path.join(root, v))]
    data = {v: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, v, "seed*.json")))] for v in variants}
    budget = min(r["updates"][-1][0] for v in variants for r in data[v])
    grid = np.linspace(4000, budget * 0.98, 120)

    panels = [("episode_return", "Episode return (sampled policy, smoothed)", False),
              ("approx_kl", "Approx. KL per update (how far the policy moved)", True),
              ("clipfrac", "Fraction of samples clipped", False)]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for v in variants:
        for a, (name, title, logy) in zip(ax, panels):
            if col(data[v][0], name) is None:
                continue
            Y = np.array([smooth(on_grid(r, name, grid)) for r in data[v]])
            a.plot(grid, Y.mean(0), color=COLORS[v], lw=2.2, label=f"{LABELS[v]} ({len(Y)} seeds)")
            a.fill_between(grid, Y.min(0), Y.max(0), color=COLORS[v], alpha=0.16)
            a.set(title=title, xlabel="env steps")
            if logy:
                a.set_yscale("log")
    ax[0].legend(loc="lower right")
    fig.suptitle("PPO on " + os.path.basename(root))
    fig.tight_layout()
    png = root.rstrip("/\\") + "_curves.png"
    fig.savefig(png, dpi=130)
    print(png)

    fig2, axs = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 3.8), sharey=True)
    for a, v in zip(np.atleast_1d(axs), variants):
        for r in data[v]:
            x, y = col(r, "episode_return")
            ok = ~np.isnan(y)
            a.plot(x[ok], smooth(y[ok], 3), lw=1.4, label=f"seed {r['seed']}")
        a.axhline(500, color="grey", lw=0.8, ls="--")
        a.set(title=LABELS[v], xlabel="env steps")
    np.atleast_1d(axs)[0].set_ylabel("episode return (sampled policy)")
    np.atleast_1d(axs)[0].legend(loc="lower right")
    fig2.suptitle("PPO on " + os.path.basename(root) + ", individual seeds")
    fig2.tight_layout()
    png2 = root.rstrip("/\\") + "_per_seed.png"
    fig2.savefig(png2, dpi=130)
    print(png2)

    for v in variants:
        f = [r["final_eval_mean"] for r in data[v]]
        last = [np.nanmean([row[1] for row in r["updates"][-10:]]) for r in data[v]]
        print(f"  {v:>6}: final greedy eval per seed {[round(x, 1) for x in f]} | sampled-policy return, last 10 updates "
              f"{[round(float(x), 1) for x in last]}")


if __name__ == "__main__":
    main()
