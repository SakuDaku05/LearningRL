"""Plot greedy-eval and training-return curves (mean over seeds, band = min..max) from results/<env>/seed*.json."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def smooth(y, k=20):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    c = np.cumsum(np.insert(y, 0, 0))
    return np.concatenate([np.cumsum(y[:k - 1]) / np.arange(1, k), (c[k:] - c[:-k]) / k])


def main():
    dirs = sys.argv[1:] or sorted(d for d in glob.glob("results/*") if os.path.isdir(d))
    for d in dirs:
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "seed*.json")))]
        if not runs:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        # greedy eval: same x grid for every seed
        x = [e[0] for e in runs[0]["eval_curve"]]
        ev = np.array([[e[1] for e in r["eval_curve"]] for r in runs])
        ax[0].plot(x, ev.mean(0), label=f"mean of {len(runs)} seeds")
        ax[0].fill_between(x, ev.min(0), ev.max(0), alpha=0.25, label="min..max")
        for r in runs:
            ax[0].plot([e[0] for e in r["eval_curve"]], [e[1] for e in r["eval_curve"]], lw=0.6, alpha=0.6)
        ax[0].set(title="Greedy evaluation (5 episodes per point)", xlabel="env steps", ylabel="return")
        ax[0].legend()
        # training returns (with exploration), per seed
        for r in runs:
            s = [e[0] for e in r["train_episodes"]]
            ax[1].plot(s, smooth([e[1] for e in r["train_episodes"]]), lw=1, label=f"seed {r['seed']}")
        ax[1].set(title="Training episode return (epsilon-greedy, smoothed over 20 episodes)", xlabel="env steps")
        ax[1].legend()
        fig.suptitle(os.path.basename(d))
        fig.tight_layout()
        png = d + "_curves.png"
        fig.savefig(png, dpi=130)
        print(f"{png}")
        finals = [r["final_eval_mean"] for r in runs]
        print(f"  final greedy eval (20 eps) per seed: {[round(v, 1) for v in finals]}  mean {np.mean(finals):.1f}")


if __name__ == "__main__":
    main()
