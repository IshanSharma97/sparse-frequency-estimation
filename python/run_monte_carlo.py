"""
Monte-Carlo detection-performance study.

For each SNR point and each estimator we report the *detection error rate*:
the average fraction of the k true frequencies that the estimator fails to
recover,

    error = mean_over_trials( |S_true \\ S_hat| / k )   in [0, 1]

which is one minus the support-recovery recall.  Lower is better.

Run:
    python run_monte_carlo.py
produces a printed table and a CSV per configuration in ../results/.
"""

import argparse
import csv
import os
import numpy as np

import signal_model as sm
import estimators as est


def detection_error(true_support, est_support, k):
    missed = len(set(true_support) - set(est_support))
    return missed / k


def run_config(N, P, M, k, snr_grid, n_trials, lasso_alpha, seed=0):
    rng = np.random.default_rng(seed)
    algos = ["Projection", "LMMSE", "LASSO", "MUSIC"]
    err = {a: np.zeros(len(snr_grid)) for a in algos}
    f = sm.make_frequencies(N)

    for si, snr in enumerate(snr_grid):
        sigma2 = sm.snr_to_sigma(snr) ** 2
        acc = {a: 0.0 for a in algos}
        for _ in range(n_trials):
            x, A, support, _ = sm.generate(N, P, k, snr, rng, f=f)
            acc["Projection"] += detection_error(support, est.projection_estimator(x, A, k), k)
            acc["LMMSE"]      += detection_error(support, est.lmmse_estimator(x, A, k, sigma2), k)
            acc["LASSO"]      += detection_error(support, est.lasso_estimator(x, A, k, lasso_alpha), k)
            acc["MUSIC"]      += detection_error(support, est.music_estimator(x, M, f, k), k)
        for a in algos:
            err[a][si] = acc[a] / n_trials
    return algos, err


def print_table(title, snr_grid, algos, err):
    print(f"\n{title}")
    print(f"{'SNR_dB':>7} | " + " | ".join(f"{a:>10}" for a in algos))
    print("-" * (10 + 13 * len(algos)))
    for si, snr in enumerate(snr_grid):
        row = " | ".join(f"{err[a][si]:>10.5f}" for a in algos)
        print(f"{snr:>7} | {row}")


def save_csv(path, snr_grid, algos, err):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["SNR_dB"] + algos)
        for si, snr in enumerate(snr_grid):
            w.writerow([snr] + [f"{err[a][si]:.6f}" for a in algos])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.05, help="LASSO regularization")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    snr_grid = [-4, -2, 0, 2, 4, 6, 8]
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)

    configs = [
        dict(N=32, P=32, M=16, k=4, tag="N32_P32"),   # critically sampled (N = P)
        dict(N=48, P=32, M=16, k=4, tag="N48_P32"),   # overcomplete (N > P)
    ]
    for c in configs:
        algos, err = run_config(c["N"], c["P"], c["M"], c["k"],
                                snr_grid, args.trials, args.alpha, args.seed)
        title = f"N={c['N']}, P={c['P']}, M={c['M']}, k={c['k']}  ({args.trials} trials)"
        print_table(title, snr_grid, algos, err)
        save_csv(os.path.join(out_dir, f"results_{c['tag']}.csv"), snr_grid, algos, err)


if __name__ == "__main__":
    main()
