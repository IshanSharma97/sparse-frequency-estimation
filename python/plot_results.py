"""
Plot detection-error-rate vs SNR from the CSVs produced by run_monte_carlo.py.
Generates one figure per configuration in ../results/.

    python plot_results.py
"""

import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
CONFIGS = [
    ("results_N32_P32.csv", "N = 32, P = 32  (critically sampled, N = P)", "detection_vs_snr_N32.png"),
    ("results_N48_P32.csv", "N = 48, P = 32  (overcomplete, N > P)",       "detection_vs_snr_N48.png"),
]
STYLES = {
    "Projection": dict(marker="o", color="#1f77b4"),
    "LMMSE":      dict(marker="s", color="#2ca02c", linestyle="--"),
    "LASSO":      dict(marker="^", color="#d62728"),
    "MUSIC":      dict(marker="d", color="#9467bd"),
}


def load(path):
    with open(path) as fh:
        r = csv.DictReader(fh)
        rows = list(r)
        algos = [c for c in r.fieldnames if c != "SNR_dB"]
    snr = [float(row["SNR_dB"]) for row in rows]
    data = {a: [float(row[a]) for row in rows] for a in algos}
    return snr, data


def main():
    for csv_name, title, out_name in CONFIGS:
        path = os.path.join(RESULTS, csv_name)
        if not os.path.exists(path):
            print(f"skip (missing): {csv_name}")
            continue
        snr, data = load(path)
        plt.figure(figsize=(7, 4.5))
        for algo, vals in data.items():
            plt.semilogy(snr, vals, label=algo, linewidth=1.8, markersize=6,
                         **STYLES.get(algo, {}))
        plt.xlabel("SNR (dB)")
        plt.ylabel("Detection error rate  (fraction of frequencies missed)")
        plt.title(title)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        out = os.path.join(RESULTS, out_name)
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
