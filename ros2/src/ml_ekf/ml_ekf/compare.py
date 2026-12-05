"""Print one table from the GRU and adaptive-Q experiments."""

import argparse
import json
import math
from pathlib import Path


def comparison(gru, adaptive):
    for setting in ("skip", "sigma", "q_omega", "q_d"):
        if gru["args"][setting] != adaptive["args"][setting]:
            raise ValueError(f"experiments use different {setting} settings")
    rows = []
    for split in ("test", "ood"):
        g, a = gru["results"][split], adaptive["results"][split]
        reference = g["B1-aug"]["runs"]
        # Early adaptive-Q files used the B4 label, which trixie now uses for S4D.
        if "Adaptive-Q" in a:
            noise = a["Adaptive-Q"]
        elif "B4" in a and {"scale", "val_nll", "q_b1"} <= adaptive.keys():
            noise = a["B4"]
        else:
            raise ValueError("expected results from the adaptive_q experiment")
        methods = [("B1", a["B1"]), ("B1-aug", g["B1-aug"]), ("B3", g["B3"]), ("Adaptive-Q", noise)]
        for _, row in methods:
            if row["runs"].keys() != reference.keys():
                raise ValueError(f"{split} run names differ between methods")
        # A matching reference replay also checks the data behind the filenames.
        baseline = a["B1-aug"]["runs"]
        if baseline.keys() != reference.keys():
            raise ValueError(f"{split} reference run names differ")
        for name, scores in reference.items():
            for metric, value in scores.items():
                if not math.isclose(value, baseline[name][metric], rel_tol=1e-7, abs_tol=1e-9):
                    raise ValueError(f"B1-aug {metric} differs on {split}/{name}")
        for method, row in methods:
            m = row["mean"]
            rows.append(f"| {split} | {method} | {m['rmse_theta_deg']:.3f} | "
                        f"{m['rmse_omega']:.3f} | {m['nll']:.3f} | {m['nees']:.2f} | "
                        f"{m['cov95_theta']:.1%} | {m['cov95_omega']:.1%} |")
    return "\n".join([
        "| Split | Filter | Angle RMSE (deg) | Speed RMSE (rad/s) | NLL | NEES | "
        "95% angle coverage | 95% speed coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gru_results", type=Path)
    parser.add_argument("adaptive_q_results", type=Path)
    args = parser.parse_args()
    try:
        files = [args.gru_results, args.adaptive_q_results]
        print(comparison(*(json.loads(path.expanduser().read_text()) for path in files)))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
