# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Martin (marflux4) <90936312+marflux4@users.noreply.github.com>

import json
import time
import joblib
import sklearn
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from ..ekf import ServoArmModel
from .model_abstract import FEATURES, load_splits, label, features_from_b1aug, run_b1, run_b1aug, score, score_filters, common_args
from .rf_live import LiveRF

# RF-EKF (Martin): B1-aug + a random forest that predicts the acceleration the nominal servo model misses.
# Same job as B3 (GRU) / B4 (S4D), but the forest has no memory, so it sees the last HISTORY feature rows instead.
# Its uncertainty: the forest's val error variance in 3 bins of the tracking gap |r - theta|, times an adaptive
# factor that grows when recent innovations are too large (capped, cap picked on val).
# Uses the same features, labels, baselines and scores as B3 / B4 (model_abstract.py); the filter is LiveRF
# (rf_live.py), so the offline replay and the live estimator (kind rf) are the same code.
#
#   ros2 run ml_ekf rf --data <repo>/dataset/one_joint_dataset
#   live:  estimators:=b1,b1aug,rf   (estimator.py kind rf, loads ~/ml_ekf_runs/rf/rf_ekf.joblib)

# ****************************************** #
# **************** Data ******************** #
# ****************************************** #
def history_windows(X, history: int):
    # (T, 10) -> (T, 10 * history): row k = feature rows k-history+1 .. k (newest last).
    # At the start, repeat the first row until the window fills (same as LiveRF).
    padded = np.pad(X, ((history - 1, 0), (0, 0)), mode="edge")

    windows = []
    for i in range(history):
        windows.append(padded[i:i + len(X)])
    return np.concatenate(windows, axis=1)

def make_examples(runs, q, R, history: int):
    # Inputs: B1-aug feature windows; target: the missing acceleration (true state used only here, via label())
    nominal = ServoArmModel()
    inputs = []
    targets = []

    for run in runs:
        X = history_windows(features_from_b1aug(run, q, R), history)
        y = label(run, nominal)
        valid = np.isfinite(y) # last step has no next speed, so no label
        inputs.append(X[valid])
        targets.append(y[valid])

    return np.concatenate(inputs), np.concatenate(targets)

# ****************************************** #
# **************** Filter ****************** #
# ****************************************** #
def run_rf(d: dict, bundle: dict, max_scale=None):
    # Replay one recording with LiveRF, in the same order as run_b3: predict k-1 -> k, then update with z_k
    z0 = d["z"][np.isfinite(d["z"])][0] # first reading, same initialisation as B1-aug and B3
    f = LiveRF(bundle, x0=[z0, 0.0, 0.0], max_scale=max_scale)

    T = len(d["t"])
    xs = np.zeros((T, 3))
    Ps = np.zeros((T, 3, 3))

    if np.isfinite(d["z"][0]):
        f.f.update(d["z"][0])
    xs[0] = f.x
    Ps[0] = f.P

    for k in range(1, T):
        f.predict(d["r_sub"][k - 1])
        if np.isfinite(d["z"][k]):
            f.update(d["z"][k])
        else:
            f.finish()
        xs[k] = f.x
        Ps[k] = f.P
    return xs, Ps

def mean_score(runs, fn, skip):
    # Mean of score() over runs, for one filter function d -> (x, P)
    ss = []
    for d in runs:
        ss.append(score(*fn(d), d, skip))

    m = {}
    for k in ss[0]:
        m[k] = float(np.mean([s[k] for s in ss]))
    return m

# *************** #
# ****  main **** #
# *************** #
def main() -> None:
    ap = common_args("Train and score the RF-EKF (random forest dynamics correction on B1-aug).", out="~/ml_ekf_runs/rf", lr=0.0)
    ap.set_defaults(seed=42) # Martin's notebook used random_state 42
    ap.add_argument("--history", type=int, default=5, help="feature rows the forest sees")
    ap.add_argument("--trees", type=int, default=10, help="trees in the forest (smaller = faster live)")
    ap.add_argument("--nis-window", type=int, default=10, help="innovations averaged for the adaptive factor")
    a = ap.parse_args()

    data = Path(a.data).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    q_aug = [0.0, a.q_omega, a.q_d] # B1-aug's tuned noise
    R = a.sigma ** 2 # sensor noise variance

    splits = load_splits(data)
    print("[rf] runs: " + ", ".join(f"{s} {len(v)}" for s, v in splits.items()), flush=True)
    dt = splits["train"][0]["dt"]

    # 1. Examples (train / val)
    t0 = time.time()
    X_train, y_train = make_examples(splits["train"], q_aug, R, a.history)
    X_val, y_val = make_examples(splits["val"], q_aug, R, a.history)
    print(f"[rf] {X_train.shape[0]} train / {X_val.shape[0]} val examples, {X_train.shape[1]} inputs ({time.time() - t0:.0f} s)", flush=True)

    # 2. Fit the forest. The notebook fitted 100 trees and kept the first 10 (val accel RMSE 32.4 vs 30.0 with 100);
    #    fitting only the 10 we keep gives an equivalent forest in a tenth of the time
    t0 = time.time()
    forest = RandomForestRegressor(n_estimators=a.trees, max_features=0.7, min_samples_leaf=5, bootstrap=True,
                                   random_state=a.seed, n_jobs=-1)
    forest.fit(X_train, y_train)
    forest.n_jobs = 1 # one row at a time in the filter
    val_error = y_val - forest.predict(X_val)
    print(f"[rf] fitted in {time.time() - t0:.0f} s; {a.trees} trees, val accel RMSE {np.sqrt(np.mean(val_error ** 2)):.1f} rad/s^2 "
          f"(no correction {np.sqrt(np.mean(y_val ** 2)):.1f})", flush=True)

    # 3. Error variance in 3 bins of the tracking gap |r - theta| (newest row), from val
    tracking_col = (a.history - 1) * len(FEATURES) + FEATURES.index("r_minus_theta")
    gap = np.abs(X_val[:, tracking_col])
    cutoffs = np.quantile(gap, [1 / 3, 2 / 3])
    groups = np.searchsorted(cutoffs, gap, side="right")

    accel_mse = np.zeros(3)
    for g in range(3):
        if np.any(groups == g):
            accel_mse[g] = np.mean(val_error[groups == g] ** 2)
        else:
            accel_mse[g] = np.mean(val_error ** 2)
    print("[rf] val accel RMSE per tracking-gap bin (small/medium/large): " + ", ".join(f"{v:.1f}" for v in np.sqrt(accel_mse)), flush=True)

    bundle = {"forest": forest, "history": a.history, "tracking_col": tracking_col, "cutoffs": cutoffs,
              "accel_mse": accel_mse, "max_scale": 1.0, "nis_window": a.nis_window, "q": q_aug, "R": R, "dt": dt,
              "sklearn_version": sklearn.__version__, "features": FEATURES}

    # 4. q_d on val by NLL (adaptive factor off), then the adaptive cap on val
    val_nll = {}
    for factor in (1e-3, 1e-2, 1e-1, 1.0):
        qd = a.q_d * factor
        bundle["q"] = [0.0, a.q_omega, qd]
        val_nll[qd] = mean_score(splits["val"], lambda d: run_rf(d, bundle), a.skip)["nll"]
        print(f"  val q_d {qd:.3g}: NLL {val_nll[qd]:.3f}", flush=True)
    best_qd = min(val_nll, key=val_nll.get)
    bundle["q"] = [0.0, a.q_omega, best_qd]

    cap_nll = {1.0: val_nll[best_qd]}
    for cap in (3.0, 10.0, 30.0):
        cap_nll[cap] = mean_score(splits["val"], lambda d: run_rf(d, bundle, max_scale=cap), a.skip)["nll"]
        print(f"  val cap {cap:g}: NLL {cap_nll[cap]:.3f}", flush=True)
    # Val uses the training servo, so adaptation barely matters there: take the largest cap within 0.05 of the best NLL
    best = min(cap_nll.values())
    best_cap = max(c for c, v in cap_nll.items() if v <= best + 0.05)
    bundle["max_scale"] = best_cap
    print(f"[rf] q_d {best_qd:.3g}, adaptive cap {best_cap:g}", flush=True)

    # 5. Time per filter step (forest + EKF)
    d0 = splits["test"][0]
    t0 = time.time()
    run_rf(d0, bundle)
    ms = 1e3 * (time.time() - t0) / len(d0["t"])
    print(f"[rf] {ms:.3f} ms per filter step", flush=True)

    # 6. Same table as B3 / B4 (B1 at the agreed q_omega_b1 = 562)
    filters = []
    filters.append(("B1", lambda d: run_b1(d, a.q_omega_b1, R)))
    filters.append(("B1-aug", lambda d: run_b1aug(d, q_aug, R)))
    filters.append(("RF", lambda d: run_rf(d, bundle, max_scale=1.0)))
    filters.append(("RF-adapt", lambda d: run_rf(d, bundle)))
    results = score_filters(splits, filters, a.skip)

    joblib.dump(bundle, out / "rf_ekf.joblib", compress=3)
    (out / "results.json").write_text(json.dumps({"args": vars(a), "q_rf": bundle["q"], "max_scale": best_cap, "val_nll": val_nll,
                                                  "cap_nll": cap_nll, "ms_per_step": ms, "results": results}, indent=1))
    print(f"\n[rf] saved {out / 'rf_ekf.joblib'} and {out / 'results.json'}")

if __name__ == "__main__":
    main()
