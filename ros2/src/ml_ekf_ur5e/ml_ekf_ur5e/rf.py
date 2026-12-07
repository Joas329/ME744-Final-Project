"""RF-EKF on the UR5e: B1-aug + a random forest that predicts the joint accelerations the nominal model misses.
Same method as ml_ekf's rf (1-DOF, Martin), for all 6 joints.

    ros2 run ml_ekf_ur5e rf --data ~/ml_ekf_runs/ur5e_dataset --out ~/ml_ekf_runs/ur5e_rf
    live:  ros2 launch ml_ekf_ur5e ur5e.launch.py estimators:=b1,b1aug,rf

Same job as B3 / B4 (gru_dyn), but a forest has no memory, so it sees the last `history` feature rows instead:
1. Inputs: the 55 B3 features (what a running B1-aug knows) of the last 5 steps, newest last (275 numbers).
2. Label: the 6 joint accelerations the nominal model misses (gru_dyn.labels, ground truth used only here).
3. One multi-output forest (10 trees) for the whole arm.
4. Its uncertainty, per joint: the forest's val error variance in 3 bins of that joint's tracking gap |r - theta|,
   times an adaptive factor that grows when that joint's recent innovations are too large (capped, cap on val).
   It is added to P the same way B3 adds the GRU's variance.
5. q_d re-tuned on val by NLL, then the cap. Scores on test and ood next to B1-aug, same table as gru_dyn.
Writes <out>/rf.joblib, <out>/results.json, <out>/train.log.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .gru_dyn import N, _features_job, evaluate, first_k, load_run, make_b3_class, run_filter, scores, summarize

GAP0 = 4 * N # where r - theta starts inside one 55-number feature row (after sin, cos, omega, d)


# ****************************************** #
# **************** Data ******************** #
# ****************************************** #
def history_windows(X: np.ndarray, history: int) -> np.ndarray:
    # (T, 55) -> (T, 55 * history): row k = feature rows k-history+1 .. k (newest last).
    # At the start, repeat the first row until the window fills (same as the filter).
    padded = np.pad(X, ((history - 1, 0), (0, 0)), mode="edge")
    windows = []
    for i in range(history):
        windows.append(padded[i:i + len(X)])
    return np.concatenate(windows, axis=1)


def examples(rows, history: int):
    # rows from gru_dyn._features_job: (name, phis (T, 55), labels (T, 6), k0)
    X, Y = [], []
    for _, phis, acc, _ in rows:
        idx = np.flatnonzero(np.isfinite(phis).all(1))
        P = phis[idx[0]:idx[-1] + 1] # the steps where the filter ran
        A = acc[idx[0]:idx[-1] + 1]
        W = history_windows(P, history)
        ok = np.isfinite(A).all(1)
        X.append(W[ok].astype(np.float32))
        Y.append(A[ok].astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)


# ****************************************** #
# **************** Filter ****************** #
# ****************************************** #
def make_rf_class():
    B3Filter = make_b3_class()

    class RFFilter(B3Filter):
        """B1-aug + the forest's joint accelerations (held over the step, like B3's GRU) and their variance in P.
        The offline replay and the live estimator kind rf both use this class."""

        def __init__(self, cfg, x0_theta, dt, bundle, max_scale=None):
            b = bundle
            super().__init__(cfg, b["q_omega"], b["q_d"], x0_theta, dt)
            self.forest = b["forest"]
            self.forest.n_jobs = 1 # one row at a time: parallel workers only add overhead
            self.history_len = int(b["history"])
            self.cutoffs = np.asarray(b["cutoffs"], float) # (6, 2) tracking-gap edges per joint
            self.accel_mse = np.asarray(b["accel_mse"], float) # (6, 3) val error variance per joint and bin
            self.max_scale = float(b["max_scale"] if max_scale is None else max_scale)
            self.history = deque(maxlen=self.history_len)
            self.recent_nis = deque(maxlen=int(b["nis_window"])) # recent squared normalised innovations (6 each)
            self.nis_scale = np.ones(N) # adaptive multiplier per joint, 1 = no change
            self.var = np.zeros(N)

        def predict(self, r_sub) -> None:
            r_sub = np.asarray(r_sub, float)
            row = self.features(r_sub)
            if not self.history:
                self.history.extend([row] * (self.history_len - 1)) # at startup, repeat the first row
            self.history.append(row)
            window = np.concatenate(self.history)

            # forest correction, and how much to trust it (bin by each joint's tracking gap, times the adaptive scale)
            self.a_extra = self.forest.predict(window[None, :])[0].astype(float)
            gap = np.abs(window[(self.history_len - 1) * len(row) + GAP0 + np.arange(N)])
            group = np.array([np.searchsorted(self.cutoffs[j], gap[j], side="right") for j in range(N)])
            self.var = self.nis_scale * self.accel_mse[np.arange(N), group]

            super().predict(r_sub) # B3Filter without a net: B1-aug step with a_extra added
            self.P = self.P + (self.G[:, None] * self.G[None, :]) * np.tile(self.var, 3)[None, :] * \
                np.tile(np.eye(N), (3, 3))

        def update(self, z) -> np.ndarray:
            nu = super().update(z)
            if np.isfinite(nu).any():
                # squared normalised innovations average 1 when the filter is well calibrated; if a joint's recent
                # ones are larger, the forest is off there, so inflate its noise (up to the cap)
                self.recent_nis.append(np.where(np.isfinite(nu), nu ** 2, np.nan))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m = np.nanmean(np.array(self.recent_nis), 0)
                self.nis_scale = np.clip(np.nan_to_num(m, nan=1.0), 1.0, self.max_scale)
            return nu

    return RFFilter


def load_rf(path_or_bundle, cfg: dict, x0_theta, dt: float = 0.01, max_scale=None):
    """The live/offline RF filter from a saved rf.joblib (estimator kind rf), or from the bundle dict itself."""
    b = path_or_bundle
    if not isinstance(b, dict):
        import joblib
        import sklearn
        b = joblib.load(os.path.expanduser(b))
        if b.get("sklearn_version") != sklearn.__version__:
            warnings.warn(f"forest saved with scikit-learn {b.get('sklearn_version')}, running {sklearn.__version__}")
    return make_rf_class()(cfg, x0_theta, dt, b, max_scale)


def _eval_job(args):
    path, cfg, bundle_path, max_scale = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    d = load_run(path)
    k0 = first_k(d["z"])
    f = load_rf(bundle_path, cfg, d["z"][k0], d["dt"], max_scale)
    xs, Ps, _ = run_filter(f, d, k0)
    return d["name"], scores(xs, Ps, d)


def evaluate_rf(files, cfg, bundle_path, workers, max_scale=None):
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(_eval_job, [(str(p), cfg, bundle_path, max_scale) for p in files]))


# *************** #
# ****  main **** #
# *************** #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/ml_ekf_runs/ur5e_dataset")
    ap.add_argument("--out", default="~/ml_ekf_runs/ur5e_rf")
    ap.add_argument("--config", default="")
    ap.add_argument("--q-omega", type=float, default=100.0, help="B1-aug q_omega (offline-tuned)")
    ap.add_argument("--q-d", type=float, default=3.16e6, help="B1-aug q_d (offline-tuned)")
    ap.add_argument("--q-d-grid", default="1e5,3.16e5,1e6,3.16e6", help="q_d values tried for the RF filter on val")
    ap.add_argument("--history", type=int, default=5, help="feature rows the forest sees")
    ap.add_argument("--trees", type=int, default=10, help="trees in the forest (smaller = faster live)")
    ap.add_argument("--nis-window", type=int, default=10, help="innovations averaged for the adaptive factor")
    ap.add_argument("--seed", type=int, default=42) # Martin's notebook used random_state 42
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    import joblib
    import sklearn
    from sklearn.ensemble import RandomForestRegressor
    from .common import load_config
    cfg = load_config(a.config)
    data, out = Path(os.path.expanduser(a.data)), Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    split = {s: sorted((data / s).glob("*.npz")) for s in ("train", "val", "test", "ood")}
    log(f"[rf] data {data}: " + ", ".join(f"{s} {len(v)}" for s, v in split.items()) + f"; {a.workers} workers")
    t0 = time.time()

    # ** 1-2. Examples (train / val) **
    feats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for s in ("train", "val"):
            feats[s] = list(ex.map(_features_job, [(str(p), cfg, a.q_omega, a.q_d) for p in split[s]]))
    X_train, y_train = examples(feats["train"], a.history)
    X_val, y_val = examples(feats["val"], a.history)
    log(f"  {len(X_train)} train / {len(X_val)} val examples, {X_train.shape[1]} inputs ({time.time() - t0:.0f} s)")

    # ** 3. Fit the forest **
    t1 = time.time()
    forest = RandomForestRegressor(n_estimators=a.trees, max_features=0.7, min_samples_leaf=5, bootstrap=True,
                                   random_state=a.seed, n_jobs=-1)
    forest.fit(X_train, y_train)
    forest.n_jobs = 1
    err = y_val - forest.predict(X_val)
    log(f"  fitted in {time.time() - t1:.0f} s; {a.trees} trees. val accel RMSE per joint [rad/s^2]: "
        + " ".join(f"{v:.1f}" for v in np.sqrt(np.mean(err ** 2, 0)))
        + "  (no correction: " + " ".join(f"{v:.1f}" for v in np.sqrt(np.mean(y_val ** 2, 0))) + ")")

    # ** 4. Error variance per joint in 3 bins of its tracking gap |r - theta| (newest row), from val **
    gap = np.abs(X_val[:, (a.history - 1) * (X_val.shape[1] // a.history) + GAP0 + np.arange(N)])
    cutoffs = np.zeros((N, 2))
    accel_mse = np.zeros((N, 3))
    for j in range(N):
        cutoffs[j] = np.quantile(gap[:, j], [1 / 3, 2 / 3])
        g = np.searchsorted(cutoffs[j], gap[:, j], side="right")
        for b in range(3):
            accel_mse[j, b] = np.mean(err[g == b, j] ** 2) if np.any(g == b) else np.mean(err[:, j] ** 2)
    log("  val accel RMSE per gap bin (small/medium/large), per joint: "
        + "  ".join("/".join(f"{v:.0f}" for v in np.sqrt(accel_mse[j])) for j in range(N)))

    bundle = {"forest": forest, "history": a.history, "cutoffs": cutoffs, "accel_mse": accel_mse, "max_scale": 1.0,
              "nis_window": a.nis_window, "q_omega": a.q_omega, "q_d": a.q_d,
              "sklearn_version": sklearn.__version__, "joints": cfg["model"]["joints"]}
    bundle_path = out / "rf.joblib"

    # ** 5. q_d on val by NLL (adaptive factor off), then the adaptive cap on val **
    val = {}
    for qd in [float(v) for v in a.q_d_grid.split(",")]:
        bundle["q_d"] = qd
        joblib.dump(bundle, bundle_path)
        val[qd] = summarize(evaluate_rf(split["val"], cfg, str(bundle_path), a.workers))
        log(f"  val q_d {qd:.3g}: NLL {val[qd]['nll']:.3f}, angle {val[qd]['theta_deg']:.3f} deg")
    bundle["q_d"] = min(val, key=lambda q: val[q]["nll"])
    joblib.dump(bundle, bundle_path)
    cap_nll = {1.0: val[bundle["q_d"]]["nll"]}
    for cap in (3.0, 10.0, 30.0):
        cap_nll[cap] = summarize(evaluate_rf(split["val"], cfg, str(bundle_path), a.workers, cap))["nll"]
        log(f"  val cap {cap:g}: NLL {cap_nll[cap]:.3f}")
    # val uses the training servo, so adaptation barely matters there: take the largest cap within 0.05 of the best
    best = min(cap_nll.values())
    bundle["max_scale"] = max(c for c, v in cap_nll.items() if v <= best + 0.05)
    joblib.dump(bundle, bundle_path, compress=3)
    log(f"  q_d {bundle['q_d']:.3g}, adaptive cap {bundle['max_scale']:g}; saved {bundle_path} "
        f"({bundle_path.stat().st_size / 1e6:.0f} MB)")

    # ** 6. Time per filter step **
    d0 = load_run(split["test"][0])
    k0 = first_k(d0["z"])
    f = load_rf(str(bundle_path), cfg, d0["z"][k0], d0["dt"])
    t1 = time.time()
    run_filter(f, d0, k0)
    ms = 1e3 * (time.time() - t1) / (len(d0["z"]) - k0)
    log(f"  {ms:.2f} ms per filter step")

    # ** 7. Test and ood, next to B1-aug **
    results = {"q_omega": a.q_omega, "q_d_b1aug": a.q_d, "q_d_rf": bundle["q_d"], "max_scale": bundle["max_scale"],
               "ms_per_step": ms}
    lines = ["", "| split | filter | angle RMSE [deg] | speed RMSE [rad/s] | 95% cov angle | NEES arm (12) | NLL |",
             "|---|---|---|---|---|---|---|"]
    for s in ("test", "ood"):
        if not split[s]:
            continue
        r1 = evaluate(split[s], cfg, "b1aug", a.q_omega, a.q_d, None, a.workers)
        r2 = evaluate_rf(split[s], cfg, str(bundle_path), a.workers)
        s1, s2 = summarize(r1), summarize(r2)
        results[s] = {"b1aug": s1, "rf": s2, "per_run": {"b1aug": r1, "rf": r2}}
        for nm, sm in (("B1-aug", s1), ("RF", s2)):
            lines.append(f"| {s} | {nm} | {sm['theta_deg']:.2f} | {sm['omega']:.2f} | {sm['cov95_theta']:.3f} | "
                         f"{sm['nees_arm']:.1f} | {sm['nll']:.2f} |")
        lines.append(f"| {s} | change | {100 * (s2['theta_deg'] / s1['theta_deg'] - 1):+.0f}% | "
                     f"{100 * (s2['omega'] / s1['omega'] - 1):+.0f}% | | | |")
    log("\n".join(lines))
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    log(f"[rf] done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
