"""Adaptive-Q on the UR5e: B1-aug whose disturbance noise q_d is set every step, per joint, by a small network.
Same idea as ml_ekf's adaptive_q (1-DOF, Ryan Rahman), for all 6 joints.

    ros2 run ml_ekf_ur5e adaptive_q --data ~/ml_ekf_runs/ur5e_dataset --out ~/ml_ekf_runs/ur5e_adaptive_q
    live:  ros2 launch ml_ekf_ur5e ur5e.launch.py estimators:=b1,b1aug,adaptive_q

B3 / B4 (gru_dyn) change the MEAN of the prediction (they add the missing joint accelerations). Adaptive-Q only
changes how UNSURE the filter is about each joint's disturbance d, so the sensor can pull d harder when the
model is likely wrong (fast moves, big tracking gaps) and less when it is fine.

1. Inputs at step k: the same 55 numbers B3 uses (what a running B1-aug knows, from gru_dyn.B3Filter.features).
2. Target: the change of the missing acceleration of each joint from step k to k+1, in units of B1-aug's
   random-walk std sqrt(q_d dt). A random walk says Var(d[k+1] - d[k]) = q_d dt, so the network learns how much
   bigger / smaller that variance really is, per joint, at each step. Ground truth is only used here (labels()).
3. Net: 55 -> 32 (tanh) -> 6 log factors, bounded to +-6. Gaussian NLL, best val epoch kept.
4. Filter: q_d of joint j this step = q_d * scale * exp(log factor j). `scale` (one number) is picked on val by NLL.
5. Scores on test and ood next to B1-aug, same table as gru_dyn.
Writes <out>/adaptive_q.pt, <out>/results.json, <out>/train.log.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .gru_dyn import (N, _features_job, evaluate, first_k, load_run, make_b3_class, run_filter, scores,
                      summarize)


# ******************************************** #
#  *************** Network ******************* #
# ******************************************** #
def make_noise_net(n_in: int, hidden: int):
    import torch
    from torch import nn

    class NoiseNet(nn.Module):
        # features (55) -> log(q_d / q_d of B1-aug) per joint (6), bounded to +-6 (a factor of ~400 either way)
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, N))
            # start exactly at B1-aug: last layer at zero -> log factor 0 -> q_d unchanged
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)

        def forward(self, x):
            return 6.0 * torch.tanh(self.layers(x) / 6.0)

    torch.manual_seed(0)
    return NoiseNet()


# ********************************************** #
#  ************** Filter (offline + live) ****** #
# ********************************************** #
def make_adaptive_q_class():
    B3Filter = make_b3_class()

    class AdaptiveQFilter(B3Filter):
        """B1-aug (live.LiveEKF, through B3Filter without a net) with a learned q_d per joint. The offline replay
        and the live estimator kind adaptive_q both use this class."""

        def __init__(self, cfg, q_omega, q_d, x0_theta, dt, net, mu, sd, scale):
            super().__init__(cfg, q_omega, q_d, x0_theta, dt)
            self.noise_net = net
            self.mu = np.asarray(mu, np.float32) # feature mean (train split)
            self.sd = np.asarray(sd, np.float32) # feature std (train split)
            self.q_d, self.scale = q_d, scale # B1-aug's q_d is the base the network multiplies
            self.log_factor = np.zeros(N)

        def predict(self, r_sub) -> None:
            import torch
            phi = self.features(np.asarray(r_sub, float))
            with torch.no_grad():
                self.log_factor = self.noise_net(torch.from_numpy((phi - self.mu) / self.sd)).numpy().astype(float)
            d_idx = np.arange(2 * N, 3 * N) # d block of Q
            self.Q[d_idx, d_idx] = self.dt * self.q_d * self.scale * np.exp(self.log_factor) # this step's disturbance noise
            super().predict(r_sub)

    return AdaptiveQFilter


def load_adaptive_q(path: str, cfg: dict, x0_theta, dt: float = 0.01):
    """The live/offline Adaptive-Q filter from a saved adaptive_q.pt (estimator kind adaptive_q)."""
    import torch
    ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
    net = make_noise_net(ck["n_in"], ck["hidden"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    torch.set_num_threads(1)
    with torch.no_grad(): # warm torch up now, so the first live step is not slow
        net(torch.zeros(ck["n_in"]))
    return make_adaptive_q_class()(cfg, ck["q_omega"], ck["q_d"], x0_theta, dt, net, ck["mu"], ck["sd"], ck["scale"])


def _eval_job(args):
    path, cfg, model_path = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    d = load_run(path)
    k0 = first_k(d["z"])
    f = load_adaptive_q(model_path, cfg, d["z"][k0], d["dt"])
    xs, Ps, _ = run_filter(f, d, k0)
    return d["name"], scores(xs, Ps, d)


def evaluate_aq(files, cfg, model_path, workers):
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(_eval_job, [(str(p), cfg, model_path) for p in files]))


# *************** #
# ****  main **** #
# *************** #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/ml_ekf_runs/ur5e_dataset")
    ap.add_argument("--out", default="~/ml_ekf_runs/ur5e_adaptive_q")
    ap.add_argument("--config", default="")
    ap.add_argument("--q-omega", type=float, default=100.0, help="B1-aug q_omega (offline-tuned)")
    ap.add_argument("--q-d", type=float, default=3.16e6, help="B1-aug q_d (offline-tuned), the base the net scales")
    ap.add_argument("--scale-grid", default="0.1,1,10", help="global factors on q_d tried on val")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    import torch
    from torch import nn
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
    log(f"[adaptive_q] data {data}: " + ", ".join(f"{s} {len(v)}" for s, v in split.items()) + f"; {a.workers} workers")
    t0 = time.time()

    # ** 1-2. Features from a plain B1-aug run + targets (train / val) **
    feats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for s in ("train", "val"):
            feats[s] = list(ex.map(_features_job, [(str(p), cfg, a.q_omega, a.q_d) for p in split[s]]))
    dt = load_run(split["train"][0])["dt"]

    def pairs(rows):
        X, Y = [], []
        for _, phis, acc, _ in rows:
            delta = np.diff(acc, axis=0) / math.sqrt(a.q_d * dt) # (T-1, 6) change of the missing accel, in random-walk stds
            ok = np.isfinite(phis[:-1]).all(1) & np.isfinite(delta).all(1)
            X.append(phis[:-1][ok])
            Y.append(delta[ok].astype(np.float32))
        return np.concatenate(X), np.concatenate(Y)
    X_train, y_train = pairs(feats["train"])
    X_val, y_val = pairs(feats["val"])
    mu, sd = X_train.mean(0), X_train.std(0) + 1e-6
    log(f"  {len(X_train)} train / {len(X_val)} val steps, {X_train.shape[1]} inputs ({time.time() - t0:.0f} s)")
    log("  target sd per joint (1 = B1-aug's q_d is right on average): " + " ".join(f"{v:.2f}" for v in y_train.std(0)))

    # ** 3. Train: Gaussian NLL of the target with variance exp(log factor) **
    torch.manual_seed(0)
    net = make_noise_net(X_train.shape[1], a.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    X, y = torch.from_numpy(((X_train - mu) / sd).astype(np.float32)), torch.from_numpy(y_train)
    V, v = torch.from_numpy(((X_val - mu) / sd).astype(np.float32)), torch.from_numpy(y_val)

    def nll(inputs, target):
        lv = net(inputs)
        return 0.5 * (target.square() * torch.exp(-lv) + lv).mean()

    best, best_state = math.inf, None
    for ep in range(1, a.epochs + 1):
        for b in torch.randperm(len(X)).split(512):
            opt.zero_grad()
            loss = nll(X[b], y[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            vl = nll(V, v).item()
        if vl < best:
            best, best_state = vl, {k: p.detach().clone() for k, p in net.state_dict().items()}
        log(f"  epoch {ep:2d}  val NLL {vl:.4f}  (best {best:.4f})")
    net.load_state_dict(best_state)
    net.eval()
    model_path = out / "adaptive_q.pt"

    def save(scale):
        torch.save({"state_dict": net.state_dict(), "n_in": X_train.shape[1], "hidden": a.hidden, "mu": mu, "sd": sd,
                    "q_omega": a.q_omega, "q_d": a.q_d, "scale": scale, "joints": cfg["model"]["joints"]}, model_path)

    # ** 4. One global factor on q_d, picked by the real filter's val NLL (the target is only a proxy for d) **
    val = {}
    for scale in [float(s) for s in a.scale_grid.split(",")]:
        save(scale)
        val[scale] = summarize(evaluate_aq(split["val"], cfg, str(model_path), a.workers))
        log(f"  val scale {scale:g}: NLL {val[scale]['nll']:.3f}, angle {val[scale]['theta_deg']:.3f} deg")
    scale = min(val, key=lambda s: val[s]["nll"])
    save(scale)
    log(f"  scale {scale:g}; saved {model_path}")

    # ** 5. Time per filter step **
    d0 = load_run(split["test"][0])
    k0 = first_k(d0["z"])
    f = load_adaptive_q(str(model_path), cfg, d0["z"][k0], d0["dt"])
    t1 = time.time()
    run_filter(f, d0, k0)
    ms = 1e3 * (time.time() - t1) / (len(d0["z"]) - k0)
    log(f"  {ms:.2f} ms per filter step")

    # ** 6. Test and ood, next to B1-aug **
    results = {"q_omega": a.q_omega, "q_d": a.q_d, "scale": scale, "ms_per_step": ms}
    lines = ["", "| split | filter | angle RMSE [deg] | speed RMSE [rad/s] | 95% cov angle | NEES arm (12) | NLL |",
             "|---|---|---|---|---|---|---|"]
    for s in ("test", "ood"):
        if not split[s]:
            continue
        r1 = evaluate(split[s], cfg, "b1aug", a.q_omega, a.q_d, None, a.workers)
        r2 = evaluate_aq(split[s], cfg, str(model_path), a.workers)
        s1, s2 = summarize(r1), summarize(r2)
        results[s] = {"b1aug": s1, "adaptive_q": s2, "per_run": {"b1aug": r1, "adaptive_q": r2}}
        for nm, sm in (("B1-aug", s1), ("Adaptive-Q", s2)):
            lines.append(f"| {s} | {nm} | {sm['theta_deg']:.2f} | {sm['omega']:.2f} | {sm['cov95_theta']:.3f} | "
                         f"{sm['nees_arm']:.1f} | {sm['nll']:.2f} |")
        lines.append(f"| {s} | change | {100 * (s2['theta_deg'] / s1['theta_deg'] - 1):+.0f}% | "
                     f"{100 * (s2['omega'] / s1['omega'] - 1):+.0f}% | | | |")
    log("\n".join(lines))
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    log(f"[adaptive_q] done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
