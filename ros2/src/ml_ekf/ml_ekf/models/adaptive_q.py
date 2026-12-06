# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Ryan Rahman

import json
import math
import time
import torch
import numpy as np

from torch import nn
from pathlib import Path
from ..ekf import EKF, AugServoArmModel, ServoArmModel
from .model_abstract import FEATURES, load_splits, label, feature_row, features_from_b1aug, run_b1, run_b1aug, score, score_filters, common_args

# Adaptive-Q (Ryan Rahman): B1-aug whose disturbance noise q_d is set every step by a small network.
# B3 / B4 change the MEAN of the prediction (they add the missing acceleration); Adaptive-Q only changes how
# UNSURE the filter is about the disturbance d, so the sensor can pull d harder when the model is likely wrong.
# Uses the same features, labels, B1 / B1-aug baselines and scores as B3 / B4 (model_abstract.py).
#
#   ros2 run ml_ekf adaptive_q --data <repo>/dataset/one_joint_dataset
#   live:  estimators:=b1,b1aug,adaptive_q   (estimator.py kind adaptive_q, loads adaptive_q.pt)

# ******************************************** #
#  *************** Network ******************* #
# ******************************************** #
class NoiseNet(nn.Module):
    # features (10) -> log(q_d / q_d of B1-aug), bounded to +-6 (a factor of e^6 ~ 400 either way)
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(len(FEATURES), hidden), nn.Tanh(), nn.Linear(hidden, 1))

        # Start exactly at B1-aug: last layer at zero -> log factor 0 -> q_d unchanged
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return 6.0 * torch.tanh(self.layers(x).squeeze(-1) / 6.0)

# ******************************************** #
#  *************** Training ****************** #
# ******************************************** #
def training_pairs(runs, q, R):
    # Inputs: B1-aug features at step k. Target: the change of the missing acceleration from step k to k+1,
    # in units of B1-aug's random-walk std sqrt(q_d dt). A random walk says Var(d[k+1] - d[k]) = q_d dt,
    # so the network learns how much bigger / smaller that variance really is at each step.
    # The true state is only used here, through label(), never as an input.
    nominal = ServoArmModel()
    inputs = []
    targets = []

    for run in runs:
        X = features_from_b1aug(run, q, R)  # (T, 10) what B1-aug knows at each step
        a = label(run, nominal)  # (T,) missing acceleration [rad/s^2], last one NaN
        delta = np.diff(a) / math.sqrt(q[2] * run["dt"])  # (T-1,) its change, in random-walk stds

        valid = np.isfinite(delta)
        inputs.append(X[:-1][valid])
        targets.append(delta[valid].astype(np.float32))

    return np.concatenate(inputs), np.concatenate(targets)

def train_noise_net(X_train, y_train, X_val, y_val, hidden: int, epochs: int, lr: float, seed: int):
    # Gaussian NLL of the target with variance exp(log factor); keep the weights with the best val loss
    torch.manual_seed(seed)
    net = NoiseNet(hidden)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    X = torch.from_numpy(X_train)
    y = torch.from_numpy(y_train)
    V = torch.from_numpy(X_val)
    v = torch.from_numpy(y_val)

    def nll(inputs, target):
        log_var = net(inputs)
        return 0.5 * (target.square() * torch.exp(-log_var) + log_var).mean()

    best_loss = math.inf
    best_state = None

    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(X)).split(512):
            optimizer.zero_grad()
            loss = nll(X[batch], y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()

        with torch.no_grad():
            val_loss = nll(V, v).item()

        if not math.isfinite(val_loss):
            raise ValueError("non-finite validation loss while training Adaptive-Q")

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: p.detach().clone() for k, p in net.state_dict().items()}

        print(f"  epoch {epoch:2d}  val disturbance NLL {val_loss:.4f}", flush=True)

    net.load_state_dict(best_state)
    return net.eval()

# ********************************************** #
#  ************** Filter (offline + live) ****** #
# ********************************************** #
class AdaptiveQFilter:
    """B1-aug with a learned q_d. Same interface as ekf.EKF for the live node: predict(r_sub) every step,
    update(z) when a reading came, finish() when it did not; .x / .P. The offline replay uses this same class,
    so offline and live are the same filter."""

    def __init__(self, net, mu, sd, q, R: float, scale: float, dt: float, x0=(0.0, 0.0, 0.0)):
        self.net = net
        self.mu = np.asarray(mu, np.float32) # feature mean (train split)
        self.sd = np.asarray(sd, np.float32) # feature std (train split)
        self.q = q # [0, q_omega, q_d] of B1-aug; q_d is the base the network multiplies
        self.scale = scale # one global factor on q_d, picked on val
        self.dt = dt
        self.f = EKF(AugServoArmModel(), dt, q, R, x0=x0)
        self.innov = 0.0 # last normalised innovation
        self.since = 0 # steps since the last reading
        self.r_prev = None # latest target of the previous step

    @property
    def x(self):
        return self.f.x

    @property
    def P(self):
        return self.f.P

    def predict(self, r_sub):
        r_sub = np.asarray(r_sub, float)

        if self.r_prev is None:
            r_prev = r_sub[0]
        else:
            r_prev = self.r_prev

        phi = feature_row(self.f.x, self.f.P, r_sub, r_prev, self.innov, self.since)

        with torch.no_grad():
            log_factor = self.net(torch.from_numpy((phi - self.mu) / self.sd)).item()

        self.f.Q[2, 2] = self.dt * self.q[2] * self.scale * math.exp(log_factor) # this step's disturbance noise
        self.f.predict(r_sub)
        self.r_prev = r_sub[-1]

    def update(self, z):
        y, S = self.f.update(float(z))
        self.innov = y / np.sqrt(S)
        self.since = 0

    def finish(self):
        self.since += 1 # no reading this step

def run_adaptive_q(d: dict, filt_args: dict):
    # Replay one recording: update with z_k if there is one, then predict k -> k+1 (same order as run_ekf)
    z0 = d["z"][np.isfinite(d["z"])][0] # first reading, same initialisation as B1-aug and B3
    f = AdaptiveQFilter(dt=d["dt"], x0=[z0, 0.0, 0.0], **filt_args)

    T = len(d["t"])
    xs = np.zeros((T, 3))
    Ps = np.zeros((T, 3, 3))

    for k in range(T):
        if np.isfinite(d["z"][k]):
            f.update(d["z"][k])
        else:
            f.finish()

        xs[k] = f.x
        Ps[k] = f.P

        if k + 1 < T:
            f.predict(d["r_sub"][k])
    return xs, Ps

def load_adaptive_q(path, x0=(0.0, 0.0, 0.0)) -> AdaptiveQFilter:
    # The live filter from a saved adaptive_q.pt (estimator.py kind adaptive_q)
    ck = torch.load(Path(path).expanduser(), weights_only=False)
    net = NoiseNet(ck["hidden"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    torch.set_num_threads(1)
    return AdaptiveQFilter(net, ck["mu"], ck["sd"], ck["q_b1aug"], ck["sigma"] ** 2, ck["scale"], ck["dt"], x0=x0)

# *************** #
# ****  main **** #
# *************** #
def main() -> None:
    ap = common_args("Train and score Adaptive-Q (learned disturbance noise for B1-aug).", out="~/ml_ekf_runs/adaptive_q", lr=1e-3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.set_defaults(epochs=20)
    a = ap.parse_args()

    torch.set_num_threads(1) # tiny network, one row at a time
    data = Path(a.data).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    q_aug = [0.0, a.q_omega, a.q_d] # B1-aug's tuned noise; q_d is the base the network scales
    R = a.sigma ** 2 # sensor noise variance

    splits = load_splits(data)
    print("[adaptive_q] runs: " + ", ".join(f"{s} {len(v)}" for s, v in splits.items()), flush=True)
    dt = splits["train"][0]["dt"]

    # Features + targets (train / val), normalisation from train only
    t0 = time.time()
    X_train, y_train = training_pairs(splits["train"], q_aug, R)
    X_val, y_val = training_pairs(splits["val"], q_aug, R)
    mu = X_train.mean(0)
    sd = X_train.std(0) + 1e-6
    print(f"[adaptive_q] {len(X_train)} train / {len(X_val)} val steps ({time.time() - t0:.0f} s)", flush=True)

    net = train_noise_net(((X_train - mu) / sd).astype(np.float32), y_train,
                          ((X_val - mu) / sd).astype(np.float32), y_val, a.hidden, a.epochs, a.lr, a.seed)

    # The target is only a proxy for d, so pick one global factor on q_d by the real filter's val NLL
    val_nll = {}
    for scale in (0.1, 1.0, 10.0):
        args = {"net": net, "mu": mu, "sd": sd, "q": q_aug, "R": R, "scale": scale}
        ss = []
        for d in splits["val"]:
            ss.append(score(*run_adaptive_q(d, args), d, a.skip))
        val_nll[scale] = float(np.mean([s["nll"] for s in ss]))
        print(f"  val scale {scale:g}: NLL {val_nll[scale]:.3f}", flush=True)
    scale = min(val_nll, key=val_nll.get)
    print(f"[adaptive_q] scale {scale:g}", flush=True)

    filt_args = {"net": net, "mu": mu, "sd": sd, "q": q_aug, "R": R, "scale": scale}

    # Same table as B3 / B4 (B1 uses the agreed q_omega_b1 = 562)
    filters = []
    filters.append(("B1", lambda d: run_b1(d, a.q_omega_b1, R)))
    filters.append(("B1-aug", lambda d: run_b1aug(d, q_aug, R)))
    filters.append(("Adapt-Q", lambda d: run_adaptive_q(d, filt_args)))

    t1 = time.time()
    run_adaptive_q(splits["test"][0], filt_args)
    ms = 1e3 * (time.time() - t1) / len(splits["test"][0]["t"])
    print(f"[adaptive_q] {ms:.3f} ms per filter step", flush=True)

    results = score_filters(splits, filters, a.skip)

    torch.save({"state_dict": net.state_dict(), "hidden": a.hidden, "features": FEATURES, "mu": mu, "sd": sd,
                "q_b1aug": q_aug, "sigma": a.sigma, "scale": scale, "dt": dt}, out / "adaptive_q.pt")
    (out / "results.json").write_text(json.dumps({"args": vars(a), "scale": scale, "val_nll": val_nll,
                                                  "ms_per_step": ms, "results": results}, indent=1))
    print(f"\n[adaptive_q] saved {out / 'adaptive_q.pt'} and {out / 'results.json'}")

if __name__ == "__main__":
    main()
