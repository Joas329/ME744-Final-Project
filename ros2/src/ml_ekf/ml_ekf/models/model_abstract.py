# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Joaquin Philco <joaquinphilco@hotmail.com>

import json
import time
import torch
import argparse
import numpy as np

from torch import nn
from pathlib import Path
from ..ekf import EKF, AugServoArmModel, ServoArmModel, run_ekf

# Everything B3 (GRU) and B4 (S4D) share: data, features, labels, training loop, the corrected filter, the scores and
# the whole train -> retune -> score -> save pipeline. gru.py and s4d.py only add their network and call run_pipeline().
# A network plugs in if it has the API  net(x, state) -> (mu, log_var, state)  (x: (batch, T, features)).

Z95 = 1.959963984540054
FEATURES = ("sin_theta", "cos_theta", "omega", "d", "r_minus_theta", "r_change", "last_innov", "steps_since_meas", "log_sd_omega", "log_sd_d")

# ************************************** #
# **************** Data **************** #
# ************************************** #
def load(path, n_sub: int = 10) -> dict:
    """A recorded run, with r_sub[k, j] = the target commanded at t_k + j dt / n_sub (from the raw messages)."""
    d = np.load(path)
    out = {}

    # copy the four arrays we need out of the .npz file
    for key in ("t", "z", "theta_true", "omega_true"):
        out[key] = d[key] # t: timestamps, z: sensor readings (NaN = none), true angle and speed

    out["dt"] = float(d["dt"]) # step size (0.01 s); stored as a 0-d array in the .npz, so make it a plain float
    out["name"] = Path(path).stem # file name without folder or .npz, e.g. "steps_2000", used in the results table

    tg = d["raw_target"]
    ts = out["t"][:, None] + out["dt"] * np.arange(n_sub) / n_sub
    i = np.searchsorted(tg[:, 0], ts, side="right") - 1

    out["r_sub"] = np.where(i >= 0, tg[np.clip(i, 0, None), 1], tg[0, 1])
    return out

def load_splits(data: Path) -> dict:
    # Dataset Splitting ( We already have train/val/test/ood folders from the simulatiion, so just load them all )
    # OOD means out-of-distribution: data that differs from the conditions used during training.
    splits = {}

    for split_name in ("train", "val", "test", "ood"):
        split_directory = data.joinpath(split_name)
        file_paths = sorted(split_directory.glob("*.npz"))

        loaded_data = []
        for file_path in file_paths:
            loaded_data.append(load(file_path))

        splits[split_name] = loaded_data

    return splits

def label(d: dict, nominal: ServoArmModel) -> np.ndarray:
    # This measures and labels the real missing acceleration (the network's target), this is meant only for training targets, not for live use.
    T = len(d["t"])
    dt = d["dt"]
    a = np.full(T, np.nan)

    for k in range(T - 1):
        x, _ = nominal.step(np.array([d["theta_true"][k], d["omega_true"][k]]), d["r_sub"][k], dt)
        a[k] = (d["omega_true"][k + 1] - x[1]) / dt
    return a

def feature_row(x, P, r_sub_k, r_prev, innov, since) -> np.ndarray:
    """What the filter knows at t_k, as one feature vector (order = FEATURES).

    x --> filter state [theta, omega, d] at t_k
    P --> filter covariance (3x3) at t_k
    r_sub_k --> servo targets commanded over this step (n_sub values); [-1] = the latest
    r_prev --> latest target of the previous step
    innov --> last normalised innovation (z - theta_pred) / sqrt(S), held until the next measurement
    since --> filter steps since the last measurement (0 right after one)
    """
    return np.array([
        np.sin(x[0]), # sin(theta): gravity torque is mgl sin(theta); sin/cos avoid angle wrap jumps
        np.cos(x[0]), # cos(theta): with sin, pins down the angle smoothly
        x[1], # omega [rad/s]: torque limit and friction depend on speed
        x[2], # d [rad/s^2]: B1-aug's own running guess of the missing acceleration
        r_sub_k[-1] - x[0], # tracking error r - theta [rad]: what the servo reacts to; large = torque saturates
        r_sub_k[-1] - r_prev, # command change this step [rad]: flags a new step, when delay / lag matter most
        innov, # last measurement surprise (in std devs): recent model error and its sign
        np.log1p(since), # log(1 + steps since last reading): how stale the estimate is
        0.5 * np.log(P[1, 1]), # log std of omega: how unsure the filter is about speed
        0.5 * np.log(P[2, 2]), # log std of d: how unsure the filter is about the missing push
    ], np.float32)

def features_from_b1aug(d: dict, q, R: float) -> np.ndarray:
    # (T, F) features from a plain B1-aug run over the recording (the network's training inputs).
    z0 = d["z"][np.isfinite(d["z"])][0] # First sensor measurement, to innit the filter state. The network should not see the true state, only the filter's own estimate.

    res = run_ekf(AugServoArmModel(), d["z"], d["r_sub"], d["dt"], q, R, x0=[z0, 0.0, 0.0])

    T = len(d["t"])
    X = np.zeros((T, len(FEATURES)), np.float32)
    innov, since = 0.0, 0
    for k in range(T):
        if np.isfinite(res.innov[k]):
            innov = res.innov[k] / np.sqrt(res.S[k]) # textbook Kalman filter innovation and innovation covariance
            since = 0
        else:
            since += 1

        if k:
            r_prev = d["r_sub"][k - 1][-1]
        else:
            r_prev = d["r_sub"][0][0]

        X[k] = feature_row(res.x[k], res.P[k], d["r_sub"][k], r_prev, innov, since)
    return X

# ****************************************** #
# **************** Training **************** #
# ****************************************** #
def train_net(net, make_optimizer, X_train, y_train, X_val, y_val, epochs: int, chunk: int, device, seed: int, log=print):
    # Gaussian NLL on chunk-long pieces, keep the weights with the best val loss. Works for any net with the API above.
    # net --> a freshly built network (build it right after torch.manual_seed(seed))
    # make_optimizer --> function net -> torch optimizer (the S4D uses two learning rates, the GRU one)
    net = net.to(device)

    opt = make_optimizer(net)

    def chunks(Xs, ys): # cut every run into chunk-long pieces (NaN labels masked)
        xs, yy = [], []
        for X, y in zip(Xs, ys):
            for i in range(0, len(X) - chunk + 1, chunk // 2):
                xs.append(X[i:i + chunk])
                yy.append(y[i:i + chunk])

        return torch.tensor(np.stack(xs), device=device), torch.tensor(np.stack(yy), device=device)

    def nll(net, X, y):
        mu, lv, _ = net(X)
        m = torch.isfinite(y)
        return (0.5 * ((torch.nan_to_num(y) - mu) ** 2 * torch.exp(-lv) + lv))[m].mean()

    Xc, yc = chunks(X_train, y_train)
    Xv, yv = chunks(X_val, y_val)

    best = float("inf")
    best_state = None

    g = torch.Generator(device="cpu").manual_seed(seed) # Random number generator

    for ep in range(1, epochs + 1):
        net.train() #nn Model train() makes it ready for training

        perm = torch.randperm(len(Xc), generator=g) # Shuffle training chunk indices each epoch
        losses = []

        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = nll(net, Xc[b], yc[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        net.eval()

        with torch.no_grad():
            v = nll(net, Xv, yv).item()

        if v < best:
            best = v
            best_state = {}

            for k, t in net.state_dict().items():
                best_state[k] = t.detach().clone()

        log(f"  epoch {ep:3d}  train NLL {np.mean(losses):.3f}  val NLL {v:.3f}  (best {best:.3f})")

    net.load_state_dict(best_state)

    return net.cpu().eval()

# ********************************************** #
#  **************** EKF Filters **************** #
# ********************************************** #
class B3Model(AugServoArmModel):
    a_extra: float = 0.0

    def f(self, x, r):
        return super().f(x, r) + np.array([0.0, self.a_extra, 0.0])

def run_b3(d: dict, net, norm: dict, q, R: float) -> tuple[np.ndarray, np.ndarray]:
    # B1-aug + learned correction over one recording (B3 with the GRU, B4/B5 with the S4D):
    # each step, net(features at k-1) -> a_hat, then predict k-1 -> k and update.
    model = B3Model()
    z0 = d["z"][np.isfinite(d["z"])][0] # Initial measurement

    f = EKF(model, d["dt"], q, R, x0=[z0, 0.0, 0.0])

    T  = len(d["t"])
    dt = d["dt"]

    G = np.array([0.5 * dt * dt, dt, 0.0])

    mu_x = norm["mu"]
    sd_x = norm["sd"]
    s_y = norm["y_scale"]

    xs = np.zeros((T, 3))
    Ps = np.zeros((T, 3, 3))

    h = None # the network's memory (GRU hidden state / S4D mode state)
    innov = 0.0
    since = 0

    if np.isfinite(d["z"][0]):
        f.update(d["z"][0])

    xs[0] = f.x
    Ps[0] = f.P

    with torch.no_grad():
        for k in range(1, T):
            if k > 1:
                r_prev = d["r_sub"][k - 2][-1]
            else:
                r_prev = d["r_sub"][0][0]

            phi = feature_row(f.x, f.P, d["r_sub"][k - 1], r_prev, innov, since)

            mu, lv, h = net(torch.from_numpy((phi - mu_x) / sd_x)[None, None], h)

            model.a_extra = mu.item() * s_y
            f.predict(d["r_sub"][k - 1])
            f.P = f.P + float(torch.exp(lv).item()) * s_y**2 * np.outer(G, G) # the network's own uncertainty

            if np.isfinite(d["z"][k]):
                y, S = f.update(d["z"][k])
                innov = y / np.sqrt(S)
                since = 0
            else:
                since += 1
            xs[k] = f.x
            Ps[k] = f.P
    return xs, Ps

def run_b1aug(d: dict, q, R: float):
    z0 = d["z"][np.isfinite(d["z"])][0]
    res = run_ekf(AugServoArmModel(), d["z"], d["r_sub"], d["dt"], q, R, x0=[z0, 0.0, 0.0])
    return res.x, res.P

def run_b1(d: dict, q_omega: float, R: float):
    # Plain B1 (2-state EKF), only for the results table.
    z0 = d["z"][np.isfinite(d["z"])][0]
    res = run_ekf(ServoArmModel(), d["z"], d["r_sub"], d["dt"], [0.0, q_omega], R, x0=[z0, 0.0])
    return res.x, res.P

def score(x, P, d: dict, skip: float) -> dict[str, float]:
    k0 = int(round(skip / d["dt"]))
    x = x[k0:, :2]
    P = P[k0:, :2, :2]

    e = np.stack([x[:, 0] - d["theta_true"][k0:], x[:, 1] - d["omega_true"][k0:]], 1)
    sd = np.sqrt(np.stack([P[:, 0, 0], P[:, 1, 1]], 1))
    nees = np.einsum("ki,kij,kj->k", e, np.linalg.inv(P), e)
    nll = 0.5 * (nees + np.log(np.linalg.det(2 * np.pi * P)))
    return {"nll": float(nll.mean()), "rmse_theta_deg": float(np.degrees(np.sqrt(np.mean(e[:, 0] ** 2)))),
            "rmse_omega": float(np.sqrt(np.mean(e[:, 1] ** 2))),
            "cov95_theta": float(np.mean(np.abs(e[:, 0]) <= Z95 * sd[:, 0])),
            "cov95_omega": float(np.mean(np.abs(e[:, 1]) <= Z95 * sd[:, 1])), "nees": float(nees.mean())}

def score_filters(splits: dict, filters, skip: float) -> dict:
    """Score every filter on the test and OOD splits, print the table and the change vs B1-aug.
    Shared by run_pipeline (B3 / B4) and any model with its own loop (adaptive_q.py), so all tables match.

    splits --> load_splits() output
    filters --> list of (name, function d -> (x, P)); must include "B1-aug"
    skip --> seconds left out of the scores at the start
    returns {split: {name: {"mean": {...}, "runs": {run name: {...}}}}}
    """
    results = {}

    hdr = f"{'split':6s} {'filter':7s} {'theta [deg]':>11s} {'omega [rad/s]':>13s} {'cov95 th':>9s} {'cov95 om':>9s} {'NEES':>6s}"
    print("\n" + hdr)

    for s in ("test", "ood"):
        for filter_name, fn in filters:
            ss = []
            for d in splits[s]:
                ss.append(score(*fn(d), d, skip))

            m = {}
            for k in ss[0]:
                values = []
                for x in ss:
                    values.append(x[k])
                m[k] = float(np.mean(values))

            results.setdefault(s, {})[filter_name] = {"mean": m, "runs": {d["name"]: x for d, x in zip(splits[s], ss)}}

            print(f"{s:6s} {filter_name:7s} {m['rmse_theta_deg']:11.3f} {m['rmse_omega']:13.3f} {m['cov95_theta']:9.2f} "
                  f"{m['cov95_omega']:9.2f} {m['nees']:6.2f}", flush=True)

        b = results[s]["B1-aug"]["mean"]

        for filter_name, _ in filters:
            if filter_name in ("B1", "B1-aug"):
                continue
            g = results[s][filter_name]["mean"]
            print(f"{s:6s} {filter_name} vs B1-aug  {100 * (g['rmse_theta_deg'] / b['rmse_theta_deg'] - 1):+5.0f}% angle "
                  f"{100 * (g['rmse_omega'] / b['rmse_omega'] - 1):+5.0f}% speed")
    return results

# ****************************************** #
# **************** Pipeline **************** #
# ****************************************** #
def common_args(description: str, out: str, lr: float) -> argparse.ArgumentParser:
    # Command-line options every model has. Each model script adds its own (size of the network) on top.
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--data", default="~/ml_ekf_runs/dataset", help="folder with train/ val/ test/ ood/")
    ap.add_argument("--out", default=out)
    ap.add_argument("--q-omega", type=float, default=10.0, help="B1-aug q_omega (tuned with eval_ekf)")
    ap.add_argument("--q-d", type=float, default=3.16e5, help="B1-aug q_d (tuned with eval_ekf)")
    ap.add_argument("--q-omega-b1", type=float, default=562.0, help="B1 q_omega (tuned with eval_ekf), for the table")
    ap.add_argument("--sigma", type=float, default=0.01, help="sensor noise std [rad]")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=200, help="steps per training sequence (2 s)")
    ap.add_argument("--lr", type=float, default=lr)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=float, default=1.0, help="seconds left out of the scores at the start")
    ap.add_argument("--no-retune", action="store_true", help="keep q_d instead of re-tuning it on val")
    return ap

def run_pipeline(a, tag: str, name: str, build_net, make_optimizer, checkpoint_file: str, q_key: str, extra_ckpt: dict,
                 extra_filters=(), after_training=None):
    """Features -> train -> retune q_d on val -> score test / ood -> save. Shared by gru.py and s4d.py.

    a --> parsed arguments (common_args + the model's own)
    tag --> log prefix, e.g. "b3" / "b4"
    name --> filter name in the table, e.g. "B3" / "B4 S4D"
    build_net --> function (n_in, dt) -> fresh network (called right after torch.manual_seed(seed))
    make_optimizer --> function net -> optimizer
    checkpoint_file, q_key, extra_ckpt --> what to save: <out>/<checkpoint_file> with the tuned q under q_key, plus extra_ckpt
    extra_filters --> more (name, function d -> (x, P)) rows for the table, e.g. a trained GRU next to the S4D
    after_training --> optional function net -> None, to print something about the trained net
    """
    data = Path(a.data).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        print(f"[{tag}] using GPU {torch.cuda.get_device_name(0)}", flush=True)
        device = "cuda"
    else:
        print(f"[{tag}] using CPU", flush=True)
        device = "cpu"

    # Filter settings (q process noise)
    # q_omega: process noise on omega [(rad/s)^2/s], random unmodelled torque
    # q_d process noise on d [(rad/s^2)^2/s], how fast the missing-push estimate may change
    q_aug = [0.0, a.q_omega, a.q_d]

    R = a.sigma**2 # measurement noise variance (its the sensor's noise squared, not the filter's innovation variance)

    nominal = ServoArmModel()

    splits = load_splits(data)

    run_counts = []
    for split_name, loaded_data in splits.items():
        run_counts.append(f"{split_name} {len(loaded_data)}")

    print(f"[{tag}] runs: {', '.join(run_counts)}; device {device}", flush=True)

    dt = splits["train"][0]["dt"]

    # Begin Time
    t0 = time.time()

    feats = {}

    for split_name in ("train", "val"):
        split_features = []

        for run_data in splits[split_name]:
            split_features.append(features_from_b1aug(run_data, q_aug, R))

        feats[split_name] = split_features

    labels = {}

    for split_name in ("train", "val"):
        split_labels = []

        for run_data in splits[split_name]:
            split_labels.append(label(run_data, nominal))

        labels[split_name] = split_labels

    # Normalisation, from the TRAIN split only (val/test/ood must not leak in); saved in the checkpoint for live use
    allX = np.concatenate(feats["train"]) # every train time step in one table: (steps, 10 features)

    mu = allX.mean(0) # mean of each feature, the network sees (x - mu) / sd, roughly in [-1, 1]
    sd = allX.std(0) + 1e-6 # spread of each feature, + 1e-6 avoids dividing by zero for a constant feature
    y_scale = float(np.nanstd(np.concatenate(labels["train"]))) # spread of the missing acceleration [rad/s^2], the network learns a / y_scale (nanstd: each run's last label is NaN)

    print(f"[{tag}] features and labels ready ({time.time() - t0:.0f} s); missing acceleration std {y_scale:.1f} rad/s^2", flush=True)

    def normalize(Xs):
        normalized_features = []

        for X in Xs:
            normalized = (X - mu) / sd
            normalized = normalized.astype(np.float32)
            normalized_features.append(normalized)

        return normalized_features

    def scale(ys):
        scaled_labels = []

        for y in ys:
            scaled = y / y_scale
            scaled = scaled.astype(np.float32)
            scaled_labels.append(scaled)

        return scaled_labels

    t0 = time.time()

    # Train the network
    torch.manual_seed(a.seed)
    net = build_net(len(FEATURES), dt)

    net = train_net(net, make_optimizer,
                    normalize(feats["train"]),
                    scale(labels["train"]),
                    normalize(feats["val"]),
                    scale(labels["val"]),
                    a.epochs, a.chunk, device, a.seed)

    print(f"[{tag}] trained {sum(p.numel() for p in net.parameters())} parameters in {time.time() - t0:.0f} s", flush=True)
    norm = {"mu": mu, "sd": sd, "y_scale": y_scale}

    if after_training is not None:
        after_training(net)

    # Hyperparameter retuning: q_d is the only one that matters, and it is tuned on the val split (the other two are fixed to the B1-aug values).
    q_new = q_aug
    if not a.no_retune:
        grid = []
        for f in (1e-3, 1e-2, 1e-1, 1.0):
            grid.append(a.q_d * f)

        val_nll = [] # same criterion as eval_ekf: accurate AND honest about the uncertainty

        for qd in grid:
            ss = []
            for d in splits["val"]:
                result = run_b3(d, net, norm, [0.0, a.q_omega, qd], R)
                s = score(*result, d, a.skip)
                ss.append(s)

            nll_values = []
            for x in ss:
                nll_values.append(x["nll"])

            val_nll.append(np.mean(nll_values))

            print(f"  val q_d {qd:.3g}: NLL {val_nll[-1]:.3f}, omega RMSE {np.mean([x['rmse_omega'] for x in ss]):.3f}", flush=True)

        q_new = [0.0, a.q_omega, grid[int(np.argmin(val_nll))]]

    print(f"[{tag}] {name} uses q_omega {q_new[1]:.3g}, q_d {q_new[2]:.3g}", flush=True)

    # Filters in the table
    filters = []
    filters.append(("B1", lambda d: run_b1(d, a.q_omega_b1, R)))
    filters.append(("B1-aug", lambda d: run_b1aug(d, q_aug, R)))

    for extra in extra_filters:
        filters.append(extra)

    filters.append((name, lambda d: run_b3(d, net, norm, q_new, R)))

    # Score the filters on the test and OOD splits
    results = score_filters(splits, filters, a.skip)

    ckpt = {"state_dict": net.state_dict(), "features": FEATURES, "mu": mu, "sd": sd, "y_scale": y_scale, "q_b1aug": q_aug, q_key: q_new, "sigma": a.sigma, "dt": dt}
    ckpt.update(extra_ckpt)
    torch.save(ckpt, out / checkpoint_file)

    (out / "results.json").write_text(json.dumps({"args": vars(a), q_key: q_new, "results": results}, indent=1))

    print(f"\n[{tag}] saved {out / checkpoint_file} and {out / 'results.json'}")

    return net, norm, q_new
