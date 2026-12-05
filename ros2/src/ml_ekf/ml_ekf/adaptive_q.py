"""Adaptive-Q learns the process noise of the augmented EKF's disturbance random walk."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .ekf import AugServoArmModel, EKF, ServoArmModel
from .model_abstract import FEATURES, feature_row, features_from_b1aug, label, load, run_b1, run_b1aug, score


class NoiseNet(nn.Module):
    """Predict log(q_d / q_d_base) from the same ten inputs as B3."""

    def __init__(self, hidden=32):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(len(FEATURES), hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))
        # Begin at the tuned B1-aug noise. Bound the variance away from zero.
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return 6.0 * torch.tanh(self.layers(x).squeeze(-1) / 6.0)


def training_pairs(runs, q, R):
    """Use true speed only to construct the disturbance-increment target."""
    inputs, increments = [], []
    nominal = ServoArmModel()
    for run in runs:
        features = features_from_b1aug(run, q, R)
        # a[k] is B3's effective missing acceleration over interval k.
        # Under a random walk, Var(d[k+1] - d[k]) = q_d[k] * dt.
        delta = np.diff(label(run, nominal)) / math.sqrt(q[2] * run["dt"])
        valid = np.isfinite(delta)
        inputs.append(features[:-1][valid])
        increments.append(delta[valid].astype(np.float32))
    return torch.from_numpy(np.concatenate(inputs)), torch.from_numpy(np.concatenate(increments))


def train(train_runs, val_runs, q, R, hidden, epochs, lr, seed):
    X, y = training_pairs(train_runs, q, R)
    V, v = training_pairs(val_runs, q, R)
    mu, sd = X.mean(0), X.std(0, unbiased=False) + 1e-6
    X, V = (X - mu) / sd, (V - mu) / sd
    torch.manual_seed(seed)
    net = NoiseNet(hidden)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    def nll(inputs, target):
        log_var = net(inputs)
        return 0.5 * (target.square() * torch.exp(-log_var) + log_var).mean()

    best_loss = math.inf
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
            raise ValueError("Non-finite validation loss during noise training")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: p.detach().clone() for k, p in net.state_dict().items()}
        print(f"epoch {epoch:2d}  val disturbance NLL {val_loss:.4f}", flush=True)
    net.load_state_dict(best_state)
    return net.eval(), mu, sd


@torch.inference_mode()
def run_adaptive_q(run, net, mu, sd, q, R, scale=1.0):
    """Replay commands and sparse angle readings with the learned diagonal Q."""
    z, commands, dt = run["z"], run["r_sub"], run["dt"]
    first_z = z[np.isfinite(z)][0]  # same offline initialization as B1-aug and B3
    ekf = EKF(AugServoArmModel(), dt, q, R, x0=[first_z, 0.0, 0.0])
    xs, Ps = np.empty((len(z), 3)), np.empty((len(z), 3, 3))
    prev_command = commands[0][0]
    innovation, since = 0.0, 0
    for k, measurement in enumerate(z):
        if np.isfinite(measurement):
            residual, variance = ekf.update(measurement)
            innovation, since = residual / np.sqrt(variance), 0
        else:
            since += 1
        xs[k], Ps[k] = ekf.x, ekf.P
        if k + 1 < len(z):
            phi = feature_row(ekf.x, ekf.P, commands[k], prev_command, innovation, since)
            log_factor = net((torch.from_numpy(phi) - mu) / sd).item()
            ekf.Q[2, 2] = dt * q[2] * scale * math.exp(log_factor)
            ekf.predict(commands[k])
            prev_command = commands[k, -1]
    return xs, Ps


def evaluate(runs, replay, skip):
    per_run = {run["name"]: score(*replay(run), run, skip) for run in runs}
    mean = {key: float(np.mean([s[key] for s in per_run.values()]))
            for key in next(iter(per_run.values()))}
    return {"mean": mean, "runs": per_run}


def tune_b1(val, R, skip):
    # With no disturbance state, B1 needs its own speed-noise density.
    scores = {}
    for q_omega in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        scores[q_omega] = evaluate(val, lambda d: run_b1(d, q_omega, R), skip)["mean"]["nll"]
    return min(scores, key=scores.get), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="~/ml_ekf_runs/dataset")
    parser.add_argument("--out", default="~/ml_ekf_runs/adaptive_q")
    parser.add_argument("--q-omega", type=float, default=10.0)
    parser.add_argument("--q-d", type=float, default=3.16e5)
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--skip", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.q_d, args.sigma, args.hidden, args.epochs, args.lr) <= 0:
        parser.error("q-d, sigma, hidden, epochs and lr must be positive")
    if min(args.q_omega, args.skip) < 0:
        parser.error("q-omega and skip must be nonnegative")

    torch.set_num_threads(1)  # small CPU network, including single-row online inference
    data, out = Path(args.data).expanduser(), Path(args.out).expanduser()
    paths = {s: sorted((data / s).glob("*.npz")) for s in ("train", "val", "test", "ood")}
    for split, files in paths.items():
        if not files:
            parser.error(f"no .npz recordings in {data / split}")
    q, R = [0.0, args.q_omega, args.q_d], args.sigma ** 2
    print("runs", {s: len(files) for s, files in paths.items()}, flush=True)
    val = [load(p) for p in paths["val"]]
    net, mu, sd = train([load(p) for p in paths["train"]], val, q, R,
                        args.hidden, args.epochs, args.lr, args.seed)

    # The disturbance is latent. Calibrate its proxy-target variance against
    # actual posterior angle/speed NLL on validation trajectories.
    val_nll = {}
    for scale in (0.1, 1.0, 10.0):
        summary = evaluate(val, lambda d: run_adaptive_q(d, net, mu, sd, q, R, scale), args.skip)
        val_nll[scale] = summary["mean"]["nll"]
        print(f"val scale {scale:g}  state NLL {val_nll[scale]:.4f}", flush=True)
    scale = min(val_nll, key=val_nll.get)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "hidden": args.hidden, "features": FEATURES,
                "mu": mu, "sd": sd, "q_b1aug": q, "sigma": args.sigma, "scale": scale},
               out / "adaptive_q.pt")

    q_b1, b1_val_nll = tune_b1(val, R, args.skip)
    results = {}
    for split in ("test", "ood"):
        runs = [load(p) for p in paths[split]]
        results[split] = {
            "B1": evaluate(runs, lambda d: run_b1(d, q_b1, R), args.skip),
            "B1-aug": evaluate(runs, lambda d: run_b1aug(d, q, R), args.skip),
            "Adaptive-Q": evaluate(runs, lambda d: run_adaptive_q(d, net, mu, sd, q, R, scale), args.skip),
        }
        for name, summary in results[split].items():
            m = summary["mean"]
            print(f"{split} {name}  angle {m['rmse_theta_deg']:.3f} deg  "
                  f"speed {m['rmse_omega']:.3f} rad/s  NLL {m['nll']:.3f}", flush=True)
    (out / "results.json").write_text(json.dumps({
        "args": vars(args), "val_nll": val_nll, "scale": scale, "q_b1": q_b1,
        "b1_val_nll": b1_val_nll, "results": results,
    }, indent=1, allow_nan=False))
    print(f"Saved checkpoint and scores to {out}")


if __name__ == "__main__":
    main()
