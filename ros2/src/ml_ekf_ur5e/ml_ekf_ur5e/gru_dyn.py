"""B3 on the UR5e: a GRU dynamics correction on top of B1-aug, for all 6 joints. Same recipe as ml_ekf's gru_dyn (1-DOF).

    ros2 run ml_ekf_ur5e gru_dyn --data ~/ml_ekf_runs/ur5e_dataset --out ~/ml_ekf_runs/ur5e_gru

1. Label (training only): a[k] (6,) = (omega_true[k+1] - nominal step from the TRUE state at k) / dt, the joint
   accelerations the nominal model missed over step k -> k+1. Ground truth is used only here, never as an input.
2. Inputs at step k: what a running B1-aug filter knows at t_k, per joint: sin/cos theta, omega, d, target - theta,
   target change, last normalised innovation, log sd of omega and d; plus steps since the last sample. 55 numbers.
3. One GRU (hidden 64) for the whole arm -> 6 means + 6 log variances, Gaussian NLL on 200-step chunks of the
   train runs; the weights with the best val loss are kept.
4. Filter (B3): B1-aug whose omega' gets + a_hat each step, with the GRU's variance added to P. q_d is re-tuned
   on val (the GRU now explains part of what d used to).
5. Scores on test and ood: angle / speed RMSE per joint, NEES, B1-aug and B3 side by side.

The filter is live.LiveEKF (the same one the ROS estimator runs), so offline and live B3 are the same code:
B3Filter below is also the estimator node's "gru" kind.
Writes <out>/gru.pt (weights + scaling + settings), <out>/results.json, <out>/train.log.

B4 (S4D instead of the GRU) is the same script with --net s4d (network in s4d_net.py):

    ros2 run ml_ekf_ur5e gru_dyn --net s4d --data ~/ml_ekf_runs/ur5e_dataset --out ~/ml_ekf_runs/ur5e_s4d

which writes <out>/s4d.pt; the estimator node runs it as kind "s4d".
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N = 6
Z95 = 1.959963984540054


# ---------------------------------------------------------------- filter + features (shared with the live node)

def _live():
    from .live import LiveEKF
    return LiveEKF


def make_b3_class():
    LiveEKF = _live()

    class B3Filter(LiveEKF):
        """B1-aug (live.LiveEKF) + an optional GRU that adds its predicted joint accelerations before each step.
        Without a net it is plain B1-aug that also produces the GRU's input features (for training)."""

        def __init__(self, cfg, q_omega, q_d, x0_theta, dt=0.01, net=None, norm=None):
            super().__init__(cfg, "b1aug", q_omega, q_d, x0_theta=x0_theta, dt=dt)
            self.net, self.norm = net, norm
            self.h = None
            self.innov = np.zeros(N)
            self.since = 0
            self.r_prev = np.asarray(x0_theta, float).copy()
            self.G = np.r_[np.full(N, 0.5 * dt * dt), np.full(N, dt), np.zeros(N)]
            self.last_phi = None
            self.last_var = np.zeros(N)

        def features(self, r_sub) -> np.ndarray:
            x, P, n = self.x, self.P, N
            q, w, d = x[:n], x[n:2 * n], x[2 * n:]
            sd = np.sqrt(np.diag(P))
            r = r_sub[-1]
            return np.concatenate([np.sin(q), np.cos(q), w, d, r - q, r - self.r_prev, self.innov,
                                   [np.log1p(self.since)], np.log(sd[n:2 * n]), np.log(sd[2 * n:])]).astype(np.float32)

        def predict(self, r_sub) -> None:
            r_sub = np.asarray(r_sub, float)
            self.last_phi = self.features(r_sub)
            if self.net is not None:
                import torch
                nm = self.norm
                with torch.no_grad():
                    mu, lv, self.h = self.net(torch.from_numpy((self.last_phi - nm["mu"]) / nm["sd"])[None, None], self.h)
                self.a_extra = mu[0, 0].numpy().astype(float) * nm["y_scale"]
                self.last_var = np.exp(lv[0, 0].numpy().astype(float)) * nm["y_scale"] ** 2
            super().predict(r_sub)
            if self.net is not None:                                   # the GRU's own uncertainty, as process noise
                self.P = self.P + (self.G[:, None] * self.G[None, :]) * np.tile(self.last_var, 3)[None, :] * \
                    np.tile(np.eye(N), (3, 3))
            self.r_prev = r_sub[-1]

        def update(self, z) -> np.ndarray:
            nu = super().update(z)
            ok = np.isfinite(nu)
            if ok.any():
                self.innov[ok] = nu[ok]
                self.since = 0
            else:
                self.since += 1
            return nu

    return B3Filter


def make_net(n_in: int, hidden: int, net: str = "gru", modes: int = 16):
    """net "gru": GRU(hidden) corrector (B3). net "s4d": S4D corrector, H = hidden channels x `modes` modes (B4)."""
    import torch
    if net == "s4d":
        from .s4d_net import S4DCorrector
        torch.manual_seed(0)
        return S4DCorrector(n_in, hidden, modes, 0.01)
    from torch import nn

    class GRUCorrector(nn.Module):
        """features -> (a_hat (6), log var (6)), in units of the label scale."""

        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(n_in, hidden, batch_first=True)
            self.out = nn.Linear(hidden, 2 * N)

        def forward(self, x, h=None):
            y, h = self.gru(x, h)
            o = self.out(y)
            return o[..., :N], o[..., N:].clamp(-8, 6), h

    torch.manual_seed(0)
    return GRUCorrector()


def load_b3(path: str, cfg: dict, x0_theta, dt: float = 0.01, q_d: float | None = None):
    """The live/offline B3 filter from a saved gru.pt."""
    import torch
    m = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
    net = make_net(m["n_in"], m["hidden"], m.get("net", "gru"), m.get("modes", 16))
    net.load_state_dict(m["state_dict"])
    net.eval()
    torch.set_num_threads(1)
    with torch.no_grad():                         # warm torch up now, so the first live step is not slow
        for _ in range(3):
            net(torch.zeros(1, 1, m["n_in"]))
    return make_b3_class()(cfg, m["q_omega"], m["q_d"] if q_d is None else q_d, x0_theta, dt, net, m["norm"])


# ---------------------------------------------------------------- data

def load_run(path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in ("t", "z", "r_sub", "theta_true", "omega_true")} | {"dt": float(d["dt"]), "name": Path(path).stem}


def labels(cfg: dict, d: dict) -> np.ndarray:
    """a[k] (T, 6): the acceleration the nominal model misses over step k -> k+1, from the true state (last row NaN)."""
    from .experiment import make_model
    model = make_model(cfg, "b1")
    X = np.concatenate([d["theta_true"], d["omega_true"]], 1)
    Y = model.step(X[:-1], d["r_sub"][:-1].transpose(1, 0, 2), d["dt"])
    a = np.full((len(X), N), np.nan)
    a[:-1] = (d["omega_true"][1:] - Y[:, N:]) / d["dt"]
    return a


def first_k(z) -> int:
    return int(np.flatnonzero(np.isfinite(z).all(1))[0])


def run_filter(f, d: dict, k0: int):
    """Run a filter (B3Filter, with or without net) over a recording; x (T, 18), P (T, 12, 12), features (T, 55)."""
    T = len(d["z"])
    xs, Ps = np.full((T, 3 * N), np.nan), np.full((T, 2 * N, 2 * N), np.nan)
    phis = np.full((T, 9 * N + 1), np.nan, np.float32)
    f.update(d["z"][k0])
    xs[k0], Ps[k0] = f.x, f.P[:2 * N, :2 * N]
    for k in range(k0 + 1, T):
        f.predict(d["r_sub"][k - 1])
        phis[k - 1] = f.last_phi
        f.update(d["z"][k])
        xs[k], Ps[k] = f.x, f.P[:2 * N, :2 * N]
    return xs, Ps, phis


def _features_job(args):
    path, cfg, q_omega, q_d = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    d = load_run(path)
    k0 = first_k(d["z"])
    f = make_b3_class()(cfg, q_omega, q_d, d["z"][k0], d["dt"])
    _, _, phis = run_filter(f, d, k0)
    return d["name"], phis, labels(cfg, d), k0


# ---------------------------------------------------------------- training

def train(Xtr, ytr, Xva, yva, epochs, chunk, hidden, lr, device, log, kind="gru", modes=16):
    import torch
    from torch import nn
    net = make_net(Xtr[0].shape[1], hidden, kind, modes).to(device)
    if kind == "s4d":   # S4D paper: the poles (log_a, omega) get a smaller learning rate, keeps the memory stable
        poles = [net.ssm.log_a, net.ssm.omega]
        rest = [p for n, p in net.named_parameters() if n not in ("ssm.log_a", "ssm.omega")]
        opt = torch.optim.Adam([{"params": rest, "lr": lr}, {"params": poles, "lr": min(lr, 1e-3)}])
    else:
        opt = torch.optim.Adam(net.parameters(), lr=lr)

    def chunks(Xs, ys):
        xs, yy = [], []
        for X, y in zip(Xs, ys):
            for i in range(0, len(X) - chunk + 1, chunk // 2):
                xs.append(X[i:i + chunk])
                yy.append(y[i:i + chunk])
        return torch.tensor(np.stack(xs), device=device), torch.tensor(np.stack(yy), device=device)

    def nll(X, y):
        mu, lv, _ = net(X)
        m = torch.isfinite(y)
        return (0.5 * ((torch.nan_to_num(y) - mu) ** 2 * torch.exp(-lv) + lv))[m].mean()

    Xc, yc = chunks(Xtr, ytr)
    Xv, yv = chunks(Xva, yva)
    log(f"  {len(Xc)} train / {len(Xv)} val chunks of {chunk} steps, {sum(p.numel() for p in net.parameters())} params, {device}")
    best, best_state = float("inf"), None
    g = torch.Generator().manual_seed(0)
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(Xc), generator=g)
        losses = []
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64].to(device)
            opt.zero_grad()
            loss = nll(Xc[b], yc[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            v = nll(Xv, yv).item()
        if v < best:
            best, best_state = v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            log(f"  epoch {ep:3d}  train NLL {np.mean(losses):.3f}  val NLL {v:.3f}  (best {best:.3f})")
    net = net.cpu()
    net.load_state_dict(best_state)
    return net.eval()


# ---------------------------------------------------------------- evaluation

def scores(xs, Ps, d, skip=1.0) -> dict:
    from .experiment import score
    return score(xs[:, None, :2 * N], Ps[:, None], {**d, "dt": d["dt"]}, skip)[0]


def _eval_job(args):
    path, cfg, kind, q_omega, q_d, model_path = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    d = load_run(path)
    k0 = first_k(d["z"])
    if kind == "b3":
        f = load_b3(model_path, cfg, d["z"][k0], d["dt"], q_d=q_d)
    else:
        f = make_b3_class()(cfg, q_omega, q_d, d["z"][k0], d["dt"])
    xs, Ps, _ = run_filter(f, d, k0)
    return d["name"], scores(xs, Ps, d)


def evaluate(files, cfg, kind, q_omega, q_d, model_path, workers):
    jobs = [(str(p), cfg, kind, q_omega, q_d, model_path) for p in files]
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(_eval_job, jobs))


def summarize(res: dict) -> dict:
    keys = list(next(iter(res.values())).keys())
    out = {k: float(np.nanmean([r[k] for r in res.values()])) for k in keys}
    out["theta_deg"] = float(np.mean([out[f"rmse_theta_deg_j{j}"] for j in range(1, N + 1)]))
    out["omega"] = float(np.mean([out[f"rmse_omega_j{j}"] for j in range(1, N + 1)]))
    out["cov95_theta"] = float(np.mean([out[f"cov95_theta_j{j}"] for j in range(1, N + 1)]))
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default="gru", choices=["gru", "s4d"], help="gru = B3, s4d = B4")
    ap.add_argument("--data", default="~/ml_ekf_runs/ur5e_dataset")
    ap.add_argument("--out", default="", help="default ~/ml_ekf_runs/ur5e_<net>")
    ap.add_argument("--config", default="")
    ap.add_argument("--q-omega", type=float, default=100.0, help="B1-aug q_omega (offline-tuned)")
    ap.add_argument("--q-d", type=float, default=3.16e6, help="B1-aug q_d (offline-tuned)")
    ap.add_argument("--q-d-grid", default="1e5,3.16e5,1e6,3.16e6", help="q_d values tried for B3 on val")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=0, help="GRU units / S4D channels (default 64 / 32)")
    ap.add_argument("--modes", type=int, default=16, help="S4D modes per channel")
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cpu", action="store_true", help="train on CPU even if CUDA works")
    a = ap.parse_args()
    a.hidden = a.hidden or (32 if a.net == "s4d" else 64)
    a.out = a.out or f"~/ml_ekf_runs/ur5e_{a.net}"
    name = "B4 (S4D)" if a.net == "s4d" else "B3 (GRU)"

    import torch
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
    log(f"[gru_dyn] {name}, data {data}: " + ", ".join(f"{s} {len(v)}" for s, v in split.items()) + f"; {a.workers} workers")
    t0 = time.time()

    # 1-2. features from a plain B1-aug run + labels, for train and val
    feats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for s in ("train", "val"):
            feats[s] = list(ex.map(_features_job, [(str(p), cfg, a.q_omega, a.q_d) for p in split[s]]))
    log(f"  features + labels: {time.time() - t0:.0f} s")

    def stack(rows):
        X, Y = [], []
        for _, phis, y, k0 in rows:
            ok = np.isfinite(phis).all(1) & np.isfinite(y).all(1)
            idx = np.flatnonzero(ok)
            X.append(phis[idx[0]:idx[-1] + 1])
            Y.append(np.where(ok[idx[0]:idx[-1] + 1, None], y[idx[0]:idx[-1] + 1], np.nan).astype(np.float32))
        return X, Y
    Xtr, Ytr = stack(feats["train"])
    Xva, Yva = stack(feats["val"])
    allX, allY = np.concatenate(Xtr), np.concatenate(Ytr)
    norm = {"mu": allX.mean(0), "sd": allX.std(0) + 1e-6, "y_scale": np.nanstd(allY, 0) + 1e-6}
    log("  label sd per joint [rad/s^2]: " + " ".join(f"{v:.1f}" for v in norm["y_scale"]))
    nz = lambda X: [((x - norm["mu"]) / norm["sd"]).astype(np.float32) for x in X]  # noqa: E731
    ny = lambda Y: [(y / norm["y_scale"]).astype(np.float32) for y in Y]  # noqa: E731

    # 3. train
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    t1 = time.time()
    net = train(nz(Xtr), ny(Ytr), nz(Xva), ny(Yva), a.epochs, a.chunk, a.hidden, a.lr, device, log, a.net, a.modes)
    log(f"  training: {time.time() - t1:.0f} s")
    model_path = out / f"{a.net}.pt"

    def save(q_d):
        torch.save({"state_dict": net.state_dict(), "n_in": allX.shape[1], "hidden": a.hidden, "norm": norm,
                    "net": a.net, "modes": a.modes,
                    "q_omega": a.q_omega, "q_d": q_d, "joints": cfg["model"]["joints"]}, model_path)
    save(a.q_d)

    # 4. re-tune q_d for B3 on val (lowest mean NLL)
    grid = [float(v) for v in a.q_d_grid.split(",")]
    best = None
    for qd in grid:
        s = summarize(evaluate(split["val"], cfg, "b3", a.q_omega, qd, str(model_path), a.workers))
        log(f"  {name} val q_d {qd:.3g}: NLL {s['nll']:.3f}, angle {s['theta_deg']:.3f} deg, speed {s['omega']:.3f} rad/s")
        if best is None or s["nll"] < best[1]:
            best = (qd, s["nll"])
    save(best[0])
    log(f"  {name} q_d = {best[0]:.3g}; saved {model_path}")

    # 5. test and ood
    results = {"q_omega": a.q_omega, "q_d_b1aug": a.q_d, "q_d_b3": best[0]}
    lines = ["", "| split | filter | angle RMSE [deg] | speed RMSE [rad/s] | 95% cov angle | NEES arm (12) | NLL |",
             "|---|---|---|---|---|---|---|"]
    for s in ("test", "ood"):
        if not split[s]:
            continue
        r1 = evaluate(split[s], cfg, "b1aug", a.q_omega, a.q_d, None, a.workers)
        r3 = evaluate(split[s], cfg, "b3", a.q_omega, best[0], str(model_path), a.workers)
        s1, s3 = summarize(r1), summarize(r3)
        results[s] = {"b1aug": s1, "b3": s3, "per_run": {"b1aug": r1, "b3": r3}}
        for nm, sm in (("B1-aug", s1), (name, s3)):
            lines.append(f"| {s} | {nm} | {sm['theta_deg']:.2f} | {sm['omega']:.2f} | {sm['cov95_theta']:.3f} | "
                         f"{sm['nees_arm']:.1f} | {sm['nll']:.2f} |")
        lines.append(f"| {s} | change | {100 * (s3['theta_deg'] / s1['theta_deg'] - 1):+.0f}% | "
                     f"{100 * (s3['omega'] / s1['omega'] - 1):+.0f}% | | | |")
        lines.append(f"| {s} | per joint angle B1-aug -> {a.net} | " + ", ".join(
            f"J{j} {s1[f'rmse_theta_deg_j{j}']:.2f}->{s3[f'rmse_theta_deg_j{j}']:.2f}" for j in range(1, N + 1)) + " | | | | |")
    log("\n".join(lines))
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    log(f"[gru_dyn] done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
