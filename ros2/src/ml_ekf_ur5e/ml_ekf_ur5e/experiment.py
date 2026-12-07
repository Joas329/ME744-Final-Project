"""B1 vs B1-aug on the 6-joint UR5e (true plant = the MuJoCo Menagerie model), several seeds. Same protocol as the 3-joint run.

    MENAGERIE=~/mujoco_menagerie python -m ml_ekf_ur5e.experiment --seeds 0 1 2 3 4 --sanity --out results

Per seed s (the seed changes the commands, the sensor noise and the drop-outs; the hardware stays the same):
    tune run   steps, 20 s, seed 1000 + s   -> pick each filter's Q on this run only
    test runs  steps, 30 s, seed 2000 + s   and   chirp, 30 s, seed 3000 + s
Tuning (as eval_ekf.py --tune-on): lowest NLL of the true (theta, omega) under the filter's Gaussian, on a
log grid. One value shared by all joints (same servo law on all joints); --per-joint adds one coordinate-descent pass per joint (slow: ~5x).
B1 tunes q_omega per joint, B1-aug tunes (q_omega, q_d) per joint; q_theta = 0 as in the 1-DOF filters.
Sanity check (--sanity): the same on a plant driven by the NOMINAL servo, where B1 is the true model.

Scores per joint: RMSE theta [deg] and omega [rad/s], 95% coverage of each, NEES of the joint's 2x2 block
(2.0 = consistent); over the arm: NEES of the 12 (theta, omega) states (12.0 = consistent) and NLL.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import os

from .dynamics import load_mjcf
from .ekf import ArmModel, AugArmModel, run_ekf
from .plant import simulate

Z95 = 1.959963984540054
ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "config" / "ur5e.json"


_CHAINS: dict = {}


def _chain(path, joints, armature):
    if (path, joints, armature) not in _CHAINS:
        _CHAINS[path, joints, armature] = load_mjcf(path, list(joints), armature)
    return _CHAINS[path, joints, armature]


def make_model(cfg: dict, kind: str) -> ArmModel:
    ns = cfg["nominal"]
    cls = AugArmModel if kind == "b1aug" else ArmModel
    chain = _chain(os.path.expandvars(cfg["model"]["mjcf"]), tuple(cfg["model"]["joints"]), tuple(ns["armature"]))
    return cls(chain, np.array(ns["kp"], float), np.array(ns["kd"], float), np.array(ns["b"], float))


def score(xs: np.ndarray, Ps: np.ndarray, run: dict, skip: float) -> list[dict]:
    """One dict per filter in the batch: per-joint and whole-arm metrics."""
    n = run["theta_true"].shape[1]
    k0 = int(round(skip / run["dt"]))
    truth = np.concatenate([run["theta_true"], run["omega_true"]], 1)[k0:]          # (T, 2n)
    e = xs[k0:, :, : 2 * n] - truth[:, None]                                       # (T, B, 2n)
    P = Ps[k0:].copy()
    ok = np.isfinite(P).all((2, 3)) & np.isfinite(e).all(2)
    ok[ok] &= np.linalg.eigvalsh(P[ok])[:, 0] > 0
    P[~ok], e[~ok] = np.eye(2 * n), np.nan                     # a filter that blew up scores NaN (never picked)
    sol = np.linalg.solve(P, e[..., None])[..., 0]
    nees = np.einsum("tbi,tbi->tb", e, sol)
    _, logdet = np.linalg.slogdet(2 * np.pi * P)
    nll = 0.5 * (nees + logdet)
    sd = np.sqrt(np.diagonal(P, axis1=-2, axis2=-1))
    out = []
    for b in range(xs.shape[1]):
        s = {"nees_arm": nees[:, b].mean(), "nll": nll[:, b].mean()}
        for j in range(n):
            ij = [j, n + j]
            Pj = P[:, b][:, ij][:, :, ij]
            ej = e[:, b, ij]
            s[f"rmse_theta_deg_j{j + 1}"] = np.degrees(np.sqrt(np.mean(ej[:, 0] ** 2)))
            s[f"rmse_omega_j{j + 1}"] = np.sqrt(np.mean(ej[:, 1] ** 2))
            s[f"cov95_theta_j{j + 1}"] = np.mean(np.abs(ej[:, 0]) <= Z95 * sd[:, b, j])
            s[f"cov95_omega_j{j + 1}"] = np.mean(np.abs(ej[:, 1]) <= Z95 * sd[:, b, n + j])
            s[f"nees_j{j + 1}"] = np.einsum("ti,ti->t", ej, np.linalg.solve(Pj, ej[..., None])[..., 0]).mean()
        out.append(s)
    return out


def q_vector(kind: str, qo: np.ndarray, qd: np.ndarray | None) -> np.ndarray:
    """Full diag(q): [q_theta x n (0), q_omega x n(, q_d x n)]."""
    parts = [np.zeros_like(qo), qo] + ([qd] if kind == "b1aug" else [])
    return np.concatenate(parts)


def tune(cfg: dict, kind: str, run: dict, R: float, skip: float, log=print, per_joint: bool = False) -> np.ndarray:
    model = make_model(cfg, kind)
    n = model.arm.n
    if kind == "b1aug":                             # q_omega [(rad/s)^2 / s], q_d [(rad/s^2)^2 / s]
        pairs = [(a, b) for a in np.logspace(-2, 4, 4) for b in np.logspace(2, 8, 5)]
    else:
        pairs = [(a, None) for a in np.logspace(-1, 5, 9)]

    def best(cands):
        Q = np.stack([q_vector(kind, qo, qd) for qo, qd in cands])
        xs, Ps = run_ekf(model, run, Q, R)
        nll = np.array([s["nll"] for s in score(xs, Ps, run, skip)])
        nll[~np.isfinite(nll)] = np.inf
        i = int(np.argmin(nll))
        return cands[i], nll[i]

    (qo1, qd1), v = best([(np.full(n, a), None if b is None else np.full(n, b)) for a, b in pairs])
    qo, qd = qo1.copy(), None if qd1 is None else qd1.copy()
    log(f"  {kind}: shared grid -> q_omega {qo[0]:.3g}" + ("" if qd is None else f", q_d {qd[0]:.3g}") + f", NLL {v:.3f}")
    for j in range(n if per_joint else 0):          # coordinate descent, one joint at a time
        cands = []
        for a, b in pairs:
            o, d = qo.copy(), None if qd is None else qd.copy()
            o[j] = a
            if d is not None:
                d[j] = b
            cands.append((o, d))
        (qo, qd), v = best(cands)
    if per_joint:
        log(f"  {kind}: per joint   -> q_omega {np.array2string(qo, precision=3)}"
            + ("" if qd is None else f", q_d {np.array2string(qd, precision=3)}") + f", NLL {v:.3f}")
    return q_vector(kind, qo, qd)


def run_seed(seed: int, cfg: dict, servo: str = "true", per_joint: bool = False) -> dict:
    t0 = time.time()
    s = cfg["sim"]
    R = cfg["sensor"]["sigma"] ** 2
    lines = [f"seed {seed} ({servo} servo)"]
    off = 4000 if servo == "nominal" else 0
    tune_run = simulate(cfg, "steps", 1000 + seed + off, s["duration_tune"], servo)
    tests = {"steps": simulate(cfg, "steps", 2000 + seed + off, s["duration_test"], servo),
             "chirp": simulate(cfg, "chirp", 3000 + seed + off, s["duration_test"], servo)}
    rows, traces = [], {}
    kinds = ["b1"] if servo == "nominal" else ["b1", "b1aug"]
    for kind in kinds:
        q = tune(cfg, kind, tune_run, R, s["skip"], log=lines.append, per_joint=per_joint)
        model = make_model(cfg, kind)
        for name, run in tests.items():
            xs, Ps = run_ekf(model, run, q[None], R)
            sc = score(xs, Ps, run, s["skip"])[0]
            rows.append({"seed": seed, "servo": servo, "run": name, "filter": kind, **sc,
                         "q": " ".join(f"{v:.4g}" for v in q)})
            if name == "steps":
                traces[kind] = {"x": xs[:, 0], "P": Ps[:, 0]}
    traces["run"] = tests["steps"]
    lines.append(f"  done in {time.time() - t0:.0f} s")
    return {"rows": rows, "traces": traces, "log": "\n".join(lines)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--out", default="results")
    ap.add_argument("--sanity", action="store_true", help="also run B1 on the nominal-servo plant (seed 0)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-joint", action="store_true", help="also tune each joint's q (coordinate descent)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(sd, "true") for sd in a.seeds] + ([(a.seeds[0], "nominal")] if a.sanity else [])
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run_seed, [j[0] for j in jobs], [cfg] * len(jobs), [j[1] for j in jobs], [a.per_joint] * len(jobs)))
    rows = [r for x in res for r in x["rows"]]
    for x in res:
        print(x["log"])
    with open(out / "per_run.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tr = res[0]["traces"]
    np.savez_compressed(out / f"trace_seed{a.seeds[0]}_steps.npz",
                        **{k: v for k, v in tr["run"].items() if isinstance(v, np.ndarray)},
                        **{f"{k}_{f}": tr[k][f] for k in ("b1", "b1aug") for f in ("x", "P")})
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {out / 'per_run.csv'}")


if __name__ == "__main__":
    main()
