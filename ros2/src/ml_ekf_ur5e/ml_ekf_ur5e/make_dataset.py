"""Dataset for the UR5e: record many seeded runs through the ROS rig, one .npz each, split into train / val / test / ood.
Same recipe as ml_ekf's make_dataset (1-DOF): same splits, seeds, modes and counts, one launch per run with the
recorder, a random command shape per run, and harder servos for OOD. Only the command ranges are scaled to the big arm.

    ros2 run ml_ekf_ur5e make_dataset                                   # all splits into ~/ml_ekf_runs/ur5e_dataset
    ros2 run ml_ekf_ur5e make_dataset --splits val --dry-run            # print the launch commands only
    ros2 run ml_ekf_ur5e make_dataset --rtf 1 --estimators b1,b1aug     # also log the live filters (slower)

MuJoCo runs faster than real time, so the default rtf is 4: 108 runs x 30 s take about 20-25 min.
"""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

MODES = ("steps", "sine", "chirp")
SPLITS = {"train": 0, "val": 1000, "test": 2000, "ood": 3000}            # first seed of each split
# OOD servos, as on the 1-DOF rig (there delay 0.01 -> 0.025, stall torque x0.75, deadband x2):
OOD_SERVO = {"delay": 0.02, "tau_stall_scale": 0.75, "deadband": 0.001}  # config: 0.008, x1.0, 0.0005


def command_params(mode: str, seed: int) -> dict:
    """Random shape of one run's command (same draws as the 1-DOF script, ranges scaled to the UR5e: targets stay
    within home +- 1 rad, and its joints top out near 3.3 rad/s, so frequencies are lower than on the hobby servo)."""
    rng = np.random.default_rng([seed, MODES.index(mode)])
    if mode == "steps":
        return {"hold": round(float(rng.uniform(0.4, 1.5)), 3)}
    if mode == "sine":
        return {"amp": round(float(rng.uniform(0.3, 1.0)), 3), "freq": round(float(rng.uniform(0.1, 1.0)), 3)}
    return {"amp": round(float(rng.uniform(0.3, 1.0)), 3), "f0": round(float(rng.uniform(0.05, 0.3)), 3),
            "f1": round(float(rng.uniform(0.8, 2.0)), 3), "sweep": round(float(rng.uniform(10.0, 30.0)), 2)}


def kv(d: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in d.items())


def launch_cmd(mode, seed, path, duration, rtf, cmd_p, servo_p, estimators) -> list:
    cmd = ["ros2", "launch", "ml_ekf_ur5e", "ur5e.launch.py", "rviz:=false", f"mode:={mode}", f"seed:={seed}",
           f"record:={path}", f"duration:={duration}", f"rtf:={rtf}", f"command_params:={kv(cmd_p)}",
           f"estimators:={estimators or 'none'}"]   # ros2 launch rejects an empty 'name:=' 
    if servo_p:
        cmd.append(f"servo_params:={kv(servo_p)}")
    return cmd


LEFTOVERS = ["robot_state_publisher", "static_transform_publisher", "rviz2",
             "lib/ml_ekf_ur5e/(ur5e_sim|ur5e_estimator|ur5e_monitor|recorder)( |$)"]


def leftovers() -> list:
    pids = set()
    for pat in LEFTOVERS:
        r = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
        pids |= {int(x) for x in r.stdout.split()}
    return sorted(pids - {os.getpid()})


def cleanup() -> int:
    """Stop whatever a previous launch left behind (SIGINT, then SIGKILL). Returns how many were found."""
    pids = leftovers()
    for sig in (signal.SIGINT, signal.SIGKILL):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        for _ in range(50):
            if not leftovers():
                return len(pids)
            time.sleep(0.1)
        pids = leftovers()
    return len(pids)


def run(cmd: list, timeout: float, log: Path) -> bool:
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=timeout) == 0
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGINT)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            return False


def check(path: Path, duration: float):
    """None if the file looks like a full run, else what is wrong with it."""
    if not path.exists():
        return "no file"
    d = np.load(path)
    span = d["t"][-1] - d["t"][0]
    n_z = int(np.isfinite(d["z"]).all(1).sum())
    if span < 0.9 * duration:
        return f"only {span:.1f} s recorded"
    if n_z < 5 * span:                                   # ~19 full samples per s at 20 Hz
        return f"only {n_z} measurements"
    if np.isnan(d["theta_true"]).any(1).mean() > 0.01:
        return "truth missing on >1% of steps"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="~/ml_ekf_runs/ur5e_dataset", help="folder; one sub-folder per split")
    ap.add_argument("--splits", default="train,val,test,ood")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--n", default="train=20,val=4,test=6,ood=6", help="runs per mode in each split")
    ap.add_argument("--duration", type=float, default=30.0, help="sim seconds per run")
    ap.add_argument("--rtf", type=float, default=4.0, help="real-time factor of the sim (use 1 with --estimators)")
    ap.add_argument("--estimators", default="", help="also log live filters, e.g. b1,b1aug")
    ap.add_argument("--dry-run", action="store_true", help="print the launch commands, run nothing")
    a = ap.parse_args()
    if not os.environ.get("MENAGERIE"):
        raise SystemExit("export MENAGERIE=~/mujoco_menagerie first")

    out = Path(os.path.expanduser(a.out))
    n = {k: int(v) for k, v in (s.split("=") for s in a.n.split(","))}
    modes = [m for m in a.modes.split(",") if m]
    jobs = [(sp, m, SPLITS[sp] + i) for sp in a.splits.split(",") for m in modes for i in range(n.get(sp, 0))]
    timeout = a.duration / a.rtf * 3 + 60

    manifest_path = out / "manifest.json"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    print(f"[dataset] {len(jobs)} runs of {a.duration} s into {out}", flush=True)
    t_all = time.time()
    for i, (split, mode, seed) in enumerate(jobs, 1):
        path = out / split / f"{mode}_{seed:04d}.npz"
        cmd_p = command_params(mode, seed)
        servo_p = OOD_SERVO if split == "ood" else {}
        cmd = launch_cmd(mode, seed, path, a.duration, a.rtf, cmd_p, servo_p, a.estimators)
        if a.dry_run:
            try:
                print(" ".join(cmd), flush=True)
            except BrokenPipeError:                      # e.g. piped into head
                return
            continue
        if path.exists() and check(path, a.duration) is None:
            print(f"[{i}/{len(jobs)}] {path.name} ({split}) exists, skipped", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        n_left = cleanup()
        if n_left:
            print(f"  (stopped {n_left} processes left over from an earlier launch)", flush=True)
        ok = run(cmd, timeout, path.with_suffix(".log"))
        problem = check(path, a.duration)
        status = "ok" if problem is None else f"FAILED: {problem}" + ("" if ok else " (launch error or timeout)")
        print(f"[{i}/{len(jobs)}] {split}/{path.name}: {status} ({time.time() - t0:.0f} s)", flush=True)
        manifest[f"{split}/{path.name}"] = {"split": split, "mode": mode, "seed": seed, "duration": a.duration,
                                            "command_params": cmd_p, "servo_params": servo_p, "ok": problem is None}
        manifest_path.write_text(json.dumps(manifest, indent=1))
    if not a.dry_run:
        cleanup()
        bad = [k for k, v in manifest.items() if not v["ok"]]
        print(f"[dataset] done in {(time.time() - t_all) / 60:.0f} min; {len(bad)} failed" + (f": {bad}" if bad else ""))


if __name__ == "__main__":
    main()
