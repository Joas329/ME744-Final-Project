# ML assisted EKF

![Gazebo simulation](resource/simulation.png)

ME744 final project (UWaterloo, Fall 2026). The robot gets a target angle and occasional noisy angle readings. We want to estimate where the arm is pointing and how fast it is moving, including between readings. Gazebo records the true motion so we can grade each estimate.

An extended Kalman filter (EKF) alternates two operations. First it uses physics to predict the next angle and speed. When a sensor reading arrives, it measures the gap between that reading and its prediction. The Kalman gain determines how much of that gap to apply as a correction. For example, a prediction of 30°, a reading of 34° and an angle gain of 0.75 yield an updated angle of 33°. The speed and disturbance have their own gain entries, in different units, so the same reading also revises those quantities.

## Experiment

One servo joint simulated in Gazebo Fortress with ROS 2 Humble. Gazebo gives the exact angle and speed, which we use as ground truth. The filters only get a noisy angle at 20 Hz (sigma 0.01 rad, 5% of samples dropped) and the target angle sent to the servo.

The simulated servo has a delay, motor lag, deadband and a torque limit that the EKF model doesn't know about (it assumes an ideal PD servo). The estimators are:

- B1: EKF with the ideal servo model (angle, speed).
- B1-aug: B1 plus an extra disturbance state that soaks up whatever the model gets wrong.
- B3: B1-aug plus a GRU that predicts the missing acceleration from recent history (`gru.py`).
- B4 uses S4D to correct the dynamics (`s4d.py`). B5 evaluates pruning that model (`s4d_prune.py`).
- Adaptive-Q uses a feedforward network to adapt the process noise on the disturbance (`adaptive_q.py`).

## Build

```bash
cd ros2
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
pip install torch   # neural estimators
```

## Run

```bash
# RViz + joint slider, no physics
ros2 launch ml_ekf display.launch.py

# Gazebo + RViz with a command and live filters
ros2 launch ml_ekf display.launch.py gazebo:=true command:=steps estimators:=b1,b1aug

# record one 30 s run to a .npz
ros2 launch ml_ekf display.launch.py gazebo:=true headless:=true command:=sine record:=$HOME/ml_ekf_runs/sine_01.npz
```

`command` can be `steps`, `sine` or `chirp`. Other launch arguments (`seed`, `duration`, `rtf`, `servo_params`, `command_params`) are listed in `launch/display.launch.py`.

## Dataset and training

```bash
ros2 run ml_ekf make_dataset --out ~/ml_ekf_runs/dataset   # 108 runs, about 70 min
ros2 run ml_ekf gru --data ~/ml_ekf_runs/dataset           # trains B3, saves ~/ml_ekf_runs/gru_dyn/gru.pt
```

The dataset has train, val, test and ood splits. The ood runs use a servo with more delay, less torque and a bigger deadband than training. Filter noise settings are tuned on val only.

### Reproduce the comparison from the included recordings

From the repository root, with NumPy and PyTorch installed, run the following in one shell.

```sh
cd ros2/src/ml_ekf
python -m ml_ekf.gru --data ../../../dataset
python -m ml_ekf.adaptive_q --data ../../../dataset
python -m ml_ekf.compare ~/ml_ekf_runs/gru_dyn/results.json ~/ml_ekf_runs/adaptive_q/results.json
```

These offline commands use 60 training, 12 validation, 18 test and 18 OOD recordings. Adaptive-Q saves `adaptive_q.pt` (weights, feature order, normalizer and filter settings) and `results.json` (validation scale scores and per-run held-out metrics). After a ROS build, `ros2 run ml_ekf adaptive_q` and `ros2 run ml_ekf compare_ekf` expose the same commands.

### What Adaptive-Q learns

B1-aug estimates a disturbance acceleration `d`. Its random walk assumes that `d` changes by an increment with variance `q_d * dt` each step. Adaptive-Q's 32-unit hidden layer reads the same ten features as B3 and outputs a log multiplier on `q_d`. A larger multiplier increases the filter's uncertainty about the disturbance. As the dynamics propagate that uncertainty into angle and speed, later angle readings can revise the disturbance more strongly. The sensor variance stays at `R = 0.01² rad²`, the value used by B3.

For training, `model_abstract.label` uses recorded true speed and the nominal physics to estimate the missing acceleration over each 10 ms interval. Differences between adjacent intervals give a proxy for the disturbance increment. Adaptive-Q fits the variance of these increments by Gaussian negative log likelihood. Features come from B1-aug replays and are standardized using training data. Validation selects the training epoch and one global variance multiplier (0.1, 1 or 10) using disturbance likelihood and replayed angle/speed likelihood, respectively.

During evaluation Adaptive-Q builds features from its own estimate, covariance, command history and most recent angle innovation. B3 and Adaptive-Q use the same initialization and skip the first second before scoring. The comparison uses the B1 row from the Adaptive-Q run, which tunes B1's noise on validation. It checks the B1-aug reference scores for every run before displaying the combined table.

## Results

Offline replay of the dataset at commit `6be6fac`, using seed 0 for both networks. Each row gives the unweighted mean of 18 per-run scores after the one-second warmup. B1 uses its own speed-noise density, selected by validation state NLL from 1, 10, 100, 1000 and 10000. Validation selected 1000 for B1, `q_d = 3.16e4` for B3 and a global multiplier of 1 for Adaptive-Q. B1-aug uses the reference `q_omega = 10` and `q_d = 3.16e5`.

| Split | Filter | Angle RMSE (deg) | Speed RMSE (rad/s) | NLL | NEES | 95% angle coverage | 95% speed coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| test | B1 | 3.733 | 2.284 | 0.868 | 2.22 | 92.0% | 96.2% |
| test | B1-aug | 2.846 | 1.698 | -0.022 | 4.19 | 91.6% | 90.8% |
| test | B3 | 2.171 | 1.280 | -1.394 | 2.19 | 91.2% | 93.6% |
| test | Adaptive-Q | 2.816 | 1.688 | -0.461 | 3.07 | 92.8% | 92.2% |
| ood | B1 | 4.224 | 2.648 | 1.217 | 2.91 | 92.4% | 95.7% |
| ood | B1-aug | 3.041 | 1.933 | 1.135 | 6.50 | 91.2% | 90.8% |
| ood | B3 | 2.602 | 1.585 | -1.232 | 2.58 | 89.8% | 92.5% |
| ood | Adaptive-Q | 3.025 | 1.926 | 0.183 | 4.48 | 92.2% | 92.0% |

On test, B3 reduces angle and speed RMSE by 23.7% and 24.7% relative to B1-aug. Adaptive-Q reduces them by 1.1% and 0.6%. Adaptive-Q also improves uncertainty estimates relative to B1-aug on both splits. Its 95% intervals contain the true angle and speed more often, and its normalized estimation error squared (NEES) moves closer to the two-state reference value of 2. Lower negative log likelihood (NLL) indicates a better joint angle/speed probabilistic forecast.

## TODO

- Repeat the GRU and Adaptive-Q comparison with additional training seeds.
