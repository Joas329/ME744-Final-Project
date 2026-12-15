## ml_ekf_ur5e

ml_ekf_ur5e runs a MuJoCo UR5e with six simulated servos and estimates its joint angles and speeds live with
an EKF (B1), an EKF with a disturbance state (B1-aug), and B1-aug with a learned correction (GRU, S4D,
Adaptive-Q, random forest). Every filter is drawn in RViz as its own coloured arm next to the true one.

# Dependencies

```
sudo apt install ros-humble-ur-description
pip install mujoco torch scikit-learn
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie ~/mujoco_menagerie
echo 'export MENAGERIE=~/mujoco_menagerie' >> ~/.bashrc
```

# Building

From the ROS 2 workspace

```
colcon build --packages-select ml_ekf_ur5e
source install/setup.bash
```

# Running

The sim with B1 and B1-aug

```
ros2 launch ml_ekf_ur5e ur5e.launch.py mode:=chirp
```

And with every learned filter (needs the trained models below)

```
ros2 launch ml_ekf_ur5e ur5e.launch.py mode:=chirp estimators:=b1aug,gru,s4d,adaptive_q,rf
```

The monitor prints each filter's angle, speed and tool-tip error every 5 s and publishes them on
`/estimators/<name>/error_total` for PlotJuggler.

# Training

Record the dataset (108 runs, ~17 min) into `~/ml_ekf_runs/ur5e_dataset`

```
ros2 run ml_ekf_ur5e make_dataset
```

And train each model into `~/ml_ekf_runs/`

```
ros2 run ml_ekf_ur5e gru_dyn
ros2 run ml_ekf_ur5e gru_dyn --net s4d
ros2 run ml_ekf_ur5e adaptive_q
ros2 run ml_ekf_ur5e rf
```

The offline B1 vs B1-aug comparison over 5 seeds

```
python3 -m ml_ekf_ur5e.experiment --seeds 0 1 2 3 4 --out results
```

# Configuration

`mode`
steps, sine or chirp commands.

`seed`
Seed for the commands, sensor noise and drop-outs.

`servo`
true for the real servo law (delay, deadband, torque and speed limits, friction, 1 kg payload), nominal for the
ideal PD servo the filters assume.

`estimators`
Comma-separated filters to run: b1, b1aug, gru, s4d, adaptive_q, rf, or none.

`rtf`, `duration`
Real-time factor of the sim and its length in seconds (0 runs forever).

`record`, `rviz`
Path of an .npz to record to (the launch ends once it is saved), and false to run without RViz.

`command_params`, `servo_params`
Overrides such as amp=0.5,freq=0.4 or delay=0.02,tau_stall_scale=0.75.

The servo and plant parameters are in `config/ur5e.json`. They are assumptions, not measurements.

# Use of AI

Parts of this code were written with the help of Claude (Anthropic), an AI assistant: the EKF and estimator code, the GRU, S4D and pruning scripts, the UR5e simulation and estimator nodes, and the live ROS 2 integration. All code was run, checked and tested by the team on our own machines, and every reported result comes from those runs.
