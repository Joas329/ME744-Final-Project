## ML assisted EKF

ME744 final project (UWaterloo, Fall 2026). We test whether a learned correction attached to the physics
model of an EKF (GRU, S4D, Adaptive-Q, random forest) improves joint state estimation when the model is
wrong, and run every filter live next to the simulation in ROS 2 Humble.

# Layout

`ros2/src/ml_ekf`
One servo joint in Gazebo Fortress. See its [README](ros2/src/ml_ekf/README.md).

`ros2/src/ml_ekf_ur5e`
A 6-joint UR5e in MuJoCo with the same filters. See its [README](ros2/src/ml_ekf_ur5e/README.md).

`dataset`
The recorded runs (train, val, test, ood) for both packages.

# Building

```
cd ros2
colcon build
source install/setup.bash
```

# License

`ml_ekf` is licensed under Apache-2.0, see [LICENSE](ros2/src/ml_ekf/LICENSE).

# Use of AI

Parts of this code were written with the help of Claude (Anthropic), an AI assistant: the EKF and estimator code, the GRU, S4D and pruning scripts, the UR5e simulation and estimator nodes, and the live ROS 2 integration. All code was run, checked and tested by the team on our own machines, and every reported result comes from those runs.
