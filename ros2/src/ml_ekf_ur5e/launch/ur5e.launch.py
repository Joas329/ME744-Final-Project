# ros2 launch ml_ekf_ur5e ur5e.launch.py # MuJoCo UR5e + B1 and B1-aug live + RViz
# ros2 launch ml_ekf_ur5e ur5e.launch.py estimators:=b1aug # only B1-aug
# ros2 launch ml_ekf_ur5e ur5e.launch.py estimators:=b1,b1aug,gru # + B3 (needs ~/ml_ekf_runs/ur5e_gru/gru.pt)
# ros2 launch ml_ekf_ur5e ur5e.launch.py estimators:=b1,b1aug,gru,s4d mode:=chirp # + B4 (needs ~/ml_ekf_runs/ur5e_s4d/s4d.pt)
# ros2 launch ml_ekf_ur5e ur5e.launch.py estimators:=b1aug,gru,s4d,adaptive_q mode:=chirp # + Adaptive-Q (needs ~/ml_ekf_runs/ur5e_adaptive_q/adaptive_q.pt)
# ros2 launch ml_ekf_ur5e ur5e.launch.py estimators:=b1aug,gru,s4d,adaptive_q,rf mode:=chirp # all learned filters (+ ~/ml_ekf_runs/ur5e_rf/rf.joblib)
# ros2 launch ml_ekf_ur5e ur5e.launch.py estimators:=none # only the sim
# ros2 launch ml_ekf_ur5e ur5e.launch.py rviz:=false # no window, the monitor prints the errors
# ros2 launch ml_ekf_ur5e ur5e.launch.py rviz:=false estimators:=none record:=~/run.npz duration:=30 rtf:=4 # one dataset run
# ros2 launch ml_ekf_ur5e ur5e.launch.py mode:=chirp seed:=1 rtf:=0.5 # chirp commands, half speed
# ros2 launch ml_ekf_ur5e ur5e.launch.py servo:=nominal # sanity check: ideal PD servos, no friction / payload
#
# needs: export MENAGERIE=~/mujoco_menagerie (the MuJoCo UR5e) and sudo apt install ros-humble-ur-description (RViz meshes)

import os
import re
import xml.etree.ElementTree as ET
import xacro

from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import Node
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration

share = Path(get_package_share_directory("ml_ekf_ur5e"))
ur_description = Path(get_package_share_directory("ur_description"))

# one solid colour per filter's arm (r, g, b, a); the true arm keeps the real UR textures
COLORS = {"b1": "0.90 0.20 0.20 1", # red
          "b1aug": "0.20 0.45 0.95 1", # blue
          "gru": "0.20 0.80 0.30 1", # green
          "s4d": "1.00 0.60 0.10 1", # orange
          "adaptive_q": "0.65 0.30 0.90 1", # purple
          "rf": "0.95 0.90 0.20 1"} # yellow
GREY = "0.70 0.70 0.70 1" # any other filter name

def colored_description(desc, name, rgba):
    # the same arm in one solid colour: RViz takes the colours from inside the UR .dae meshes (not from the URDF),
    # so each visual mesh is copied to ~/.ros/ml_ekf_ur5e_meshes/<name>/ with its diffuse and ambient colours set to <rgba>
    out_dir = Path.home() / ".ros" / "ml_ekf_ur5e_meshes" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    urdf = ET.fromstring(desc)
    for mesh in urdf.iter("mesh"):
        filename = mesh.get("filename")
        if filename.startswith("package://") and filename.endswith(".dae") and "/visual/" in filename:
            package, relative = filename[len("package://"):].split("/", 1)
            source = Path(get_package_share_directory(package)) / relative
            text = source.read_text()
            text = re.sub(r'(<color sid="diffuse">)[^<]*(</color>)', rf"\g<1>{rgba}\g<2>", text)
            text = re.sub(r'(<color sid="ambient">)[^<]*(</color>)', rf"\g<1>{rgba}\g<2>", text)
            target = out_dir / source.name
            target.write_text(text)
            mesh.set("filename", "file://" + str(target))
    return ET.tostring(urdf, encoding="unicode")

def launch_setup(context, *args, **kwargs):
    mode = LaunchConfiguration("mode").perform(context)
    seed = int(LaunchConfiguration("seed").perform(context))
    servo = LaunchConfiguration("servo").perform(context)
    rtf = float(LaunchConfiguration("rtf").perform(context))
    duration = float(LaunchConfiguration("duration").perform(context))
    record = LaunchConfiguration("record").perform(context)
    rviz_on = LaunchConfiguration("rviz").perform(context) == "true"
    command_params = LaunchConfiguration("command_params").perform(context)
    servo_params = LaunchConfiguration("servo_params").perform(context)
    estimators = [n.strip() for n in LaunchConfiguration("estimators").perform(context).split(",") if n.strip() and n.strip() != "none"]
    sim_time = {"use_sim_time": True} # every node follows the clock that the MuJoCo sim publishes

    if not os.environ.get("MENAGERIE"):
        raise RuntimeError("export MENAGERIE=~/mujoco_menagerie (a clone of github.com/google-deepmind/mujoco_menagerie)")

    # the official UR5e URDF + meshes, only for drawing in RViz (the physics is the MuJoCo model)
    desc = xacro.process_file(str(ur_description / "urdf/ur.urdf.xacro"), mappings={"ur_type": "ur5e", "name": "ur5e"}).toxml()
    urdf = ET.fromstring(desc)
    children = {j.find("child").get("link") for j in urdf.findall("joint")}
    root_link = next(l.get("name") for l in urdf.findall("link") if l.get("name") not in children)

    nodes = []

    # ********* #
    # ** Sim ** #
    # ********* #
    # MuJoCo UR5e + 6 true servos + angle sensor + commands. It MAKES /clock, so it runs on the wall clock itself.
    # when recording, it runs 2 s past the recorder's end so it never stops first
    sim = Node(
        package="ml_ekf_ur5e",
        executable="ur5e_sim",
        parameters=[{"mode": mode, "seed": seed, "servo": servo, "rtf": rtf,
                     "duration": duration + (2.0 if record and duration else 0.0),
                     "command_params": command_params, "servo_params": servo_params, "use_sim_time": False}],
        output="screen",
    )
    nodes.append(sim)

    # **************** #
    # ** Estimators ** #
    # **************** #
    # one live filter per name, each on /estimators/<name>/joint_states; the name is also the kind (b1, b1aug, gru, s4d, adaptive_q, rf)
    # b1 / b1aug use the offline-tuned q in estimator_node.py; gru / s4d / adaptive_q / rf take their q from the model file
    for n in estimators:
        nodes.append(Node(package="ml_ekf_ur5e", executable="ur5e_estimator", name=f"estimator_{n}", output="screen",
                          parameters=[{"name": n, "kind": n, **sim_time}]))

    # ************* #
    # ** Monitor ** #
    # ************* #
    # compares every filter with the truth; prints angle / speed RMSE per joint every 5 s
    if estimators:
        nodes.append(Node(package="ml_ekf_ur5e", executable="ur5e_monitor", output="screen",
                          parameters=[{"estimators": ",".join(estimators), **sim_time}]))

    # ******************* #
    # ** Data Recorder ** #
    # ******************* #
    if record:
        recorder = Node(package="ml_ekf_ur5e", executable="recorder", output="screen",
                        parameters=[{"out": record, "duration": duration or 30.0, "estimators": ",".join(estimators),
                                     "meta": f"mode={mode},seed={seed},{command_params},{servo_params}", **sim_time}])
        nodes.append(recorder)
        # when the recorder has saved its run, shut the whole launch down
        nodes.append(RegisterEventHandler(OnProcessExit(target_action=recorder, on_exit=[EmitEvent(event=Shutdown(reason="recording finished"))])))

    if not rviz_on:
        return nodes

    # ********** #
    # ** RViz ** #
    # ********** #
    # the true arm: robot_state_publisher on /joint_states (the sim's truth)
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="rsp_truth",
        parameters=[{"robot_description": desc, **sim_time}],
    )
    nodes.append(robot_state_publisher)
    if root_link != "world":
        nodes.append(Node(package="tf2_ros", executable="static_transform_publisher", name="world_to_truth",
                          arguments=["--frame-id", "world", "--child-frame-id", root_link]))

    # one more arm per filter: the same URDF in the filter's colour (COLORS), frames prefixed "<n>/", moved by its estimate
    # (rviz/ur5e.rviz has a see-through arm for b1, b1aug, gru, s4d, adaptive_q and rf)
    for n in estimators:
        nodes.append(Node(package="robot_state_publisher", executable="robot_state_publisher", namespace=n, name="rsp",
                          parameters=[{"robot_description": colored_description(desc, n, COLORS.get(n, GREY)),
                                       "frame_prefix": f"{n}/", **sim_time}],
                          remappings=[("joint_states", f"/estimators/{n}/joint_states")]))
        nodes.append(Node(package="tf2_ros", executable="static_transform_publisher", name=f"world_to_{n}",
                          arguments=["--frame-id", "world", "--child-frame-id", f"{n}/{root_link}"]))

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", str(share / "rviz" / "ur5e.rviz")], # the saved RViz layout: grid, the true arm, one see-through arm per filter
        parameters=[sim_time],
    )
    nodes.append(rviz)

    return nodes

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="steps", description="steps | sine | chirp"),
        DeclareLaunchArgument("seed", default_value="0", description="seed for the commands, sensor noise and drop-outs"),
        DeclareLaunchArgument("servo", default_value="true", description="true | nominal (sanity check: plant = filter model)"),
        DeclareLaunchArgument("rtf", default_value="1.0", description="real-time factor of the sim"),
        DeclareLaunchArgument("duration", default_value="0.0", description="sim seconds, then the sim stops (0 = run forever)"),
        DeclareLaunchArgument("estimators", default_value="b1,b1aug", description="live filters, comma-separated (b1, b1aug, gru, s4d, adaptive_q, rf), or none"),
        DeclareLaunchArgument("rviz", default_value="true", description="false: no RViz (batch recording)"),
        DeclareLaunchArgument("record", default_value="", description="path of the .npz to log to ('' = no recording); the launch ends when it is saved"),
        DeclareLaunchArgument("command_params", default_value="", description="command overrides, e.g. hold=0.8 or amp=0.5,freq=0.4"),
        DeclareLaunchArgument("servo_params", default_value="", description="true servo overrides, e.g. delay=0.02,tau_stall_scale=0.75"),

        # one math thread per node: each filter is its own process, and NumPy spreading every small matrix op
        # (and torch) over all cores makes the processes fight for the CPU (slower, not faster)
        *[SetEnvironmentVariable(v, "1") for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")],
        OpaqueFunction(function=launch_setup),
    ])
