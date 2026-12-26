#!/usr/bin/env bash
# Fly the simulated drone, record it, predict in real time and convert the bag, all in a container.
# Usage: ros2/try_in_docker.sh [model file, relative to the repository]
# Needs: docker, and `uv sync --extra dev` with the same Python as the image (3.12 for jazzy).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
model=${1:-web/network.json}
mkdir -p "$root/build/ros"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e MODEL="/repo/$model" \
  -v "$root:/repo:ro" -v "$root/build/ros:/out" ros:jazzy-ros-base bash -c '
set -eo pipefail
source /opt/ros/jazzy/setup.bash
cp -r /repo/ros2/knode_ros /tmp/src && cd /tmp
colcon build --base-paths /tmp/src >/tmp/build.log 2>&1 || { cat /tmp/build.log; exit 1; }
source install/setup.bash
# ROS packages first, then the libraries of the project environment.
export PYTHONPATH=$PYTHONPATH:/repo/src:/repo/.venv/lib/python3.12/site-packages
bag=/out/bag_$(date +%s)
ros2 run knode_ros recorder --ros-args -p bag:=$bag & recorder=$!
ros2 run knode_ros predictor --ros-args -p model:=$MODEL & predictor=$!
ros2 topic echo --csv /predicted_odom nav_msgs/msg/Odometry > /tmp/predicted.csv & echo=$!
sleep 6
ros2 run knode_ros sim_drone --ros-args -p duration:=8.0
sleep 1
pkill -INT -f knode_ros/recorder; pkill -INT -f knode_ros/predictor; kill $echo || true
wait $recorder $predictor || true
ros2 run knode_ros bag_to_dataset $bag /out/flight.npz
cp /tmp/predicted.csv /out/predicted.csv
'
cd "$root"
uv run python - <<'PY'
import numpy as np
from knode import Trajectory
from knode_drone import RealModel, fly
from knode_drone.learning import to_trajectory

recorded = Trajectory.load("build/ros/flight.npz")
flown = to_trajectory(fly(RealModel(), "circle", 8.0, 0.6))
# Playback timing jitters, so look for the closest flown sample around the same time.
error = []
for k in range(0, len(recorded), 25):
    near = flown.x[max(k - 60, 0) : k + 60]
    error.append((near - recorded.x[k])[:, :3].norm(dim=1).min().item())
print(f"bag -> dataset: {len(recorded)} samples, position error at most {max(error):.4f} m")
predicted = np.genfromtxt("build/ros/predicted.csv", delimiter=",", usecols=(0, 1, 4, 5, 6))
print(f"predictions published: {len(predicted)}")
PY
