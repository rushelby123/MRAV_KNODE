# ROS 2 nodes

| Executable | What it does |
|---|---|
| `recorder` | Records `odom`, `motor_command` and `battery` to a rosbag |
| `bag_to_dataset` | Turns a rosbag into a `knode.Trajectory`, on a uniform time grid |
| `predictor` | Loads a trained model and publishes `predicted_odom` in real time |
| `sim_drone` | Plays a simulated flight, to try the others without hardware |

Topics: `odom` (`nav_msgs/Odometry`, twist in the body frame), `motor_command`
(`sensor_msgs/JointState`, the four commands in `effort`), `battery` (`sensor_msgs/BatteryState`).

```bash
ros2 run knode_ros recorder --ros-args -p bag:=my_flight
ros2 run knode_ros bag_to_dataset my_flight flight.npz --dt 0.004
ros2 run knode_ros predictor --ros-args -p model:=model.pt -p horizon:=0.1
```

`ros2/try_in_docker.sh` runs the whole chain in the `ros:jazzy-ros-base` image, without network
access and with the repository mounted read-only.
