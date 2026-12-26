"""Topics and message layout, shared by every node.

odom           nav_msgs/Odometry        pose in the world, twist in the body frame
motor_command  sensor_msgs/JointState   `effort` holds the four commands in 0..1
battery        sensor_msgs/BatteryState `voltage` under load
"""

from nav_msgs.msg import Odometry
from sensor_msgs.msg import BatteryState, JointState

TOPICS = {"odom": Odometry, "motor_command": JointState, "battery": BatteryState}


def stamp_to_seconds(stamp) -> float:
    return stamp.sec + 1e-9 * stamp.nanosec


def odometry_to_state(msg) -> list[float]:
    """[position, body velocity, quaternion wxyz, body rates], as in knode_drone.learning."""
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    v, w = msg.twist.twist.linear, msg.twist.twist.angular
    return [p.x, p.y, p.z, v.x, v.y, v.z, q.w, q.x, q.y, q.z, w.x, w.y, w.z]


def state_to_odometry(x, stamp) -> Odometry:
    x = [float(v) for v in x]
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id, msg.child_frame_id = "world", "base_link"
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    v, w = msg.twist.twist.linear, msg.twist.twist.angular
    p.x, p.y, p.z, v.x, v.y, v.z, q.w, q.x, q.y, q.z, w.x, w.y, w.z = x
    return msg
