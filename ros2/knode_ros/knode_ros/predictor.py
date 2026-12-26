"""Load a trained model and publish where the drone will be, in real time."""

import time
from collections import deque

import rclpy
import torch
from nav_msgs.msg import Odometry
from rclpy._rclpy_pybind11 import RCLError
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time

from knode_drone.learning import load_model

from .topics import TOPICS, odometry_to_state, stamp_to_seconds, state_to_odometry


class Predictor(Node):
    """Publishes `predicted_odom`, stamped at the predicted time.

    The last command and voltage are held over the horizon.
    """

    def __init__(self):
        super().__init__("knode_predictor")
        torch.set_num_threads(1)
        self.model = load_model(self.declare_parameter("model", "model.pt").value)
        self.horizon = self.declare_parameter("horizon", 0.1).value
        self.dt = self.declare_parameter("dt", 0.004).value
        rate = self.declare_parameter("rate", 20.0).value
        self.latest = {}
        for name, kind in TOPICS.items():
            self.create_subscription(kind, name, lambda msg, n=name: self.receive(n, msg), 10)
        self.publisher = self.create_publisher(Odometry, "predicted_odom", 10)
        self.create_timer(1 / rate, self.predict)
        self.slowest = 0.0
        self.pending = deque()  # (predicted time, predicted position), oldest first
        self.errors = []

    def receive(self, name, msg):
        self.latest[name] = msg
        if name != "odom":
            return
        # Score past predictions once their time has come.
        now = stamp_to_seconds(msg.header.stamp)
        while self.pending and self.pending[0][0] <= now:
            _, predicted = self.pending.popleft()
            actual = torch.tensor(odometry_to_state(msg)[:3])
            self.errors.append((predicted - actual).norm().item())

    def predict(self):
        if len(self.latest) < len(TOPICS):
            return
        started = time.perf_counter()
        odom = self.latest["odom"]
        steps = round(self.horizon / self.dt)
        u = torch.tensor(self.latest["motor_command"].effort).expand(steps, -1)
        z = torch.tensor([self.latest["battery"].voltage]).expand(steps, -1)
        x = self.model.rollout(odometry_to_state(odom), u, z, self.dt)[-1]
        when = Time.from_msg(odom.header.stamp) + Duration(seconds=steps * self.dt)
        self.publisher.publish(state_to_odometry(x, when.to_msg()))
        self.pending.append((stamp_to_seconds(when.to_msg()), x[:3]))
        self.slowest = max(self.slowest, time.perf_counter() - started)


def main():
    rclpy.init()
    node = Predictor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():  # not a shutdown in the middle of a publish
            raise
    finally:
        print(f"slowest prediction: {1000 * node.slowest:.1f} ms")
        if node.errors:
            mean = sum(node.errors) / len(node.errors)
            print(f"{len(node.errors)} predictions scored, mean position error {mean:.4f} m")
        node.destroy_node()
        rclpy.try_shutdown()
