"""The simulated real drone as a ROS 2 node, to try the other nodes without hardware."""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, JointState

from knode_drone import RealModel, fly
from knode_drone.learning import learning_state

from .topics import TOPICS, state_to_odometry


class SimDrone(Node):
    """Flies once, then plays the flight back in real time and exits."""

    def __init__(self):
        super().__init__("knode_sim_drone")
        maneuver = self.declare_parameter("maneuver", "circle").value
        duration = self.declare_parameter("duration", 10.0).value
        soc = self.declare_parameter("charge", 0.6).value
        self.flight = fly(RealModel(), maneuver, duration, soc)
        self.states = learning_state(self.flight.state)
        self.out = {name: self.create_publisher(kind, name, 100) for name, kind in TOPICS.items()}
        self.k = 0
        self.create_timer(float(self.flight.time[1]), self.tick)

    def tick(self):
        if self.k == len(self.states):
            raise SystemExit
        stamp = self.get_clock().now().to_msg()
        self.out["odom"].publish(state_to_odometry(self.states[self.k], stamp))
        command = JointState(name=[f"motor_{i}" for i in range(4)])
        command.header.stamp = stamp
        command.effort = self.flight.command[self.k].tolist()
        self.out["motor_command"].publish(command)
        battery = BatteryState(voltage=float(self.flight.voltage[self.k]), present=True)
        battery.header.stamp = stamp
        self.out["battery"].publish(battery)
        self.k += 1


def main():
    rclpy.init()
    node = SimDrone()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
