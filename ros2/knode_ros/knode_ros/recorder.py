"""Record states, commands and battery voltage to a rosbag."""

import rclpy
from rclpy.node import Node
from rclpy.serialization import serialize_message
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata

from .topics import TOPICS


class Recorder(Node):
    def __init__(self):
        super().__init__("knode_recorder")
        path = self.declare_parameter("bag", "flight_bag").value
        self.writer = SequentialWriter()
        self.writer.open(
            StorageOptions(uri=path, storage_id="mcap"), ConverterOptions("cdr", "cdr")
        )
        self.count = 0
        for i, (name, kind) in enumerate(TOPICS.items()):
            package = kind.__module__.split(".")[0]
            self.writer.create_topic(
                TopicMetadata(
                    id=i,
                    name=name,
                    type=f"{package}/msg/{kind.__name__}",
                    serialization_format="cdr",
                )
            )
            self.create_subscription(kind, name, lambda msg, n=name: self.write(n, msg), 100)
        self.get_logger().info(f"recording to {path}")

    def write(self, name, msg):
        self.writer.write(name, serialize_message(msg), self.get_clock().now().nanoseconds)
        self.count += 1


def main():
    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.writer.close()
        print(f"{node.count} messages recorded")
        node.destroy_node()
        rclpy.try_shutdown()
