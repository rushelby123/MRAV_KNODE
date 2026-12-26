"""Turn a rosbag into a knode trajectory: bag_to_dataset BAG OUTPUT.npz [--dt 0.004]"""

import argparse

from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

from knode import Trajectory

from .sync import synchronize
from .topics import TOPICS, odometry_to_state, stamp_to_seconds

READ = {
    "odom": odometry_to_state,
    "motor_command": lambda msg: list(msg.effort),
    "battery": lambda msg: [msg.voltage],
}


def read_bag(path) -> dict[str, tuple[list, list]]:
    reader = SequentialReader()
    reader.open(StorageOptions(uri=path, storage_id="mcap"), ConverterOptions("cdr", "cdr"))
    signals = {name: ([], []) for name in TOPICS}
    while reader.has_next():
        name, raw, _ = reader.read_next()
        name = name.lstrip("/")
        if name in signals:
            msg = deserialize_message(raw, TOPICS[name])
            # Time of measurement, not of arrival.
            signals[name][0].append(stamp_to_seconds(msg.header.stamp))
            signals[name][1].append(READ[name](msg))
    return signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag")
    parser.add_argument("output")
    parser.add_argument("--dt", type=float, default=0.004)
    args = parser.parse_args()
    signals = read_bag(args.bag)
    data = synchronize(signals["odom"], signals["motor_command"], signals["battery"], args.dt)
    trajectory = Trajectory(data["x"], data["u"], args.dt, data["extra"])
    trajectory.save(args.output)
    print(f"{args.output}: {len(trajectory)} samples, {len(trajectory) * args.dt:.1f} s")
