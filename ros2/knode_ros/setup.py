from setuptools import setup

setup(
    name="knode_ros",
    version="0.1.0",
    packages=["knode_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/knode_ros"]),
        ("share/knode_ros", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    entry_points={
        "console_scripts": [
            "sim_drone = knode_ros.sim_drone:main",
            "recorder = knode_ros.recorder:main",
            "bag_to_dataset = knode_ros.bag_to_dataset:main",
            "predictor = knode_ros.predictor:main",
        ]
    },
)
