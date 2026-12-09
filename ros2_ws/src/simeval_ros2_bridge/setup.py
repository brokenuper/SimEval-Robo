from setuptools import setup

package_name = "simeval_ros2_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="SimEval Team",
    maintainer_email="dev@simeval-robo.local",
    description="Non-invasive ROS2 bridge for SimEval-Robo",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "sim_bridge_node = simeval_ros2_bridge.sim_bridge_node:main",
        ],
    },
)
