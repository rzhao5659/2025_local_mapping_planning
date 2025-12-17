import os
from glob import glob
from setuptools import find_packages, setup

package_name = "planning"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Northeastern University Mars Rover Team",
    maintainer_email="northeasternmarsrover@gmail.com",
    description="path planning",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mppi_planner = planning.local_planners.mppi:main",
            "test_mppi_planner = planning.local_planners.mppi:test_main",
            "mock_rover = planning.local_planners.mock_rover:main",
        ],
    },
)
