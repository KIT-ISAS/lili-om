# LiLi-OM (Livox LiDAR-Inertial Odometry and Mapping), RA-L 2021 -- ROS 1 Noetic image.
#
# Builds lili_om (Livox Horizon) and lili_om_rot (spinning LiDAR) with GTSAM 4.0.3,
# Ceres (Ubuntu 20.04 package) and livox_ros_driver v2.5.0 (+ Livox-SDK v2.3.0).
#
# Build:
#   docker build -t osrr/kit-isas__lili-om:demo .
#
# Headless demo (CPU only): plays a Livox Horizon bag of the authors' data set through
# lili_om (FormatConvert -> Preprocessing -> LidarOdometry -> BackendFusion), records the
# fused trajectory (/odom_mapped) and prints `[demo] RESULT: PASS|FAIL`.
# Download the bag first (1.2 GB):
#   wget https://isas-server.iar.kit.edu/lidardataset/LiLi-OM-Data/Livox_Horizon/FR-IOSB/FR_IOSB_Short.bag
#   docker run --rm -v <data>:/data:ro -v <out>:/out -e DEMO_OUT_DIR=/out \
#       osrr/kit-isas__lili-om:demo
#
# Options (environment variables): DEMO_BAG [/data/FR_IOSB_Short.bag],
#   DEMO_CONFIG [config_fr_iosb.yaml], DEMO_RATE [1.0], DEMO_DURATION [0 = whole bag, seconds],
#   DEMO_OUT_DIR [a new temporary directory].
#
# Interactive (RViz, needs X11):
#   docker run --rm -it --net=host -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
#       -v <data>:/data:ro osrr/kit-isas__lili-om:demo bash
#   roslaunch lili_om run_fr_iosb.launch &  rosbag play /data/FR_IOSB_Short.bag --clock

FROM ros:noetic-perception-focal

ENV DEBIAN_FRONTEND=noninteractive
ARG MAKE_JOBS=3

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git wget ca-certificates \
        libceres-dev libeigen3-dev libboost-all-dev libtbb-dev libapr1-dev libaprutil1-dev \
        python3-catkin-tools python3-numpy \
        ros-noetic-tf ros-noetic-rviz \
    && rm -rf /var/lib/apt/lists/*

# GTSAM 4.0.3 (paper: GTSAM 4.0), built against the system Eigen so that it shares the
# Eigen used by Ceres and PCL; no -march=native so the image runs on any x86-64 CPU.
RUN wget -q https://github.com/borglab/gtsam/archive/refs/tags/4.0.3.tar.gz -O /tmp/gtsam.tgz \
    && tar -xzf /tmp/gtsam.tgz -C /tmp && cd /tmp/gtsam-4.0.3 \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
        -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_UNSTABLE=OFF \
        -DGTSAM_WITH_TBB=OFF \
    && cmake --build build -j"${MAKE_JOBS}" && cmake --install build \
    && cd / && rm -rf /tmp/gtsam-4.0.3 /tmp/gtsam.tgz && ldconfig

# Livox-SDK v2.3.0 (needed by livox_ros_driver, which provides livox_ros_driver/CustomMsg)
RUN wget -q https://github.com/Livox-SDK/Livox-SDK/archive/refs/tags/v2.3.0.tar.gz -O /tmp/sdk.tgz \
    && tar -xzf /tmp/sdk.tgz -C /tmp && cd /tmp/Livox-SDK-2.3.0 \
    && cmake -S . -B build_sdk -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build_sdk -j"${MAKE_JOBS}" && cmake --install build_sdk \
    && cd / && rm -rf /tmp/Livox-SDK-2.3.0 /tmp/sdk.tgz && ldconfig

# catkin workspace: livox_ros_driver v2.5.0 + both LiLi-OM variants. lili_om/package.xml does not
# declare livox_ros_driver, so the driver is built first (as in the upstream README).
WORKDIR /catkin_ws
RUN mkdir -p src && wget -q https://github.com/Livox-SDK/livox_ros_driver/archive/refs/tags/v2.5.0.tar.gz -O /tmp/drv.tgz \
    && tar -xzf /tmp/drv.tgz -C /tmp && mv /tmp/livox_ros_driver-2.5.0/livox_ros_driver src/ \
    && rm -rf /tmp/livox_ros_driver-2.5.0 /tmp/drv.tgz
COPY . /catkin_ws/src/lili-om
RUN . /opt/ros/noetic/setup.sh \
    && catkin config --extend /opt/ros/noetic -DCMAKE_BUILD_TYPE=Release \
    && catkin build -j"${MAKE_JOBS}" --no-status livox_ros_driver \
    && catkin build -j"${MAKE_JOBS}" --no-status lili_om lili_om_rot \
    && rm -rf build logs \
    && chmod +x src/lili-om/docker/run_demo.bash src/lili-om/docker/record_trajectory.py

RUN useradd -m -u 1000 -s /bin/bash demo
USER demo
ENV ROS_HOME=/home/demo/.ros
CMD ["/catkin_ws/src/lili-om/docker/run_demo.bash"]
