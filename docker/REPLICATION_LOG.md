---
venue: RAL
year: 2021
repo: KIT-ISAS__lili-om
url: https://github.com/KIT-ISAS/lili-om
commit: c18382c
paper: Towards High-Performance Solid-State-LiDAR-Inertial Odometry and Mapping
languages: C++, Python
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.bash, docker/demo.launch, docker/record_trajectory.py
base_image: ros:noetic-perception-focal
gpu_required: "no"
data: downloaded FR_IOSB_Short.bag (authors' Livox Horizon + Xsens data set, 1.2 GB)
demo: headless lili_om (FormatConvert, Preprocessing, LidarOdometry, BackendFusion with loop closure) on the full FR-IOSB Short bag at real-time rate; records /odom_mapped, /odom and /trajectory as TUM files and reports path length and end-to-end (start-to-end) distance
run_command: docker build -t osrr/kit-isas__lili-om:demo . && docker run --rm --cpus=3 -v <data>:/data:ro osrr/kit-isas__lili-om:demo
result: partial
result_detail: "FR-IOSB Short (278 s, 2781 scans): 887 fused keyframe poses, path length 489 m (paper 0.49 km), end-to-end distance 1.78 m after loop closure (front end 4.76 m) vs 0.25 m end-to-end error in paper Tab. 2; same 1.78 m at 0.5x playback rate; bag GNSS (unaugmented fix) puts start and end 1.5 m apart, so the paper's reference is unclear"
fixes: GTSAM 4.0.3 built from source with system Eigen and no -march=native; Livox-SDK 2.3.0 + livox_ros_driver 2.5.0 built from release tarballs; livox_ros_driver built in a separate catkin step because lili_om/package.xml does not declare it; Ceres 1.14 (Ubuntu 20.04) instead of 2.0; headless launch without RViz
image_size: 4.8 GB
build_minutes: 10
work_minutes: 75
date: "2026-12-16"
---

## Summary

LiLi-OM is a ROS 1 tightly-coupled LiDAR-inertial odometry and mapping system for the Livox
Horizon (package `lili_om`) and spinning LiDARs (`lili_om_rot`). No upstream Docker files exist.
I added a ROS Noetic `Dockerfile` that builds GTSAM 4.0.3, Livox-SDK 2.3.0, livox_ros_driver 2.5.0
and both packages, plus a headless demo that plays the authors' FR-IOSB Short bag (1.2 GB,
downloaded from the KIT ISAS server) through the full `lili_om` pipeline at real-time rate and
records the fused trajectory. The whole pipeline runs on 3 CPU cores in real time, the trajectory
length matches the paper (489 m vs 0.49 km), and loop closure reduces the start-to-end gap from
4.76 m (front end) to 1.78 m. The paper reports 0.25 m end-to-end error for this sequence; the
reference used for that number is not documented, and the bag's own GNSS puts start and end
~1.5 m apart, so the headline figure is not reproduced/verifiable: logged as `partial`.

## Repository

- `LiLi-OM/` (`lili_om`, Livox Horizon): FormatConvert (Livox CustomMsg to PointCloud2),
  Preprocessing (feature extraction), LidarOdometry (Ceres scan-to-map), BackendFusion
  (sliding-window LiDAR + preintegrated IMU optimisation, marginalisation, ICP loop closure with
  GTSAM pose graph). Configs per sequence in `config/`, launch files in `launch/` (all start RViz).
- `LiLi-OM-ROT/` (`lili_om_rot`): same back end, LOAM-like front end for spinning LiDARs.
- Dependencies per README: ROS Melodic/Noetic, GTSAM 4.0, Ceres 2.0, livox_ros_driver v2.5.0.
- Data: https://isas-server.iar.kit.edu/lidardataset/LiLi-OM-Data/ (FR-IOSB Livox bags 0.8 to
  1.6 GB, KA-Urban 0.6 to 5.5 GB, Velodyne FR-IOSB bags 10 to 20 GB). Still online.

## Steps

1. Read README, CMakeLists, launch/config files and the paper (Tab. 2: FR-IOSB end-to-end
   position error, Short = 0.49 km, LiLi-OM (Livox) 0.25 m).
2. Started downloading `FR_IOSB_Short.bag` (1.2 GB, ~0.6 to 2 MB/s, ~17 min).
3. Wrote `Dockerfile` on `ros:noetic-perception-focal`: apt Ceres 1.14 (code uses
   `LocalParameterization`, which 1.14 supports), GTSAM 4.0.3 from the GitHub tag with
   `GTSAM_USE_SYSTEM_EIGEN=ON` (avoids Eigen mismatches with Ceres/PCL) and
   `GTSAM_BUILD_WITH_MARCH_NATIVE=OFF`, Livox-SDK v2.3.0 and livox_ros_driver v2.5.0 from release
   tarballs, `catkin build -j3`. All builds limited to 3 parallel jobs (`MAKE_JOBS=3`), all
   containers run with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`.
4. First build failed: `Could not find a package configuration file provided by "livox_ros_driver"`
   because `lili_om/package.xml` does not declare the dependency, so catkin built them in parallel.
   Fix: build `livox_ros_driver` in its own `catkin build` call first (as the README does).
5. Smoke test on the first 400 MB of the bag (truncated copy, `rosbag reindex`): the demo hung
   after playback because background jobs of a non-interactive bash ignore SIGINT; switched the
   recorder and cleanup to SIGTERM with an explicit handler. Second smoke run: 243 fused poses over
   83 s, PASS.
6. Full run on FR_IOSB_Short.bag at rate 1.0 (wall 301 s incl. startup): PASS, 1.78 m end-to-end.
7. Re-run at rate 0.5 to rule out CPU starvation under `--cpus=3`: identical result (1.780 m,
   887 poses), so the result is not compute-limited.
8. Checked the bag's `/gnss` (NavSatFix, status 0 = unaugmented): first/last fix 1.52 m apart
   (mean of first/last 10 fixes 1.68 m), i.e. the sequence is a loop but start and end may not
   coincide exactly; GNSS accuracy is several metres, so this cannot serve as ground truth.

## Result

```
[demo] bag=/data/FR_IOSB_Short.bag config=config_fr_iosb.yaml rate=1.0 duration=0 out=/out
[demo] playing bag ...
[demo] bag finished after 281 s wall time; letting the backend settle
[demo] ---- summary ----
odom_mapped: 887 poses over 278.1 s, path length 489.3 m, end-to-end distance 1.781 m
odom_front: 889 poses over 278.9 s, path length 488.0 m, end-to-end distance 4.757 m
/trajectory frames (after loop closure): 2781, path length 812.0 m, end-to-end distance 1.781 m
[demo] RESULT: PASS (fused poses 887, end-to-end 1.781 m < 5.0 m)
```

(`/trajectory` contains every scan pose, so its "path length" includes per-scan jitter and is
not a distance travelled.) Loop closure moved parts of the trajectory by up to 2.3 m relative to
the online `/odom_mapped` estimates. Output files: `odom_mapped.tum`, `odom_front.tum`,
`keyframes.txt`, `summary.txt`, node logs.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/KIT-ISAS__lili-om.git
cd KIT-ISAS__lili-om
docker build --progress=plain -t osrr/kit-isas__lili-om:demo .
mkdir -p <data> && wget -P <data> https://isas-server.iar.kit.edu/lidardataset/LiLi-OM-Data/Livox_Horizon/FR-IOSB/FR_IOSB_Short.bag
mkdir -p <out> && chmod 777 <out>
docker run --rm --cpus=3 -v <data>:/data:ro -v <out>:/out -e DEMO_OUT_DIR=/out osrr/kit-isas__lili-om:demo
```

Other sequences: `-e DEMO_BAG=/data/FR_IOSB_Tree.bag -e DEMO_CONFIG=config_fr_iosb_tree.yaml`, or
the KA-Urban bags with their `config_ka_urban_*.yaml`. `-e DEMO_RATE=0.5` plays slower,
`-e DEMO_DURATION=60` plays only the first 60 s.

## Limitations / notes

- The paper's 0.25 m end-to-end error on FR-IOSB Short is not matched (1.78 m here); the paper
  does not say how the end-to-end reference is defined, and the bag GNSS suggests a ~1.5 m
  start/end offset, so the discrepancy may be partly in the reference. Not investigated further.
- Ceres 1.14 used instead of 2.0; GTSAM 4.0.3 instead of an unspecified 4.0.x.
- `lili_om_rot` builds but was not run (its FR-IOSB Velodyne bags are 10 to 20 GB).
- The internal-IMU variant (`run_fr_iosb_internal_imu.launch`, Python unit converter) and the
  KA-Urban sequences were not run. RViz launch files are kept untouched; the demo uses a headless
  copy (`docker/demo.launch`).
- ROS 1 runs inside the container's own network namespace; ROS_DOMAIN_ID=11 was passed but is
  irrelevant for ROS 1.
- Image 4.8 GB (perception base + RViz + GTSAM).

## Reviewer note (main session, 2026-12-16)
Partial confirmed. The full pipeline, including backend fusion and loop closure, ran in real time on the authors' FR-IOSB Short bag. Its path length (489 m) matches the paper's 0.49 km. The end-to-end distance was 1.78 m against the paper's 0.25 m (Tab. 2), so that number was not reproduced. Its reference is not defined in the paper, and the bag's GNSS is only accurate to a few metres. lili_om_rot, the KA-Urban sequences and the internal-IMU variant were not run.
