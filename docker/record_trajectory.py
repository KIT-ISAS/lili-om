#!/usr/bin/env python3
"""Record LiLi-OM output and summarise it on shutdown.

Writes, into the directory given as first argument:
  odom_mapped.tum  -- fused poses from BackendFusion (/odom_mapped), TUM format
  odom_front.tum   -- front-end keyframe poses from LidarOdometry (/odom), TUM format
  keyframes.txt    -- final frame positions (last /trajectory cloud, after loop closure)
and prints a summary (pose count, path length, end-to-end distance).
"""
import math
import os
import signal
import sys
import time

import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2


class Recorder:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.poses = {"odom_mapped": [], "odom_front": []}
        self.keyframes = []
        rospy.Subscriber("/odom_mapped", Odometry, self.on_odom, "odom_mapped", queue_size=100)
        rospy.Subscriber("/odom", Odometry, self.on_odom, "odom_front", queue_size=100)
        rospy.Subscriber("/trajectory", PointCloud2, self.on_traj, queue_size=2)

    def on_odom(self, msg, name):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.poses[name].append((msg.header.stamp.to_sec(), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        n = len(self.poses[name])
        if name == "odom_mapped" and n % 200 == 0:
            rospy.loginfo("[recorder] %d fused poses, t=%.1f, xyz=(%.2f, %.2f, %.2f)",
                          n, msg.header.stamp.to_sec(), p.x, p.y, p.z)

    def on_traj(self, msg):
        self.keyframes = [tuple(pt[:3]) for pt in point_cloud2.read_points(msg, field_names=("x", "y", "z"))]

    @staticmethod
    def path_length(xyz):
        return sum(math.dist(a, b) for a, b in zip(xyz, xyz[1:]))

    def finish(self):
        for name, rows in self.poses.items():
            with open(os.path.join(self.out_dir, name + ".tum"), "w") as f:
                for r in rows:
                    f.write("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n" % r)
        with open(os.path.join(self.out_dir, "keyframes.txt"), "w") as f:
            for k in self.keyframes:
                f.write("%.6f %.6f %.6f\n" % k)
        lines = []
        for name, rows in self.poses.items():
            xyz = [r[1:4] for r in rows]
            if len(xyz) < 2:
                lines.append("%s: %d poses" % (name, len(xyz)))
                continue
            lines.append("%s: %d poses over %.1f s, path length %.1f m, end-to-end distance %.3f m"
                         % (name, len(xyz), rows[-1][0] - rows[0][0], self.path_length(xyz),
                            math.dist(xyz[0], xyz[-1])))
        if len(self.keyframes) >= 2:
            lines.append("/trajectory frames (after loop closure): %d, path length %.1f m, end-to-end distance %.3f m"
                         % (len(self.keyframes), self.path_length(self.keyframes),
                            math.dist(self.keyframes[0], self.keyframes[-1])))
        text = "\n".join(lines)
        with open(os.path.join(self.out_dir, "summary.txt"), "w") as f:
            f.write(text + "\n")
        print(text, flush=True)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    rospy.init_node("lili_om_recorder", disable_signals=True)
    rec = Recorder(out_dir)
    stop = []
    # Background jobs of a non-interactive shell ignore SIGINT, so stop on SIGTERM too.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    while not stop and not rospy.is_shutdown():
        time.sleep(0.2)
    rospy.signal_shutdown("recording finished")
    rec.finish()


if __name__ == "__main__":
    main()
