#!/usr/bin/env python3
"""Grasp goal for the FR3: object cloud -> GraspGenX -> selected grasp, kept on the object.

  ros2 service call /grasp_node/plan std_srvs/srv/Trigger

plans once: the robot-free depth inside the SAM 2 mask gives the object cloud, GraspGenX proposes grasps and
grasp_select.py picks one. From then on the grasp is published while the object is seen, translated with it when it
moves (a rotation needs a new plan). With no fresh cloud for --max-age seconds the topics go silent.

  /quick_grasp_target  PoseStamped        fr3_hand in fr3_link0, for the autonomous grasp (teleop/joystick_grasp.py)
  /grasp_target        PoseStamped        the same pose for the potential field of the MPC. Only while the autonomous
                                          grasp is idle: it publishes its own pose there while it moves the arm
  /quick_grasp_cloud   Float32MultiArray  object cloud, flat xyz, for the collision model of the held object
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from grasp_select import (execution_pose, matrix_from_quat, object_box, object_cloud, object_shift,  # noqa: E402
                          select_grasp)

ap = argparse.ArgumentParser()
ap.add_argument('--graspgen-python', required=True, help='Python of the GraspGenX environment (GraspGenX/.venv/bin/python)')
ap.add_argument('--num-grasps', type=int, default=100)
ap.add_argument('--depth', default='/franka_seg/depth')
ap.add_argument('--info', default='/zed1/zed_node/depth/camera_info')
ap.add_argument('--mask', default='/zed1/segmentation_mask')
ap.add_argument('--frame', default='fr3_link0')
ap.add_argument('--z-floor', type=float, default=0.015, help='points below this height are table (m, base frame)')
ap.add_argument('--max-age', type=float, default=2.0)
a = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def pf_allowed(status, now, max_age=1.5):
    """May the grasp be fed to the potential field? Only for teleoperation: the autonomous grasp must be idle."""
    return status.get('phase') == 'idle' and not status.get('held') and now - status.get('at', 0.) < max_age


class GraspNode(Node):
    def __init__(self):
        super().__init__('grasp_node')
        self.depths, self.masks = collections.deque(maxlen=30), collections.deque(maxlen=5)
        self.info, self.status = None, {}
        self.cloud, self.cloud_at = None, 0.
        self.pick = self.box = None
        self.tf = Buffer(); TransformListener(self.tf, self)
        reliable = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Image, a.depth, self.depths.append, qos_profile_sensor_data)
        self.create_subscription(Image, a.mask, self.masks.append, reliable)
        self.create_subscription(CameraInfo, a.info, lambda m: setattr(self, 'info', m), qos_profile_sensor_data)
        self.create_subscription(String, '/teleop/grasp_status', self.on_status, 1)
        self.pub = self.create_publisher(PoseStamped, '/quick_grasp_target', 1)
        self.pf_pub = self.create_publisher(PoseStamped, '/grasp_target', 1)
        self.cloud_pub = self.create_publisher(Float32MultiArray, '/quick_grasp_cloud', 1)
        self.planning = threading.Lock()
        self.create_service(Trigger, '~/plan', self.on_plan, callback_group=ReentrantCallbackGroup())
        self.create_timer(0.2, self.update_cloud)
        self.create_timer(0.1, self.publish)
        self.get_logger().info(f'{a.mask} + {a.depth} -> /quick_grasp_target, /grasp_target; call ~/plan to start')

    def on_status(self, m):
        try:
            d = json.loads(m.data)
            self.status = dict(phase=d.get('phase'), held=bool(d.get('held')), at=time.monotonic())
        except (ValueError, AttributeError):
            pass

    def update_cloud(self):
        """Object cloud from the newest mask and the depth frame closest to its stamp."""
        if not self.masks or not self.depths or self.info is None:
            return
        m = self.masks[-1]
        d = min(list(self.depths), key=lambda f: abs(stamp(f) - stamp(m)))
        if abs(stamp(d) - stamp(m)) > 0.3 or d.encoding != '32FC1' or (self.cloud is not None and self.cloud[0] == stamp(m)):
            return
        D = np.frombuffer(d.data, np.float32).reshape(d.height, d.step // 4)[:, :d.width]
        M = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width]
        if M.shape != D.shape:
            M = M[np.ix_(np.arange(d.height) * m.height // d.height, np.arange(d.width) * m.width // d.width)]
        K = np.array(self.info.k).reshape(3, 3) * [[d.width / self.info.width], [d.height / self.info.height], [1.]]
        try:
            tr = self.tf.lookup_transform(a.frame, d.header.frame_id, rclpy.time.Time()).transform
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'no transform to the camera: {e}', throttle_duration_sec=5.)
            return
        R = matrix_from_quat([tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w])
        t = np.array([tr.translation.x, tr.translation.y, tr.translation.z])
        P = object_cloud(M, D, K, R, t, a.z_floor)
        if P is None:
            return
        self.cloud, self.cloud_at = (stamp(m), P), time.monotonic()
        self.cloud_pub.publish(Float32MultiArray(data=P.astype(np.float32).reshape(-1).tolist()))

    def on_plan(self, _, res):
        if not self.planning.acquire(blocking=False):
            res.message = 'already planning'
            return res
        try:
            if self.cloud is None or time.monotonic() - self.cloud_at > a.max_age:
                raise ValueError('no fresh object cloud: is the target segmented and in view of the camera?')
            P = self.cloud[1]
            with tempfile.TemporaryDirectory() as tmp:
                np.save(f'{tmp}/cloud.npy', P.astype(np.float32))
                p = subprocess.run([a.graspgen_python, f'{HERE}/grasp_infer.py', f'{tmp}/cloud.npy', f'{tmp}/grasps.npy',
                                    '--num', str(a.num_grasps)], capture_output=True, text=True, timeout=600)
                if p.returncode:
                    raise ValueError(f'GraspGenX failed: {p.stderr.strip()[-300:]}')
                pick = select_grasp(np.load(f'{tmp}/grasps.npy'), P)
            self.box, self.pick = object_box(P), pick
            res.success = True
            res.message = (f'hand at {np.round(pick["pos"], 3).tolist()}, confidence {pick["conf"]:.2f}, '
                           f'score {pick["score"]:.3f}, {pick["n_total"]} candidates')
            (self.get_logger().warn if pick['few_points_at_fingertips'] else self.get_logger().info)(res.message)
        except (ValueError, OSError, subprocess.TimeoutExpired) as e:
            res.message = str(e)
            self.get_logger().error(res.message)
        finally:
            self.planning.release()
        return res

    def publish(self):
        pick, box = self.pick, self.box
        if pick is None or time.monotonic() - self.cloud_at > a.max_age:
            return
        pose = execution_pose(pick, pick['pos'] + object_shift(box, object_box(self.cloud[1])))
        m = PoseStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = a.frame
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in pose['pos'])
        q = pose['tool_quat_xyzw'] / np.linalg.norm(pose['tool_quat_xyzw'])
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = (float(v) for v in q)
        self.pub.publish(m)
        if pf_allowed(self.status, time.monotonic()):
            self.pf_pub.publish(m)


rclpy.init()
node = GraspNode()
ex = MultiThreadedExecutor(3)
ex.add_node(node)
try:
    ex.spin()
except KeyboardInterrupt:
    pass
