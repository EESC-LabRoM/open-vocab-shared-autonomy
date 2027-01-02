#!/usr/bin/env python3
"""Teleoperation target -> MPC goal.

The teleoperation node publishes the fingertip target (fr3_hand_tcp) on /fr3_curobo/equilibrium_pose. The MPC follows
/fr3_joystick_mpc/wrist_goal, the pose of fr3_hand in fr3_link0, 0.1034 m back along the tool z (joystick_grasp.tcp_offset_m).
The teleoperation node publishes only while engaged and not during an autonomous grasp, which streams its own goal.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped

IN, OUT, TCP_OFFSET = '/fr3_curobo/equilibrium_pose', '/fr3_joystick_mpc/wrist_goal', 0.1034


def qrot(q, v):
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ v


rclpy.init()
n = rclpy.create_node('stick_goal_relay')
pub = n.create_publisher(PoseStamped, OUT, 1)
cnt = [0]


def on_eq(m):
    o = m.pose.orientation
    q = [o.x, o.y, o.z, o.w]
    p = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z]) - qrot(q, np.array([0., 0., TCP_OFFSET]))
    out = PoseStamped()
    out.header = m.header
    out.pose.orientation = m.pose.orientation
    out.pose.position.x, out.pose.position.y, out.pose.position.z = (float(c) for c in p)
    pub.publish(out)
    cnt[0] += 1


n.create_subscription(PoseStamped, IN, on_eq, 1)
n.create_timer(10.0, lambda: n.get_logger().info(f'forwarded {cnt[0]} stick goals {IN} -> {OUT}'))
print(f'stick_goal_relay: {IN} (fr3_hand_tcp) -> {OUT} (fr3_hand)', flush=True)
rclpy.spin(n)
