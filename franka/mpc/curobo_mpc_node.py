import os
import csv
import tempfile
import yaml
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import PoseStamped, TransformStamped, Point, Vector3, PointStamped
from visualization_msgs.msg import Marker
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from std_msgs.msg import String, Float32MultiArray
import hashlib
import json
from std_srvs.srv import SetBool
import threading
import torch
import numpy as np
import time
import sys
from datetime import datetime

# Ensure nvblox_msgs is findable when running inside the cuRobo venv
_NVBLOX_PATH = '/home/spot-teleop/spot-ros2_ws/install/nvblox_msgs/local/lib/python3.10/dist-packages'
if _NVBLOX_PATH not in sys.path:
    sys.path.append(_NVBLOX_PATH)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from held_attach import (HeldLatch, attach_floor_ok as _held_floor_ok,
                             attached_holds as _held_attached_holds,
                             fallback_spheres, fit_hand_spheres,
                             holding_verdict as _held_verdict,
                             lowest_world_point as _held_lowest)
except ImportError as _held_e:
    HeldLatch = None
    print(f'[held] held_attach unavailable ({_held_e}); held_attach inert')
try:
    from pf_intent import IntentGate  # sibling: "the stick wins" gate for the grasp field (2026-11-16)
except ImportError as _pfi_e:
    IntentGate = None
    print(f'[pf] pf_intent unavailable ({_pfi_e}); intent gate inert')

import tf2_ros
from tf2_ros import Buffer, TransformListener

# cuRobo imports
from curobo.geom.sdf.world import CollisionCheckerType, CollisionQueryBuffer
from curobo.geom.types import VoxelGrid as CuVoxelGrid, WorldConfig
from curobo.rollout.rollout_base import Goal
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.state import JointState as CuJointState
from curobo.util.logger import setup_curobo_logger
from curobo.util_file import load_yaml
from curobo.wrap.reacher.mpc import MpcSolver, MpcSolverConfig

from nvblox_msgs.srv import EsdfAndGradients

try:
    from spot_msgs.msg import JointCommand
except ImportError:
    JointCommand = None



def _pf_hold_factor(age_s, hold_max_s, fade_s):
    """1 while the held grasp correction is fresh, linear fade to 0 after hold_max_s (hold_max_s < 0: never expires)."""
    if hold_max_s < 0.0 or age_s <= hold_max_s:
        return 1.0
    if fade_s <= 0.0:
        return 0.0
    return max(0.0, 1.0 - (age_s - hold_max_s) / fade_s)


def _qpow(q, k):
    """Fraction k of rotation q (w, x, y, z): slerp from identity."""
    q = np.asarray(q, float) / np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    ang = 2.0 * math.acos(min(1.0, q[0]))
    if ang < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = q[1:] / np.linalg.norm(q[1:])
    return np.concatenate([[math.cos(k * ang / 2.0)], ax * math.sin(k * ang / 2.0)])


def _qmul(a, b):
    """Hamilton product of w x y z quaternions."""
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def _qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _normalize_esdf_values(values, shape, voxel_size):
    """Preserve native ESDF semantics without threaded CPU tensor kernels."""
    data = np.array(values, dtype=np.float32, copy=True)
    data[data < -999.9] = 1000.0
    np.negative(data, out=data)
    data += np.float32(0.5 * voxel_size)
    return data.reshape(*shape).reshape(-1, 1)


class CuroboMpcNode(Node):
    """ROS2 Node for cuRobo MPC-based motion planning."""

    def __init__(self):
        super().__init__('curobo_mpc_node')

        # Declare parameters
        self.declare_parameter('robot', 'spot')  # 'spot' (Spot arm, URDF prefix remap below) or 'franka' (config as-is)
        self.declare_parameter('base_frame', 'body')  # robot base = cuRobo planning frame ('fr3_link0' on the lab FR3)
        self.declare_parameter('robot_config', '')
        self.declare_parameter('urdf_path', '')
        self.declare_parameter('control_rate', 50.0)
        # Sim only: run the control loop from /clock (every 1/control_rate s of sim time) instead of a sim-time timer. With the sim in
        # lockstep (franka_ros_arm.py waits for each command) the rclpy timer fires late (gap p90 ~300 ms vs a 9 ms loop), which made the
        # node the bottleneck once rendering was decimated. Default off: the real robot keeps the timer.
        self.declare_parameter('step_on_clock', False)
        self.declare_parameter('step_dt', 0.02)
        self.declare_parameter('log_csv_path', '')

        self.declare_parameter('debug_mode', False)
        self.declare_parameter('debug_pose_duration', 3.0)  # seconds between pose changes
        self.declare_parameter('use_sim', True)  # True=sim (arm0_ prefix), False=real (arm_ prefix)
        self.declare_parameter('use_ros2_control', False)  # True=publish JointCommand to spot_joint_controller
        self.declare_parameter('startup_delay', 5.0)  # Wait N seconds before considering obstacles
        # Feedback. 'commanded' (sim, legacy): after the first step the plan starts from its own previous command and the measured
        # joints are not read again. 'measured' (real arm): every step plans from the measured joint state (closed loop). In that
        # mode the node latches a fault and stops publishing if the measured state strays from the last command by more than
        # max_tracking_error_rad; the bridge then holds its last target and goes stale. joint_stale_s guards the measured input.
        self.declare_parameter('feedback_mode', 'hybrid')
        self.declare_parameter('max_tracking_error_rad', 0.1)
        # 'reset' (default, MpcSolver.step behaviour): an infeasible step is re-solved after reset(), which discards the warm start.
        # 'keep': one solve per tick, the warm start survives an infeasible step (only NaN output still resets).
        self.declare_parameter('mpc_on_infeasible', 'reset')
        # 'joint_state' (default, sim/Spot): sensor_msgs/JointState. 'joint_trajectory' (FR3 JointTrajectoryController): one-point
        # trajectory_msgs/JointTrajectory with the same position + velocity, reached command_period s after receipt.
        self.declare_parameter('command_type', 'joint_state')
        self.declare_parameter('command_period', 0.02)
        # 'hybrid' (real arm, 10-16): plan from the node's OWN last command (position, velocity, acceleration: cuRobo's
        # intended use, keeps its velocity state) while the measured arm is within reseed_error_rad of it; re-seed from the
        # measured joints when it strays further; latch the fault past max_tracking_error_rad as 'measured' does.
        # 'measured' re-seeded every step, which on the real FR3 left cuRobo crawling (pad test 10-16: >6 cm behind).
        self.declare_parameter('reseed_error_rad', 0.06)
        self.declare_parameter('joint_stale_s', 2.0)
        # Standby: with two controllers on the arm (Cartesian impedance for the pad, the joint bridge for this node), the node
        # is only active while the joint bridge is. In standby it publishes nothing and checks nothing. ~/set_active (SetBool)
        # switches; activating re-seeds the solver from the measured joints and holds the current hand pose until a new goal
        # arrives (the same path as the first start). ~/state (String, latched): standby | warming | active | fault.
        self.declare_parameter('start_active', True)

        # ESDF / nvblox parameters
        self.declare_parameter('use_esdf', True)
        self.declare_parameter('esdf_service_name', '/nvblox_node/get_esdf_and_gradient')
        self.declare_parameter('esdf_update_rate', 1.0)   # Hz
        self.declare_parameter('voxel_size', 0.05)
        self.declare_parameter('grid_center_m', [0.0, 0.0, 0.0])
        self.declare_parameter('grid_size_m', [4.0, 4.0, 2.0])
        self.declare_parameter('esdf_frame_id', 'body')   # robot base frame (cuRobo planning frame)
        self.declare_parameter('esdf_global_frame', 'odom')  # nvblox global frame (odom in sim, vision on real)
        # Target ESDF clear (cuMotion-style "GIGO" catch-all). On every ESDF request,
        # clear an object-sized region so any residual leak that slipped past the SAM2
        # dynamic mask (e.g. the one-frame re-entry leak before a secondary predictor
        # re-locks) is removed from cuRobo's collision world. Re-issued each cycle, so a
        # fresh leak lives at most one ESDF period (~esdf_update_rate).
        #   Preferred: an AABB sized to the object, measured by perception and published
        #   as a Marker on target_clear_box_topic (dynamic, tight — best at preserving a
        #   real obstacle right next to the target). target_clear_padding_m is added to
        #   each half-extent.
        #   Fallback (before the first box arrives, or if box disabled): a sphere of
        #   target_clear_radius_m at target_clear_frame. 0.0 = no fallback.
        self.declare_parameter('target_clear_frame', 'target_object')
        self.declare_parameter('target_clear_radius_m', 0.0)
        self.declare_parameter('target_clear_box_topic', '/target_object/clear_box')
        self.declare_parameter('target_clear_padding_m', 0.03)
        # Held drill = part of the robot (11-07): while the gripper
        # holds the drill, its volume rides the hand for avoidance. OFF by
        # default (quest sim shares /node); enable on live with a restart.
        self.declare_parameter('held_attach', False)
        self.declare_parameter('held_close_below', 0.070)
        self.declare_parameter('held_open_min', 0.075)
        self.declare_parameter('held_near_m', 0.08)
        self.declare_parameter('held_link', 'attached_object')
        self.declare_parameter('held_n_spheres', 4)
        self.declare_parameter('held_box_stale_s', 2.0)
        self.declare_parameter('held_target_stale_s', 2.0)
        self.declare_parameter('held_pad_m', 0.005)
        self.declare_parameter('held_min_width_m', 0.010)
        self.declare_parameter('held_rise_m', 0.04)
        self.declare_parameter('held_detach_below_m', 0.015)
        self.declare_parameter('held_table_z_m', 0.03)
        self.declare_parameter('held_clear_margin_m', 0.01)
        # Attraction field. 'object' (Spot, paper): within 0.4 m the wrist goal moves 20 % of the way to the target_object TF.
        # 'grasp' (Franka): the goal is pulled toward the selected grasp's 6D hand pose (pf_grasp_topic, PoseStamped in base_frame),
        # weight = pf_max_weight * smoothstep from pf_radius_m (0) to pf_full_radius_m (full), on a distance of
        # |dp| + pf_rot_m_per_rad * angle; position lerped, orientation slerped. The grasp target counts only while it keeps
        # arriving (pf_grasp_timeout_s, wall time): its publisher stops at the close, so the field never fights the lift; the last
        # correction (shift + rotation) then stays on the operator's goal (pf_hold_after_release) so the hand does not snap back to the
        # operator's aim while the fingers close (measured 10-15: the snap dragged the drill 83 mm). 'none': no field (not 'off': ROS reads off as a bool).
        self.declare_parameter('pf_mode', 'object')
        self.declare_parameter('pf_grasp_topic', '/grasp_target')
        self.declare_parameter('pf_radius_m', 0.25)
        self.declare_parameter('pf_full_radius_m', 0.02)
        self.declare_parameter('pf_max_weight', 1.0)
        self.declare_parameter('pf_rot_m_per_rad', 0.1)
        self.declare_parameter('pf_grasp_timeout_s', 0.5)
        self.declare_parameter('pf_hold_after_release', True)
        # The held correction is meant for the gripper close (~1-2 s), NOT forever (2026-11-16 23:15Z: a failed grasp left
        # HELD_OBJECT locked -> no new target for 35 min -> dp [0.107,-0.012,-0.131] m stayed on every operator goal and
        # stretched the arm forward/down on the next Start). Full for pf_hold_max_s after the target goes silent, then
        # faded to zero over pf_hold_fade_s and cleared. pf_hold_max_s < 0 = old behaviour (hold until a new target).
        self.declare_parameter('pf_hold_max_s', 3.0)
        self.declare_parameter('pf_hold_fade_s', 2.0)
        self.declare_parameter('pf_dist_from', 'goal')       # 'goal' (operator goal, old) | 'hand' (2026-11-06)
        self.declare_parameter('pf_max_weight_rot', -1.0)    # < 0: same cap as pf_max_weight
        self.declare_parameter('pf_weight_rate', 0.0)        # max dw/dt (1/s), 0 = unlimited
        # Operator intent (2026-11-16 post-place trap): the field is scaled by f in [0, 1]; moving the operator goal
        # AWAY from the grasp lowers f (pf_intent_escape_m of outward goal motion releases it), moving it TOWARD the
        # grasp restores it, holding still keeps f. 0 = off (old behaviour; default, the quest sim shares /node).
        self.declare_parameter('pf_intent_escape_m', 0.0)
        self.declare_parameter('pf_intent_reengage_m', 0.03)

        # Get parameters
        self.robot = self.get_parameter('robot').get_parameter_value().string_value
        robot_config_path = self.get_parameter('robot_config').get_parameter_value().string_value
        urdf_path = self.get_parameter('urdf_path').get_parameter_value().string_value
        self.control_rate = self.get_parameter('control_rate').get_parameter_value().double_value
        self.step_dt = self.get_parameter('step_dt').get_parameter_value().double_value
        self.log_csv_path = self.get_parameter('log_csv_path').get_parameter_value().string_value

        self._init_csv_logger()

        self.debug_mode = self.get_parameter('debug_mode').get_parameter_value().bool_value
        self.debug_pose_duration = self.get_parameter('debug_pose_duration').get_parameter_value().double_value
        self.use_sim = self.get_parameter('use_sim').get_parameter_value().bool_value
        self.use_ros2_control = self.get_parameter('use_ros2_control').get_parameter_value().bool_value
        self.startup_delay = self.get_parameter('startup_delay').get_parameter_value().double_value

        self.use_esdf = self.get_parameter('use_esdf').get_parameter_value().bool_value
        self.esdf_service_name = self.get_parameter('esdf_service_name').get_parameter_value().string_value
        self.esdf_update_rate = self.get_parameter('esdf_update_rate').get_parameter_value().double_value
        self.__voxel_size = self.get_parameter('voxel_size').get_parameter_value().double_value
        self.__grid_center_m = self.get_parameter('grid_center_m').get_parameter_value().double_array_value
        self.__grid_size_m = list(self.get_parameter('grid_size_m').get_parameter_value().double_array_value)
        self.target_frame = self.get_parameter('base_frame').get_parameter_value().string_value  # Frame for target object transforms
        self._esdf_query_frame = self.get_parameter('esdf_frame_id').get_parameter_value().string_value
        self._esdf_global_frame = self.get_parameter('esdf_global_frame').get_parameter_value().string_value
        self._target_clear_frame = self.get_parameter('target_clear_frame').get_parameter_value().string_value
        self._target_clear_radius_m = self.get_parameter('target_clear_radius_m').get_parameter_value().double_value
        self._target_clear_box_topic = self.get_parameter('target_clear_box_topic').get_parameter_value().string_value
        self._target_clear_padding_m = self.get_parameter('target_clear_padding_m').get_parameter_value().double_value
        self._held_on = self.get_parameter('held_attach').get_parameter_value().bool_value
        self._held_link = self.get_parameter('held_link').get_parameter_value().string_value
        self._held_n = self.get_parameter('held_n_spheres').get_parameter_value().integer_value
        self._held_near_m = self.get_parameter('held_near_m').get_parameter_value().double_value
        self._held_box_stale_s = self.get_parameter('held_box_stale_s').get_parameter_value().double_value
        self._held_target_stale_s = self.get_parameter('held_target_stale_s').get_parameter_value().double_value
        self._held_pad_m = self.get_parameter('held_pad_m').get_parameter_value().double_value
        self._held_latch = HeldLatch(
            self.get_parameter('held_close_below').get_parameter_value().double_value,
            self.get_parameter('held_open_min').get_parameter_value().double_value,
        ) if (self._held_on and HeldLatch is not None) else None
        self._held_attached = False
        self._held_spheres_hand = None  # (n,4) np, hand frame, while attached
        self._finger_width, self._finger_stamp = None, 0.0
        self._held_rise_m = self.get_parameter('held_rise_m').get_parameter_value().double_value
        self._held_detach_below_m = self.get_parameter('held_detach_below_m').get_parameter_value().double_value
        self._held_min_width_m = self.get_parameter('held_min_width_m').get_parameter_value().double_value
        self._held_table_z_m = self.get_parameter('held_table_z_m').get_parameter_value().double_value
        self._held_clear_margin_m = self.get_parameter('held_clear_margin_m').get_parameter_value().double_value
        self._held_latch_z, self._held_candidate = None, False
        self._held_latch_box_z, self._held_fit_cache = None, None
        self._pf_mode = str(self.get_parameter('pf_mode').value)
        self._pf = {k: float(self.get_parameter(k).value) for k in ('pf_radius_m', 'pf_full_radius_m', 'pf_max_weight', 'pf_rot_m_per_rad', 'pf_grasp_timeout_s')}
        self._grasp_msg, self._grasp_rx = None, 0.0
        self._pf_hold = bool(self.get_parameter('pf_hold_after_release').value)
        self._pf_hold_max = float(self.get_parameter('pf_hold_max_s').value)
        self._pf_hold_fade = max(float(self.get_parameter('pf_hold_fade_s').value), 0.0)
        self._pf_lost_t = None                                                  # wall time the grasp target went silent
        self._pf_dist_from = str(self.get_parameter('pf_dist_from').value)
        self._pf_wmax_rot = float(self.get_parameter('pf_max_weight_rot').value)
        if self._pf_wmax_rot < 0.0:
            self._pf_wmax_rot = self._pf['pf_max_weight']
        self._pf_rate = float(self.get_parameter('pf_weight_rate').value)
        self._pf_w, self._pf_t = (0.0, 0.0), None                               # rate-limited (w_pos, w_rot), last time
        self._pf.update(pf_dist_from=self._pf_dist_from, pf_max_weight_rot=self._pf_wmax_rot, pf_weight_rate=self._pf_rate)
        self._pf_delta = None                                                   # (dp, dq wxyz) of the last correction applied
        _esc = float(self.get_parameter('pf_intent_escape_m').value)
        self._pf_intent = (IntentGate(_esc, float(self.get_parameter('pf_intent_reengage_m').value))
                           if IntentGate is not None and _esc > 0.0 else None)
        self._pf.update(pf_intent_escape_m=_esc if self._pf_intent is not None else 0.0)
        # Latest object clear-box from perception: (center_xyz np, half_xyz np, frame_id).
        # Persisted (no timeout) — when the hand loses tracking the object is assumed
        # not to have moved, so the last measured box stays valid.
        self._clear_box = None
        self._clear_box_stamp = 0.0

        # ... (Keeping default paths logic)
        os.environ['SPOT_URDF_PATH'] = os.path.dirname(urdf_path)

        self._log_info('cuRobo MPC Node Starting', event='startup')
        self._log_info(f'Robot config: {robot_config_path}', event='startup')
        self._log_info(f'URDF path: {urdf_path}', event='startup')
        self._log_info(f'Control rate: {self.control_rate} Hz', event='startup')
        self._log_info(f'Use sim: {self.use_sim} ({"arm0_ prefix" if self.use_sim else "arm_ prefix"})', event='startup')
        self._log_info(f'Use ESDF: {self.use_esdf} ({self.esdf_service_name} @ {self.esdf_update_rate} Hz)', event='startup')

        # Initialize cuRobo
        setup_curobo_logger("warn")
        self.tensor_args = TensorDeviceType()

        # Load robot config - need to resolve env vars in paths
        robot_cfg_raw = load_yaml(robot_config_path)["robot_cfg"]
        
        # Update paths in config
        if self.robot != 'franka':
            robot_cfg_raw["kinematics"]["external_asset_path"] = os.path.dirname(urdf_path)
            spheres_path = os.path.join(os.environ['CUROBO_CONFIG_PATH'], 'spheres', 'spot_arm.yml')

        if self.robot == 'franka':
            # The Franka config as-is (node_config/fr3.yml for the FR3): its URDF and spheres resolve from cuRobo's content folder, and its joint
            # names (fr3_joint1..7) are the same in Isaac's fr3.usd and franka_ros2, so no URDF or prefix remap.
            self._log_info('Franka: robot config used as-is', event='config')
        elif self.use_sim:
            # Sim uses arm0_ joint names but standalone_arm_fixed.urdf has arm_ prefix links/joints.
            # Generate a temp URDF with arm_ -> arm0_ so cuRobo's kinematic chain resolves correctly.
            urdf_src = os.path.join(os.path.dirname(urdf_path), 'standalone_arm_fixed.urdf')
            with open(urdf_src, 'r') as f:
                urdf_text = f.read()
            urdf_text = urdf_text.replace('arm_', 'arm0_')
            tmp_urdf = tempfile.NamedTemporaryFile(mode='w', suffix='.urdf', delete=False)
            tmp_urdf.write(urdf_text)
            tmp_urdf.close()
            robot_cfg_raw["kinematics"]["external_asset_path"] = os.path.dirname(tmp_urdf.name)
            robot_cfg_raw["kinematics"]["urdf_path"] = os.path.basename(tmp_urdf.name)
            robot_cfg_raw["kinematics"]["collision_spheres"] = spheres_path
            self._log_info(f'Sim: generated arm0_-prefixed URDF at {tmp_urdf.name}', event='config')
        else:
            # Real: prefix arm_. Remap config arm0_ -> arm_, generate temp URDF and spheres.
            robot_cfg_raw = self._remap_config_prefix(robot_cfg_raw, 'arm0_', 'arm_')
            # Generate temp URDF with arm0_ -> arm_ so cuRobo's kinematic chain resolves correctly.
            urdf_src = os.path.join(os.path.dirname(urdf_path), 'standalone_arm_fixed.urdf')
            with open(urdf_src, 'r') as f:
                urdf_text = f.read()
            urdf_text = urdf_text.replace('arm0_', 'arm_')
            tmp_urdf = tempfile.NamedTemporaryFile(mode='w', suffix='.urdf', delete=False)
            tmp_urdf.write(urdf_text)
            tmp_urdf.close()
            robot_cfg_raw["kinematics"]["external_asset_path"] = os.path.dirname(tmp_urdf.name)
            robot_cfg_raw["kinematics"]["urdf_path"] = os.path.basename(tmp_urdf.name)
            spheres_data = load_yaml(spheres_path)
            spheres_data = self._remap_config_prefix(spheres_data, 'arm0_', 'arm_')
            tmp_spheres = tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False)
            yaml.dump(spheres_data, tmp_spheres)
            tmp_spheres.close()
            robot_cfg_raw["kinematics"]["collision_spheres"] = tmp_spheres.name
            self._log_info(f'Real: remapped config arm0_ -> arm_. Temp URDF: {tmp_urdf.name}, Temp spheres: {tmp_spheres.name}', event='config')
        
        self.robot_cfg = robot_cfg_raw
        self.j_names = self.robot_cfg["kinematics"]["cspace"]["joint_names"]
        self.default_config = self.robot_cfg["kinematics"]["cspace"]["retract_config"]
        # NOTE: previously this added +0.02 m on top of the config buffer (0.005),
        # giving a 0.025 m effective clearance. Combined with the ESDF surface
        # offset (+0.5*voxel) and voxel quantization, the gripper held a ~7 cm
        # standoff from any obstacle — including a leaked target rim — so it could
        # never reach the object surface to grasp. Made it a param (default 0.0 =
        # use the config buffer as-is) so the standoff can be tuned for grasping.
        self.declare_parameter('extra_collision_sphere_buffer', 0.0)
        extra_buffer = self.get_parameter(
            'extra_collision_sphere_buffer').get_parameter_value().double_value
        self.robot_cfg["kinematics"]["collision_sphere_buffer"] += extra_buffer
        self._log_info(
            f'collision_sphere_buffer={self.robot_cfg["kinematics"]["collision_sphere_buffer"]:.4f} m '
            f'(config + extra {extra_buffer:.4f})',
            event='config',
        )

        self._log_info(f'Joint names (URDF): {self.j_names}', event='config')

        # TF buffer (needed for AABB query transformation)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Voxel world: pre-allocates the GPU ESDF buffer — update_voxel_data() fills it in-place
        # Use identity pose - ESDF data coordinates are transformed during AABB query
        world_cfg = WorldConfig.from_dict({
            'voxel': {
                'world_voxel': {
                    'dims': self.__grid_size_m,
                    'pose': [0, 0, 0, 1, 0, 0, 0],  # Identity pose
                    'voxel_size': self.__voxel_size,
                    'feature_dtype': torch.float32,
                },
            },
        })

        self._log_info('Loading MPC solver...', event='mpc')
        mpc_config = MpcSolverConfig.load_from_robot_config(
            self.robot_cfg,
            world_cfg,
            use_cuda_graph=True,
            use_cuda_graph_metrics=False,
            use_cuda_graph_full_step=False,
            self_collision_check=True,
            collision_checker_type=CollisionCheckerType.VOXEL,
            override_particle_file=os.path.join(os.path.dirname(robot_config_path), 'mpc_override.yml'),
            use_mppi=True,
            use_lbfgs=False,
            use_es=False,
            store_rollouts=False,
            step_dt=self.step_dt,
        )

        self.mpc = MpcSolver(mpc_config)
        self._log_info('MPC solver loaded!', event='mpc')
        self._held_verify_spares()

        # Last tracked targets for CSV observability
        self._last_wrist_target = (float('nan'), float('nan'), float('nan'))
        self._last_target_object = (float('nan'), float('nan'), float('nan'))
        self._last_target_dist = float('nan')

        # ... (Keeping MPC init state)
        # Initialize state
        retract_cfg = self.mpc.rollout_fn.dynamics_model.retract_config.clone().unsqueeze(0)
        joint_names = self.mpc.rollout_fn.joint_names

        state = self.mpc.rollout_fn.compute_kinematics(
            CuJointState.from_position(retract_cfg, joint_names=joint_names)
        )
        self.current_state = CuJointState.from_position(retract_cfg, joint_names=joint_names)
        retract_pose = Pose(state.ee_pos_seq.clone(), quaternion=state.ee_quat_seq.clone())

        goal = Goal(
            current_state=self.current_state,
            goal_state=CuJointState.from_position(retract_cfg, joint_names=joint_names),
            goal_pose=retract_pose,
        )

        self.goal_buffer = self.mpc.setup_solve_single(goal, 1)
        self.mpc.update_goal(self.goal_buffer)
        _ = self.mpc.step(self.current_state, max_attempts=2)  # Warm up

        self.__world_collision = self.mpc.world_coll_checker
        self.__cumotion_grid_shape = self.__world_collision.get_voxel_grid('world_voxel').get_grid_shape()[0]

        # Initialize goal pose to use current robot position initially
        self.last_goal_pose = retract_pose

        # State variables
        self.last_goal_pose = None
        self.current_joint_state = None
        self._pose_msg = None
        self.cmd_state_full = None
        self.goal_received = False
        self.joints_received = False
        self._esdf_initialized = not self.use_esdf  # skip gate if ESDF disabled
        self._esdf_call_pending = False  # guard against overlapping async calls
        self._esdf_call_started = 0.0
        self._esdf_request_id = 0
        self._esdf_future = None
        self._last_esdf_wait_log = 0.0
        self._robot_pos_global = None  # Store body position in global frame for ESDF transform

        self._state_lock = threading.Lock()  # protects current_joint_state and _pose_msg

        self.feedback_mode = str(self.get_parameter('feedback_mode').value)
        if self.feedback_mode not in ('commanded', 'measured', 'hybrid'):
            raise ValueError(f"feedback_mode must be 'commanded', 'measured' or 'hybrid', got '{self.feedback_mode}'")
        self.reseed_error = float(self.get_parameter('reseed_error_rad').value)
        self._reseeds = 0
        self._own_steps = 0
        self.max_tracking_error = float(self.get_parameter('max_tracking_error_rad').value)
        self.joint_stale_s = float(self.get_parameter('joint_stale_s').value)
        self._tracking_fault = False  # latched in measured mode; cleared by restarting the node or by ~/set_active true
        self._active = bool(self.get_parameter('start_active').value)
        self._reinit_request = False  # set by ~/set_active true, consumed by the control loop
        self._mode_state = None

        # Debug mode state
        self.debug_pose_index = 0
        self.debug_last_pose_time = self.get_clock().now()
        self.debug_test_poses = self._generate_test_poses()

        # Callback groups
        self._control_cb_group = MutuallyExclusiveCallbackGroup()
        self._sensor_cb_group = MutuallyExclusiveCallbackGroup()
        self._esdf_cb_group = MutuallyExclusiveCallbackGroup()
        self._esdf_client_cb_group = MutuallyExclusiveCallbackGroup()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=1
        )

        # Publishers/Subscribers
        if self.use_sim:
            cmd_topic = '/joint_command_curobo'
            joint_topic = '/joint_states_isaac'
        elif self.use_ros2_control:
            cmd_topic = '/spot_joint_controller/joint_commands'
            joint_topic = '/joint_states'
        else:
            cmd_topic = '/arm/joint_command'
            joint_topic = '/joint_states'

        if self.use_ros2_control and not self.use_sim:
            if JointCommand is None:
                self._log_fatal('use_ros2_control=True but spot_msgs.msg.JointCommand not found!')
                raise ImportError('spot_msgs.msg.JointCommand not available')
            self.cmd_pub = self.create_publisher(JointCommand, cmd_topic, 10)
        elif self.get_parameter('command_type').value == 'joint_trajectory':
            self.cmd_pub = self.create_publisher(JointTrajectory, cmd_topic, 10)
        else:
            self.cmd_pub = self.create_publisher(JointState, cmd_topic, 10)

        # Subscribe to sensors (fast updates)
        self.pose_sub = self.create_subscription(
            PoseStamped,
            '/wrist_pose',
            self.pose_callback,
            qos,
            callback_group=self._sensor_cb_group,
        )
        self.joint_sub = self.create_subscription(
            JointState,
            joint_topic,
            self.joint_state_callback,
            qos,
            callback_group=self._sensor_cb_group,
        )
        self._finger_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self._finger_callback,
            qos,
            callback_group=self._sensor_cb_group,
        )
        
        self._clear_box_sub = self.create_subscription(
            Marker,
            self._target_clear_box_topic,
            self._clear_box_callback,
            10,
            callback_group=self._sensor_cb_group,
        )

        # 2026-11-21: held-object collision model for pad driving while the gripper holds an object.
        # ~/attached_spheres: Float32MultiArray, EITHER empty (= detach) OR exactly N*4 floats [x,y,z,r] in fr3_hand,
        # 1 <= N <= the config's attached_object slots (4). Applied in the control thread (between MPC steps) into the
        # robot config's existing 'attached_object' link; ~/attached_status (JSON) acks state + digest every 0.5 s.
        # Anything malformed is rejected and the previous state is kept (status.error says why).
        self._attach_lock = threading.Lock()
        self._attach_pending = None
        # A/B knob (2026-11-21, pad stutter with the drill held): cap every attached sphere radius at this value [m].
        # Live: `ros2 param set /fr3_joystick_mpc attached_radius_cap 0.06`; 0.15 (default) = no change. The ack digest
        # stays the digest of the RECEIVED model (the teleop's handshake), status.radius_cap reports the cap in force.
        self.declare_parameter('attached_radius_cap', 0.15)
        self._attach_last_data, self._attach_cap_applied = None, 0.15
        self._attach_state = {'attached': False, 'n': 0, 'digest': '', 'error': '', 'applied_ns': 0}
        self._attach_status_pub = self.create_publisher(String, '~/attached_status', 1)
        self._attach_sub = self.create_subscription(Float32MultiArray, '~/attached_spheres',
                                                    self._attached_spheres_callback, 1,
                                                    callback_group=self._sensor_cb_group)
        self.create_timer(0.5, self._publish_attach_status, callback_group=self._sensor_cb_group)

        if self._pf_mode == 'grasp':
            self._grasp_sub = self.create_subscription(PoseStamped, str(self.get_parameter('pf_grasp_topic').value),
                                                       self._grasp_callback, qos, callback_group=self._sensor_cb_group)
        self._log_info(f'Attraction field: {self._pf_mode} {self._pf if self._pf_mode == "grasp" else ""}', event='target_object')
        self._log_info(f'Subscribed to Joint topic: {joint_topic}')
        self._log_info(f'Subscribed to clear-box topic: {self._target_clear_box_topic}')
        self._log_info(f'Publishing to Command topic: {cmd_topic}')
        self._state_pub = self.create_publisher(
            String, '~/state', QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                          durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # Own callback group: in the control loop's group the request waited up to ~1 s behind the 50 Hz timer (run 10-16).
        # The service only sets flags; the control loop applies them at its next step and checks again before publishing.
        self.create_service(SetBool, '~/set_active', self._on_set_active, callback_group=MutuallyExclusiveCallbackGroup())
        self._publish_mode_state('warming' if self._active else 'standby')

        if self.get_parameter('step_on_clock').value:
            from rosgraph_msgs.msg import Clock
            self._next_tick = None
            self.timer = None
            self._clock_sub = self.create_subscription(Clock, '/clock', self._on_clock, 50, callback_group=self._control_cb_group)
            self._log_info('Control loop stepped by /clock (step_on_clock)', event='startup')
        else:
            self.timer = self.create_timer(
                1.0 / self.control_rate,
                self.control_loop,
                callback_group=self._control_cb_group,
            )
        self.step_count = 0
        self.start_time = time.time()

        if True:  # 2026-11-25: use_esdf is a live parameter, so the client + timer always exist
            self.__esdf_client = self.create_client(
                EsdfAndGradients, self.esdf_service_name,
                callback_group=self._esdf_client_cb_group,
            )
            self.__esdf_req = EsdfAndGradients.Request()

            # ESDF update timer - like upstream mesh updates in control loop
            self.esdf_timer = self.create_timer(
                1.0 / self.esdf_update_rate,
                self._update_esdf,
                callback_group=self._esdf_cb_group,
            )
            self._log_info(f'ESDF service: {self.esdf_service_name} @ {self.esdf_update_rate} Hz')
        # `ros2 param set /fr3_joystick_mpc use_esdf false|true` toggles map collision without a restart.
        self.add_on_set_parameters_callback(self._on_set_params_dynamic)

        # Performance monitoring
        self._last_loop_time = time.time()
        self._loop_times = []  # track last N loop durations
        self._step_times = []  # track mpc.step() durations
        self._publish_count = 0
        self._joint_state_age = 0.0  # how old is the joint state data
        self._last_joint_stamp = None

        # GPU monitoring via pynvml - use same device as torch
        self._gpu_monitor_available = False
        try:
            import pynvml
            pynvml.nvmlInit()
            gpu_idx = torch.cuda.current_device()
            self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_idx)
            gpu_name = pynvml.nvmlDeviceGetName(self._gpu_handle)
            self._gpu_monitor_available = True
            self._log_info(f'GPU monitoring enabled: GPU {gpu_idx} ({gpu_name})')
        except Exception as e:
            self._log_warn(f'pynvml not available, using torch.cuda only: {e}')

        self._log_info('=== cuRobo MPC Node Ready ===')
        if self.debug_mode:
            self._log_info('DEBUG MODE ACTIVE - Using test poses')
            self._log_info(f'Will cycle through {len(self.debug_test_poses)} test positions')
            self.goal_received = True  # Auto-ready in debug mode
        else:
            # Get joint topic name for the log message
            joint_topic = '/joint_states_isaac' if self.use_sim else '/joint_states'
            self._log_info(f'Waiting for /wrist_pose and {joint_topic}...')

    # ... (Keeping _generate_test_poses, _euler_to_quaternion, _get_debug_pose, pose_callback, joint_state_callback)

    def _publish_mode_state(self, state):
        if state != self._mode_state:
            self._mode_state = state
            self._state_pub.publish(String(data=state))
            self._log_info(f'MPC state: {state}', event='mode', mode_state=state)

    def _on_set_active(self, request, response):
        with self._state_lock:
            if request.data:
                self._pose_msg = None  # a goal sent before the activation is not a goal for this run
                self._reinit_request = True
            self._active = bool(request.data)
        self._publish_mode_state('warming' if request.data else 'standby')
        response.success = True
        response.message = 'active: re-seeding from the measured joints' if request.data else 'standby: not publishing'
        return response

    def _set_current_state(self, js):
        """Copy a joint state into the MPC start state in place.

        cuRobo's JointState.copy_ leaves the target untouched and returns a clone when the shapes differ, so copying an
        unbatched state from a ROS message ([dof]) into the batched start state ([1, dof]) silently did nothing and the
        MPC kept planning from retract_config (found in Gazebo 10-16). Batch it, fill missing derivatives, and refuse a
        mismatch instead of ignoring it.
        """
        if js.position.dim() == 1:
            js = js.unsqueeze(0)
        zeros = torch.zeros_like(js.position)
        js = CuJointState(
            position=js.position,
            velocity=js.velocity if js.velocity is not None else zeros,
            acceleration=js.acceleration if js.acceleration is not None else zeros,
            jerk=js.jerk if js.jerk is not None else zeros,
            joint_names=js.joint_names,
        )
        if js.position.shape != self.current_state.position.shape:
            raise RuntimeError(f'start state shape {tuple(js.position.shape)} != '
                               f'{tuple(self.current_state.position.shape)}')
        self.current_state.copy_(js)

    def _remap_config_prefix(self, config, old_prefix, new_prefix):
        """Recursively remap string prefixes in a config dict/list."""
        if isinstance(config, dict):
            return {
                (k.replace(old_prefix, new_prefix) if isinstance(k, str) else k):
                self._remap_config_prefix(v, old_prefix, new_prefix)
                for k, v in config.items()
            }
        elif isinstance(config, list):
            return [self._remap_config_prefix(item, old_prefix, new_prefix) for item in config]
        elif isinstance(config, str):
            return config.replace(old_prefix, new_prefix)
        return config

    def _init_csv_logger(self):
        if not self.log_csv_path:
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.log_csv_path = os.path.join(os.getcwd(), f'curobo_mpc_log_{stamp}.csv')

        log_dir = os.path.dirname(self.log_csv_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        self._csv_fields = [
            'timestamp', 'level', 'event', 'message', 'step',
            'wrist_target_x', 'wrist_target_y', 'wrist_target_z',
            'target_object_x', 'target_object_y', 'target_object_z', 'target_distance',
            'pose_error', 'constraint', 'coll_cost', 'evasion_dev',
            'loop_ms', 'mpc_step_ms', 'gap_ms',
            'avg_loop_ms', 'avg_step_ms', 'effective_hz',
            'gpu_util', 'gpu_mem_used_mb', 'gpu_mem_total_mb', 'gpu_temp_c',
            'torch_alloc_mb', 'torch_reserved_mb',
            'js_age_ms', 'publish_count', 'min_dist', 'closest_sphere',
            'cmd_pos', 'curr_pos', 'details'
        ]

        self._csv_lock = threading.Lock()
        self._csv_fh = open(self.log_csv_path, 'a', newline='', encoding='utf-8')
        self._csv_writer = csv.DictWriter(self._csv_fh, fieldnames=self._csv_fields)
        if self._csv_fh.tell() == 0:
            self._csv_writer.writeheader()
            self._csv_fh.flush()

    def _write_csv_log(self, level: str, message: str, event: str = 'general', **fields):
        logger = self.get_logger()
        if level == 'DEBUG':
            logger.debug(message)
        elif level == 'WARN':
            logger.warn(message)
        elif level == 'ERROR':
            logger.error(message)
        elif level == 'FATAL':
            logger.fatal(message)
        else:
            logger.info(message)

        if not hasattr(self, '_csv_writer'):
            return

        row = {k: '' for k in self._csv_fields}
        row['timestamp'] = datetime.now().isoformat(timespec='milliseconds')
        row['level'] = level
        row['event'] = event
        row['message'] = message

        details_parts = []
        for key, value in fields.items():
            if key in row:
                row[key] = value
            else:
                details_parts.append(f'{key}={value}')
        row['details'] = ';'.join(details_parts)

        with self._csv_lock:
            self._csv_writer.writerow(row)
            self._csv_fh.flush()

    def _log_info(self, message: str, event: str = 'general', **fields):
        fields.pop('once', None)
        throttle_key = fields.pop('throttle_key', None)
        if throttle_key is not None:
            if not hasattr(self, '_info_last_log'):
                self._info_last_log = {}
            now = time.monotonic()
            if now - self._info_last_log.get(throttle_key, -float('inf')) < 5.0:
                return
            self._info_last_log[throttle_key] = now
        self._write_csv_log('INFO', message, event=event, **fields)

    def _log_warn(self, message: str, event: str = 'general', **fields):
        fields.pop('once', None)
        self._write_csv_log('WARN', message, event=event, **fields)

    def _log_error(self, message: str, event: str = 'general', **fields):
        fields.pop('once', None)
        self._write_csv_log('ERROR', message, event=event, **fields)

    def _log_debug(self, message: str, event: str = 'general', **fields):
        fields.pop('once', None)
        self._write_csv_log('DEBUG', message, event=event, **fields)

    def _log_fatal(self, message: str, event: str = 'general', **fields):
        fields.pop('once', None)
        self._write_csv_log('FATAL', message, event=event, **fields)

    def _log_gate(self, key: str, message: str, level: str = 'INFO', period: float = 1.0):
        """Throttled per-key logging for control-loop early-return reasons.

        Lets us see which gate is parking the loop without flooding at 50 Hz.
        """
        if not hasattr(self, '_gate_last_log'):
            self._gate_last_log = {}
        now = time.time()
        if now - self._gate_last_log.get(key, 0.0) >= period:
            self._gate_last_log[key] = now
            self._write_csv_log(level, message, event='gate')



    def _generate_test_poses(self):
        """Generate a list of test poses for debug mode."""
        # Define test positions in front of the robot (x forward, z up)
        # These are reachable positions for the Spot arm
        test_poses = [
            # (x, y, z, roll, pitch, yaw) - position + euler angles
            (0.5, 0.0, 0.0, 0.0, 0.0, 0.0),      # Forward center
            (0.4, 0.2, 0.1, 0.0, 0.0, 0.0),      # Forward right up
            (0.4, -0.2, 0.1, 0.0, 0.0, 0.0),     # Forward left up
            (0.5, 0.0, -0.2, 0.0, 0.5, 0.0),     # Forward center down (pitched)
            (0.3, 0.3, 0.2, 0.0, 0.0, 0.5),      # Right high
            (0.3, -0.3, 0.2, 0.0, 0.0, -0.5),    # Left high
            (0.6, 0.0, 0.1, 0.0, -0.3, 0.0),     # Extended forward
            (0.35, 0.0, 0.3, 0.0, -0.8, 0.0),    # High center
        ]
        return test_poses

    def _euler_to_quaternion(self, roll, pitch, yaw):
        """Convert euler angles to quaternion (w, x, y, z)."""
        cr = math.cos(roll / 2)
        sr = math.sin(roll / 2)
        cp = math.cos(pitch / 2)
        sp = math.sin(pitch / 2)
        cy = math.cos(yaw / 2)
        sy = math.sin(yaw / 2)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        return (w, x, y, z)

    def _get_debug_pose(self):
        """Get current debug pose, cycling through test poses."""
        now = self.get_clock().now()
        elapsed = (now - self.debug_last_pose_time).nanoseconds / 1e9

        if elapsed >= self.debug_pose_duration:
            self.debug_pose_index = (self.debug_pose_index + 1) % len(self.debug_test_poses)
            self.debug_last_pose_time = now
            pose_data = self.debug_test_poses[self.debug_pose_index]
            self._log_info(
                f'DEBUG: Switching to pose {self.debug_pose_index}: '
                f'pos=({pose_data[0]:.2f}, {pose_data[1]:.2f}, {pose_data[2]:.2f})'
            )

        pose_data = self.debug_test_poses[self.debug_pose_index]
        x, y, z, roll, pitch, yaw = pose_data
        w, qx, qy, qz = self._euler_to_quaternion(roll, pitch, yaw)

        position = self.tensor_args.to_device([x, y, z])
        quaternion = self.tensor_args.to_device([w, qx, qy, qz])

        return Pose(position=position, quaternion=quaternion)

    def pose_callback(self, msg: PoseStamped):
        """Handle incoming pose goal (position + orientation)."""
        if self.debug_mode:
            return

        # Respect startup delay — tensor update happens in control_loop
        if time.time() - self.start_time < self.startup_delay:
            return

        with self._state_lock:
            self._pose_msg = msg
            self.goal_received = True

    def _grasp_callback(self, msg: PoseStamped):
        with self._state_lock:
            self._grasp_msg, self._grasp_rx = msg, time.time()

    def _apply_grasp_attraction(self):
        """pf_mode 'grasp': pull goal_buffer's pose toward the selected grasp's 6D pose, harder the closer it is."""
        with self._state_lock:
            g, rx = self._grasp_msg, self._grasp_rx
        pose = self.goal_buffer.goal_pose
        if g is None or time.time() - rx > self._pf['pf_grasp_timeout_s']:
            self._pf_w, self._pf_t = (0.0, 0.0), None                           # next target ramps in from zero
            if self._pf_intent is not None:
                self._pf_intent.reset()                                         # next target starts with the full field
            if self._pf_hold and self._pf_delta is not None:                  # target gone (gripper closing): keep the last correction
                dp, dq = self._pf_delta
                now = time.time()
                if self._pf_lost_t is None:
                    self._pf_lost_t = now
                k = _pf_hold_factor(now - self._pf_lost_t, self._pf_hold_max, self._pf_hold_fade)
                if k <= 0.0:                                                    # expired: back to the operator's own goal
                    self._pf_delta, self._pf_lost_t = None, None
                    self._log_info('Grasp attraction released: held correction expired', event='target_object', step=self.step_count)
                    return
                dp, dq = k * np.asarray(dp, float), _qpow(dq, k)
                p_o = pose.position.cpu().numpy().reshape(-1)[:3]; q_o = pose.quaternion.cpu().numpy().reshape(-1)[:4]
                pose.position.copy_(self.tensor_args.to_device(p_o + dp).view_as(pose.position))
                pose.quaternion.copy_(self.tensor_args.to_device(_qmul(dq, q_o / np.linalg.norm(q_o))).view_as(pose.quaternion))
                if self.step_count % 25 == 0:
                    self._log_info(f'Grasp attraction released, holding correction dp={np.round(dp, 3).tolist()} m (k={k:.2f})', event='target_object', step=self.step_count)
            return
        self._pf_lost_t = None                                                  # a live target: the hold clock restarts at the next loss
        if g.header.frame_id and g.header.frame_id != self.target_frame:
            self._log_warn(f'grasp target in {g.header.frame_id}, expected {self.target_frame}: ignored', event='target_object')
            return
        p_o = pose.position.cpu().numpy().reshape(-1)[:3]
        q_o = pose.quaternion.cpu().numpy().reshape(-1)[:4]                     # w x y z
        p_g = np.array([g.pose.position.x, g.pose.position.y, g.pose.position.z])
        q_g = np.array([g.pose.orientation.w, g.pose.orientation.x, g.pose.orientation.y, g.pose.orientation.z])
        q_o, q_g = q_o / np.linalg.norm(q_o), q_g / np.linalg.norm(q_g)
        dot = float(np.dot(q_o, q_g))
        if dot < 0.0:
            q_g, dot = -q_g, -dot
        if self._pf_dist_from == 'hand':                                        # distance from where the hand IS
            fk = self.mpc.rollout_fn.compute_kinematics(self.current_state)
            p_r = fk.ee_pos_seq.cpu().numpy().reshape(-1)[:3]
            q_r = fk.ee_quat_seq.cpu().numpy().reshape(-1)[:4]
            q_r = q_r / np.linalg.norm(q_r)
        else:
            p_r, q_r = p_o, q_o
        ang = 2.0 * math.acos(min(1.0, abs(float(np.dot(q_r, q_g)))))
        d = float(np.linalg.norm(p_g - p_r)) + self._pf['pf_rot_m_per_rad'] * ang
        r1, r0 = self._pf['pf_radius_m'], self._pf['pf_full_radius_m']
        sm = min(max((r1 - d) / max(r1 - r0, 1e-6), 0.0), 1.0)
        sm = sm * sm * (3.0 - 2.0 * sm)
        wt_p, wt_r = self._pf['pf_max_weight'] * sm, self._pf_wmax_rot * sm
        f_int = self._pf_intent.update(p_o, p_g) if self._pf_intent is not None else 1.0
        wt_p, wt_r = wt_p * f_int, wt_r * f_int                                 # the stick wins when it pulls away
        now = time.time()
        if self._pf_rate > 0.0:                                                 # weights cannot jump
            dw = self._pf_rate * (now - self._pf_t if self._pf_t is not None else 0.0)
            w_p0, w_r0 = self._pf_w
            w = w_p0 + min(max(wt_p - w_p0, -dw), dw)
            w_r = w_r0 + min(max(wt_r - w_r0, -dw), dw)
        else:
            w, w_r = wt_p, wt_r
        self._pf_w, self._pf_t = (w, w_r), now
        self._last_target_dist = d
        if w > 0.0 or w_r > 0.0:
            if dot > 0.9995:
                q = q_o + w_r * (q_g - q_o)
            else:
                th = math.acos(dot)
                q = (math.sin((1.0 - w_r) * th) * q_o + math.sin(w_r * th) * q_g) / math.sin(th)
            q = q / np.linalg.norm(q)
            pose.position.copy_(self.tensor_args.to_device(p_o + w * (p_g - p_o)).view_as(pose.position))
            pose.quaternion.copy_(self.tensor_args.to_device(q).view_as(pose.quaternion))
            self._pf_delta = (w * (p_g - p_o), _qmul(q, _qconj(q_o)))
        else:
            self._pf_delta = None
        if self.step_count % 25 == 0:
            self._log_info(f'Grasp attraction w={w:.2f} w_rot={w_r:.2f} f_intent={f_int:.2f} d={d:.3f} from {self._pf_dist_from} '
                           f'(dp={np.linalg.norm(p_g - p_r):.3f} m, ang={math.degrees(ang):.1f} deg; '
                           f'goal->grasp {np.linalg.norm(p_g - p_o):.3f} m)',
                           event='target_object', step=self.step_count, target_distance=d)

    def joint_state_callback(self, msg: JointState):
        """Handle incoming joint state."""
        with self._state_lock:
            self.current_joint_state = msg
            self._last_joint_stamp = time.time()
            self.joints_received = True

    def _update_esdf(self):
        """Query nvblox in its global frame, computing AABB from current robot TF."""
        if not self.use_esdf:
            return
        if time.time() - self.start_time < self.startup_delay:
            return
        if self._esdf_call_pending:
            if time.monotonic() - self._esdf_call_started < 1.0:
                return
            # A vanished service can leave a future unresolved forever. Retire
            # its generation BEFORE cancellation; late replies must never
            # replace a newer map or renew map freshness.
            self._esdf_request_id += 1
            self._esdf_call_pending = False
            if self._esdf_future is not None:
                self._esdf_future.cancel()
            self._log_warn('ESDF request timed out; retrying discovery/query', event='esdf')
        if not self.__esdf_client.service_is_ready():
            self.get_logger().warn('ESDF service not ready, skipping.', skip_first=True)
            return

        # Look up robot base position in nvblox's global frame
        try:
            tf_global_from_base = self.tf_buffer.lookup_transform(
                self._esdf_global_frame,
                self._esdf_query_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.1),
            )
        except Exception as e:
            self._log_warn(
                f'TF {self._esdf_query_frame}→{self._esdf_global_frame} unavailable: {e}',
                event='esdf'
            )
            return

        t = tf_global_from_base.transform.translation
        q = tf_global_from_base.transform.rotation
        robot_pos = np.array([t.x, t.y, t.z])

        # Rotate grid_center_m offset by robot orientation, then add robot position
        q_arr = np.array([q.x, q.y, q.z, q.w])
        gc = np.array(self.__grid_center_m, dtype=float)
        gc_rotated = self._rotate_by_quat(gc, q_arr)
        grid_center_global = robot_pos + gc_rotated

        # Store robot_pos for ESDF origin transformation in _parse_esdf_response
        self._robot_pos_global = robot_pos.copy()

        min_corner = grid_center_global - np.array(self.__grid_size_m) / 2.0

        self._log_info(
            f'ESDF AABB in {self._esdf_global_frame}: '
            f'robot=({robot_pos[0]:.2f},{robot_pos[1]:.2f},{robot_pos[2]:.2f}) '
            f'min=({min_corner[0]:.2f},{min_corner[1]:.2f},{min_corner[2]:.2f})',
            event='esdf'
        , throttle_key='esdf_848')

        self.__esdf_req.update_esdf = True
        self.__esdf_req.visualize_esdf = False
        self.__esdf_req.use_aabb = True
        self.__esdf_req.frame_id = self._esdf_global_frame
        self.__esdf_req.aabb_min_m = Point(
            x=float(min_corner[0]), y=float(min_corner[1]), z=float(min_corner[2]))
        self.__esdf_req.aabb_size_m = Vector3(
            x=float(self.__grid_size_m[0]),
            y=float(self.__grid_size_m[1]),
            z=float(self.__grid_size_m[2]),
        )

        # Target clear (catch-all for residual leaks). Reset every call, then populate
        # an object-sized AABB (perception clear-box) or a fallback sphere, in the ESDF
        # global frame. See _build_target_clear.
        aabb_min, aabb_size, sph_center, sph_radius = self._build_target_clear()
        self.__esdf_req.aabbs_to_clear_min_m = aabb_min
        self.__esdf_req.aabbs_to_clear_size_m = aabb_size
        self.__esdf_req.spheres_to_clear_center_m = sph_center
        self.__esdf_req.spheres_to_clear_radius_m = sph_radius

        self._esdf_call_pending = True
        self._esdf_call_started = time.monotonic()
        self._esdf_request_id += 1
        request_id = self._esdf_request_id
        t0 = time.time()
        future = self.__esdf_client.call_async(self.__esdf_req)
        self._esdf_future = future
        future.add_done_callback(lambda f: self._on_esdf_response(f, t0, request_id))

    @staticmethod
    def _rotate_by_quat(v: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Rotate vector v by quaternion q (x,y,z,w)."""
        qx, qy, qz, qw = q
        # v' = v + 2*qw*(q_vec × v) + 2*(q_vec × (q_vec × v))
        u = np.array([qx, qy, qz])
        return v + 2.0 * qw * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))

    @staticmethod
    def _rotate_by_quat_inverse(v: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Rotate vector v by inverse of quaternion q (x,y,z,w)."""
        qx, qy, qz, qw = q
        # Inverse rotation uses negative vector part (conjugate)
        u = np.array([-qx, -qy, -qz])
        return v + 2.0 * qw * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))

    # ---- held-object spheres (2026-11-21) ------------------------------------------------------------------------
    def _attached_spheres_callback(self, msg: Float32MultiArray):
        with self._attach_lock:
            self._attach_pending = [float(v) for v in msg.data]

    @staticmethod
    def attach_digest(spheres) -> str:
        """Digest shared with the teleop: float32 [N,4] rounded to 0.1 mm."""
        sp = np.round(np.asarray(spheres, np.float32).reshape(-1, 4), 4).astype(np.float32)
        return hashlib.sha1(sp.tobytes()).hexdigest()[:12]

    def _apply_attached_spheres(self):
        with self._attach_lock:
            data, self._attach_pending = self._attach_pending, None
        try:
            cap = float(self.get_parameter('attached_radius_cap').value)
        except Exception:
            cap = 0.15
        cap = min(0.15, max(0.005, cap))
        if data is None and cap != self._attach_cap_applied and self._attach_last_data:
            data = list(self._attach_last_data)                 # cap changed live: re-apply the last model
        if data is None:
            return
        try:
            cfg = self.mpc.kinematics.kinematics_config
            slots = cfg.get_number_of_spheres('attached_object')
            if len(data) == 0:
                cfg.detach_object('attached_object')
                new = {'attached': False, 'n': 0, 'digest': ''}
            else:
                if len(data) % 4 != 0 or not 1 <= len(data) // 4 <= slots:
                    raise ValueError(f'expected N*4 floats with 1<=N<={slots}, got {len(data)}')
                sp = np.asarray(data, np.float64).reshape(-1, 4)
                if not np.all(np.isfinite(sp)):
                    raise ValueError('non-finite sphere value')
                if np.any(sp[:, 3] < 0.005) or np.any(sp[:, 3] > 0.15):
                    raise ValueError('sphere radius outside [0.005, 0.15] m')
                if np.any(np.linalg.norm(sp[:, :3], axis=1) > 0.45):
                    raise ValueError('sphere centre > 0.45 m from fr3_hand')
                full = np.zeros((slots, 4), np.float32)
                full[:, 3] = -100.0  # unused slots disabled, same convention as detach_object
                full[:len(sp)] = sp.astype(np.float32)
                full[:len(sp), 3] = np.minimum(full[:len(sp), 3], cap)
                cur = cfg.get_link_spheres('attached_object')
                cfg.attach_object(sphere_tensor=torch.as_tensor(full, dtype=cur.dtype, device=cur.device),
                                  link_name='attached_object')
                new = {'attached': True, 'n': int(len(sp)), 'digest': self.attach_digest(sp)}
            try:  # every rollout must see the same sphere tensor (shared kinematics config)
                ptrs = {self.mpc.kinematics.kinematics_config.link_spheres.data_ptr()}
                for r in [self.mpc.rollout_fn, getattr(self.mpc.solver, 'safety_rollout', None)] + \
                         [getattr(o, 'rollout_fn', None) for o in getattr(self.mpc.solver, 'optimizers', [])]:
                    if r is not None:
                        ptrs.add(r.dynamics_model.robot_model.kinematics_config.link_spheres.data_ptr())
                new['shared'] = len(ptrs) == 1
            except Exception as exc:
                new['shared'] = None
                new['shared_error'] = str(exc)[:120]
            if new.get('shared') is False:
                cfg.detach_object('attached_object')
                raise RuntimeError('rollouts do not share the sphere tensor; attach refused')
            new.update(error='', applied_ns=self.get_clock().now().nanoseconds, radius_cap=cap)
            self._attach_last_data = list(data) if len(data) else None
            self._attach_cap_applied = cap
            self._attach_state = new
            self._log_info(f'attached_object updated: {new}', event='attach')
        except Exception as exc:
            st = dict(self._attach_state)
            st['error'] = str(exc)[:200]
            self._attach_state = st
            self._log_warn(f'attached_object update REJECTED: {exc}', event='attach')

    def _publish_attach_status(self):
        st = dict(self._attach_state)
        st['stamp_ns'] = self.get_clock().now().nanoseconds
        st['active'] = bool(self._active)
        self._attach_status_pub.publish(String(data=json.dumps(st)))

    def _clear_box_callback(self, msg: Marker):
        """Store the latest object clear-box (CUBE Marker) from perception. The box is
        axis-aligned in msg.header.frame_id with full size in msg.scale. Persisted; used
        to clear an object-sized AABB from the ESDF in _update_esdf."""
        try:
            center = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
            half = 0.5 * np.array([msg.scale.x, msg.scale.y, msg.scale.z])
            frame = msg.header.frame_id or self._esdf_global_frame
            if not np.all(np.isfinite(center)) or not np.all(np.isfinite(half)):
                return
            self._clear_box = (center, half, frame)
            self._clear_box_stamp = time.time()
        except Exception as e:
            self._log_warn(f'clear-box parse failed: {e}', event='esdf')

    def _held_models(self):
        """Every CudaRobotModel in the MPC (mpc/aux/safety/optimizer
        rollouts). Each keeps its OWN sphere tensors, so attach/detach
        must hit all of them; deduped by id, never raises."""
        out, seen = [], set()
        cands = [getattr(self.mpc, 'rollout_fn', None)]
        solver = getattr(self.mpc, 'solver', None)
        cands.append(getattr(solver, 'safety_rollout', None))
        for opt in getattr(solver, 'optimizers', None) or []:
            for attr in ('rollout_fn', 'rollout', 'model_rollout'):
                cands.append(getattr(opt, attr, None))
        for arm in cands:
            try:
                m = arm.dynamics_model.robot_model
            except AttributeError:
                continue
            if id(m) in seen:
                continue
            seen.add(id(m))
            out.append(m)
        return out

    def _held_verify_spares(self):
        """After solver load: every model must carry held_n spare spheres
        on held_link. If not, the feature disables itself loudly instead
        of writing wrong-shaped tensors."""
        if not self._held_on or HeldLatch is None:
            return
        try:
            models = self._held_models()
            bad = []
            for m in models:
                try:
                    s = m.kinematics_config.get_link_spheres(self._held_link)
                except Exception:
                    bad.append('missing-link')
                    continue
                if tuple(s.shape) != (self._held_n, 4):
                    bad.append(str(tuple(s.shape)))
            if not models or bad:
                self._held_on, self._held_latch = False, None
                self._log_error(f'held_attach disabled: spares {bad} '
                                f'over {len(models)} models', event='held')
            else:
                self._log_info(f'held_attach armed: {self._held_n} spares '
                               f'on {self._held_link} x{len(models)} models',
                               event='held')
        except Exception as e:
            self._held_on, self._held_latch = False, None
            self._log_error(f'held_attach disabled: {e}', event='held')

    def _finger_callback(self, msg: JointState):
        """Dedicated width feed: the control joint stream may drop the
        finger joints, so read them separately (RAL point 5)."""
        try:
            d = dict(zip(msg.name, msg.position))
            w = d['fr3_finger_joint1'] + d['fr3_finger_joint2']
        except (KeyError, TypeError):
            return
        with self._state_lock:
            self._finger_width, self._finger_stamp = w, time.time()

    def _held_width(self, js_msg):
        try:
            with self._state_lock:
                w, stamp = self._finger_width, self._finger_stamp
            if w is not None and time.time() - stamp < 1.0:
                return w
        except Exception:
            pass
        try:
            d = dict(zip(js_msg.name, js_msg.position))
            return d['fr3_finger_joint1'] + d['fr3_finger_joint2']
        except (KeyError, TypeError, AttributeError):
            return None

    def _held_hand_fk(self):
        """Hand pos + quat (wxyz) from FK, or (None, None). Lock-free like
        the PF hand branch: control thread only."""
        try:
            fk = self.mpc.rollout_fn.compute_kinematics(self.current_state)
            hp = fk.ee_pos_seq.cpu().numpy().reshape(-1)[:3]
            hq = fk.ee_quat_seq.cpu().numpy().reshape(-1)[:4]
            return hp, hq / np.linalg.norm(hq)
        except Exception:
            return None, None

    def _held_box_link0(self):
        """Latest clear-box as (center, half) in target_frame, via TF when
        the Marker lives elsewhere (live: 'world'). None on any failure."""
        if self._clear_box is None:
            return None
        c, half, frame = self._clear_box
        if frame == self.target_frame:
            return np.array(c, float), np.array(half, float)
        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            tt, q = tf.transform.translation, tf.transform.rotation
            R = self._quat_to_matrix(q.x, q.y, q.z, q.w)
            cg = R @ np.asarray(c, float) + np.array([tt.x, tt.y, tt.z])
            return cg, np.abs(R) @ np.asarray(half, float)
        except Exception as e:
            self._log_warn(f'held box TF {frame}->{self.target_frame} '
                           f'failed: {e}', event='held')
            return None

    def _held_fit_now(self, hp, hq):
        """Hand-frame spheres over the current box (fresh only). None when
        stale/missing/untransformable (caller falls back, never NaN)."""
        if (self._clear_box is None or time.time() - self._clear_box_stamp
                > self._held_box_stale_s):
            return None
        bl = self._held_box_link0()
        if bl is None:
            return None
        c, half = bl
        R = self._quat_to_matrix(hq[1], hq[2], hq[3], hq[0])
        T = np.eye(4)
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ hp
        try:
            return fit_hand_spheres(c, half, T, n=self._held_n,
                                    pad_m=self._held_pad_m)
        except ValueError as e:
            self._log_warn(f'held fit failed ({e})', event='held')
            return None

    def _held_on_latch(self, width):
        """Close verdict, evaluated NOW (not at attach height): fingers
        held apart + fresh target + hand at it means holding. A fresh box
        is fitted + cached now: perception may die under occlusion, but
        the drill is rigid in the hand."""
        hp, hq = self._held_hand_fk()
        self._held_fit_cache = None
        if hp is None:
            self._held_latch_z, self._held_candidate = None, False
            self._log_warn('held latch without FK: no attach', event='held')
            return
        self._held_latch_z = float(hp[2])
        with self._state_lock:
            g, rx = self._grasp_msg, self._grasp_rx
        tgt = None
        if g is not None and time.time() - rx <= self._held_target_stale_s:
            tgt = np.array([g.pose.position.x, g.pose.position.y, g.pose.position.z])
        ok, reason = _held_verdict(width, hp, tgt, self._held_near_m,
                                   self._held_min_width_m)
        self._held_candidate = bool(ok)
        self._held_latch_box_z = None
        if ok:
            bl = self._held_box_link0()
            if bl is not None:
                self._held_latch_box_z = float(bl[0][2])
            fit = self._held_fit_now(hp, hq)
            if fit is not None:
                self._held_fit_cache = fit
        self._log_info(f'HELD latched at z={self._held_latch_z:.3f}: {reason} '
                       f'(fit cached: {self._held_fit_cache is not None})',
                       event='held', step=self.step_count)

    def _held_tick(self, js_msg):
        """Per control tick (steady state only): latch at close, attach
        after +rise (never into the table), detach on descend/reopen.
        Never raises into the control loop."""
        if not self._held_on or self._held_latch is None:
            return
        try:
            w = self._held_width(js_msg)
            ev = self._held_latch.update(w)
            if ev == 'latched':
                self._held_on_latch(w)
            elif ev == 'released':
                self._held_latch_z, self._held_candidate = None, False
                self._held_latch_box_z, self._held_fit_cache = None, None
                self._held_detach('reopened')
            elif (self._held_latch.held and self._held_candidate
                    and self._held_latch_z is not None):
                hp, _ = self._held_hand_fk()
                if hp is None:
                    return
                if (not self._held_attached
                        and hp[2] >= self._held_latch_z + self._held_rise_m):
                    self._held_try_attach(w)
                elif self._held_attached:
                    if not _held_attached_holds(w, self._held_min_width_m):
                        self._held_candidate = False
                        self._held_detach('fingers-closed-empty')
                    elif hp[2] < self._held_latch_z + self._held_detach_below_m:
                        self._held_detach('descended')
        except Exception as e:
            self._log_warn(f'held tick failed: {e}', event='held')

    def _held_pick_spheres(self, hp, hq):
        """Source order (RAL B2): latch cache first (hand frame, rides the
        hand); live box only with no cache AND visibly risen with the hand
        (a latched tracker keeps a fresh stamp on a table-frozen box);
        fallback last, refused below latch height. (spheres|None, src)."""
        if self._held_fit_cache is not None:
            return self._held_fit_cache, 'latch-fit'
        if self._held_latch_box_z is not None:
            bl = self._held_box_link0()
            if (bl is not None and self._clear_box is not None
                    and time.time() - self._clear_box_stamp <= self._held_box_stale_s
                    and float(bl[0][2]) >= self._held_latch_box_z
                    + 0.5 * self._held_rise_m):
                fit = self._held_fit_now(hp, hq)
                if fit is not None:
                    return fit, 'clear-box'
        fb = fallback_spheres(n=self._held_n)
        try:
            if _held_lowest(fb, hp, hq) >= self._held_latch_z:
                return fb, 'fallback'
        except (ValueError, TypeError):
            pass
        self._log_gate('held-refuse', 'HELD attach refused: no cache, live '
                       'box unrisen, fallback below latch height', period=5.0)
        return None, 'refused'

    def _held_try_attach(self, width):
        if not self._held_candidate:
            return
        ok, reason = _held_floor_ok(width, self._held_min_width_m)
        if not ok:
            if reason == 'no-width':
                self._log_gate('held-nofloor', 'HELD attach waiting: no width '
                               'evidence', period=5.0)
                return
            self._held_candidate = False
            self._log_info(f'HELD attach refused: settled width {width:.3f} m '
                           f'below floor (empty close)', event='held',
                           step=self.step_count)
            return
        hp, hq = self._held_hand_fk()
        if hp is None:
            self._log_warn('held attach skipped (FK failed)', event='held')
            return
        spheres, src = self._held_pick_spheres(hp, hq)
        if spheres is None:
            return  # refusal logged; stay pending
        try:
            bottom = _held_lowest(spheres, hp, hq)
        except ValueError:
            return
        if bottom < self._held_table_z_m + self._held_clear_margin_m:
            self._log_gate('held-need', f'HELD attach waiting: lowest sphere '
                           f'{bottom:.3f} m under table+margin; rising further',
                           period=5.0)
            return  # stay pending; the rise continues
        n_ok, n_models = 0, 0
        for m in self._held_models():
            n_models += 1
            try:
                kc = m.kinematics_config
                cur = kc.get_link_spheres(self._held_link)
                if tuple(cur.shape) != (self._held_n, 4):
                    continue
                import torch as _t
                kc.attach_object(
                    sphere_tensor=_t.as_tensor(spheres, dtype=cur.dtype,
                                              device=cur.device),
                    link_name=self._held_link)
                n_ok += 1
            except Exception as e:
                self._log_warn(f'held attach failed on a model: {e}', event='held')
        if n_ok:
            self._held_attached, self._held_spheres_hand = True, spheres
            self._log_info(f'HELD attach ({src}): {n_ok}/{n_models} models, '
                           f'r_max={float(spheres[:, 3].max()):.3f} m',
                           event='held', step=self.step_count)
        else:
            self._log_error('HELD attach failed on every model', event='held')

    def _held_detach(self, why):
        if not self._held_attached:
            return
        for m in self._held_models():
            try:
                m.kinematics_config.detach_object(self._held_link)
            except Exception:
                pass
        self._held_attached, self._held_spheres_hand = False, None
        self._log_info(f'HELD detach ({why})', event='held', step=self.step_count)

    def _held_clear_spheres(self):
        """While attached, the drill's own voxels must stay cleared from
        the ESDF (the segmenter masks robot spheres, not the attached
        drill): the fitted spheres, hand frame -> global frame."""
        if not self._held_attached or self._held_spheres_hand is None:
            return [], []
        try:
            tf = self.tf_buffer.lookup_transform(
                self._esdf_global_frame, 'fr3_hand', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            tt = tf.transform.translation
            q = tf.transform.rotation
            R = self._quat_to_matrix(q.x, q.y, q.z, q.w)
            p = np.array([tt.x, tt.y, tt.z])
            S = self._held_spheres_hand
            G = (R @ S[:, :3].T).T + p
            return ([Point(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in G],
                    [float(r) for r in S[:, 3]])
        except Exception as e:
            self._log_warn(f'held clear TF failed: {e}', event='held')
            return [], []

    def _build_target_clear(self):
        aabb_min, aabb_size, sph_c, sph_r = self._build_target_clear_base()
        ec, er = self._held_clear_spheres()
        return (aabb_min, aabb_size, list(sph_c) + ec, list(sph_r) + er)

    def _build_target_clear_base(self):
        """Return (aabb_min_pts, aabb_size_vecs, sphere_centers, sphere_radii) lists to
        clear the target from the ESDF, expressed in self._esdf_global_frame.

        Preferred: the perception-measured object AABB (self._clear_box), re-enclosed
        from its own frame into the global frame (h'_i = sum_j |R_ij| h_j) and padded.
        Fallback: a sphere of target_clear_radius_m at target_clear_frame."""
        if self._clear_box is not None:
            center, half, frame = self._clear_box
            try:
                if frame != self._esdf_global_frame:
                    tf = self.tf_buffer.lookup_transform(
                        self._esdf_global_frame, frame, rclpy.time.Time(),
                        timeout=rclpy.duration.Duration(seconds=0.05))
                    tt = tf.transform.translation
                    q = tf.transform.rotation
                    R = self._quat_to_matrix(q.x, q.y, q.z, q.w)
                    center_g = R @ center + np.array([tt.x, tt.y, tt.z])
                    half_g = np.abs(R) @ half
                else:
                    center_g = center
                    half_g = half
                half_g = half_g + self._target_clear_padding_m
                min_corner = center_g - half_g
                size = 2.0 * half_g
                self._log_info(
                    f'ESDF clear AABB @{frame} center=({center_g[0]:.2f},{center_g[1]:.2f},'
                    f'{center_g[2]:.2f}) size=({size[0]:.2f},{size[1]:.2f},{size[2]:.2f})',
                    event='esdf', throttle_key='esdf_940')
                return (
                    [Point(x=float(min_corner[0]), y=float(min_corner[1]), z=float(min_corner[2]))],
                    [Vector3(x=float(size[0]), y=float(size[1]), z=float(size[2]))],
                    [], [],
                )
            except Exception as e:
                self._log_warn(f'clear-box transform failed, falling back to sphere: {e}',
                               event='esdf')
        # Fallback sphere
        if self._target_clear_radius_m > 0.0:
            try:
                tf = self.tf_buffer.lookup_transform(
                    self._esdf_global_frame, self._target_clear_frame, rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=0.05))
                ct = tf.transform.translation
                self._log_info(
                    f'ESDF clear sphere @{self._target_clear_frame} '
                    f'({ct.x:.2f},{ct.y:.2f},{ct.z:.2f}) r={self._target_clear_radius_m:.2f}m',
                    event='esdf', throttle_key='esdf_959')
                return (
                    [], [],
                    [Point(x=float(ct.x), y=float(ct.y), z=float(ct.z))],
                    [float(self._target_clear_radius_m)],
                )
            except Exception as e:
                self._log_warn(
                    f'target clear TF {self._target_clear_frame}→{self._esdf_global_frame} '
                    f'unavailable: {e}', event='esdf')
        return [], [], [], []

    def _quat_to_matrix(self, qx, qy, qz, qw):
        """3x3 rotation matrix from quaternion (x,y,z,w)."""
        n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if n == 0.0:
            return np.eye(3)
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
        return np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ])

    def _on_esdf_response(self, future, t0: float, request_id=None):
        if request_id is not None and request_id != self._esdf_request_id:
            return
        self._esdf_call_pending = False
        if request_id is not None and time.monotonic() - self._esdf_call_started >= 1.0:
            self._log_warn('Late ESDF response discarded', event='esdf')
            return
        try:
            response = future.result()
        except Exception as e:
            self._log_error(f'ESDF service call failed: {e}')
            return
        elapsed_ms = (time.time() - t0) * 1000
        self._log_info(
            f'ESDF service responded in {elapsed_ms:.0f}ms | queried frame: {self._esdf_global_frame}',
            event='esdf'
        , throttle_key='esdf_999')

        if response is None or not response.success:
            try:
                frames = self.tf_buffer.all_frames_as_string()
                self._log_error(
                    f'ESDF service returned failure (queried frame_id={self._esdf_global_frame})\n'
                    f'TF tree:\n{frames}'
                )
            except Exception:
                self._log_error(f'ESDF service returned failure (queried frame_id={self._esdf_global_frame})')
            return

        esdf_grid = self._parse_esdf_response(response)
        if esdf_grid is None:
            return

        if not self.use_esdf:  # switched off while this reply was in flight: keep the grid empty
            return
        self.__world_collision.update_voxel_data(esdf_grid)
        if not self._esdf_initialized:
            self._esdf_initialized = True
            self._log_info('First ESDF map received — control loop released', event='esdf')
        self._log_info('ESDF voxel grid updated', event='esdf', throttle_key='esdf_1023')

    def _on_set_params_dynamic(self, params):
        """Live parameters. use_esdf false: stop querying nvblox and reset the collision grid to empty
        (-max_esdf_distance, cuRobo's free value, same as at startup / clear_cache) in place; true: resume."""
        from rcl_interfaces.msg import SetParametersResult
        for p in params:                         # PF field live (2026-11-26): no restart to tune it
            if p.name in ('pf_radius_m', 'pf_full_radius_m', 'pf_max_weight', 'pf_rot_m_per_rad', 'pf_grasp_timeout_s'):
                self._pf[p.name] = float(p.value)
                if p.name == 'pf_max_weight' and float(self.get_parameter('pf_max_weight_rot').value) < 0.0:
                    self._pf_wmax_rot = self._pf['pf_max_weight']
            elif p.name == 'pf_max_weight_rot':
                self._pf_wmax_rot = float(p.value) if float(p.value) >= 0.0 else self._pf['pf_max_weight']
            elif p.name == 'pf_weight_rate':
                self._pf_rate = float(p.value)
            else:
                continue
            self._pf.update(pf_max_weight_rot=self._pf_wmax_rot, pf_weight_rate=self._pf_rate)
            self._log_info(f'{p.name} -> {float(p.value)} (live): field {self._pf}', event='target_object')
        for p in params:
            if p.name != 'use_esdf':
                continue
            on = bool(p.value)
            if on == self.use_esdf:
                continue
            self.use_esdf = on
            self._esdf_request_id += 1           # retire any in-flight reply
            self._esdf_call_pending = False
            if not on:
                wc = self.__world_collision
                wc._voxel_tensor_list[3][:] = -1.0 * wc.max_esdf_distance
            self._log_info(f'use_esdf -> {on} (live)' + ('' if on else ': collision grid cleared'), event='esdf')
        return SetParametersResult(successful=True)

    def _parse_esdf_response(self, response) -> CuVoxelGrid:
        """Convert EsdfAndGradients response to a cuRobo CuVoxelGrid, or None on error."""
        if abs(response.voxel_size_m - self.__voxel_size) > 1e-4:
            self._log_error(f'ESDF voxel size mismatch: {response.voxel_size_m} vs {self.__voxel_size}')
            return None

        arr = response.esdf_and_gradients
        shape = [arr.layout.dim[i].size for i in range(3)]
        data = np.array(arr.data, dtype=np.float32)

        if data.shape[0] <= 0:
            self._log_error('ESDF response data is empty')
            return None
        if shape != self.__cumotion_grid_shape:
            self._log_error(f'ESDF grid shape mismatch: {shape} vs {self.__cumotion_grid_shape}')
            return None

        total_voxels = data.shape[0]
        obstacle_count = int(np.sum(data < 0.0))  # nvblox: negative = inside obstacle
        self._log_info(f'ESDF: {obstacle_count}/{total_voxels} occupied voxels', event='esdf', throttle_key='esdf_1044')

        data = torch.as_tensor(_normalize_esdf_values(data, shape, self.__voxel_size))

        # origin_m comes back in esdf_global_frame (odom/vision).
        # Transform it to esdf_query_frame (base/body) for cuRobo.
        origin_global = response.origin_m
        self._log_info(
            f'ESDF origin_m in {self._esdf_global_frame}: '
            f'x={origin_global.x:.3f} y={origin_global.y:.3f} z={origin_global.z:.3f}',
            event='esdf'
        , throttle_key='esdf_1051')

        # Use stored robot_pos_global from _update_esdf instead of looking up inverse transform
        if self._robot_pos_global is None:
            self._log_error('robot_pos_global not set, ESDF transform failed')
            return None

        # Get rotation from vision to body (need to look this up for the quaternion)
        try:
            tf_base_from_global = self.tf_buffer.lookup_transform(
                self._esdf_query_frame,
                self._esdf_global_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.1),
            )
            q_arr = np.array([
                tf_base_from_global.transform.rotation.x,
                tf_base_from_global.transform.rotation.y,
                tf_base_from_global.transform.rotation.z,
                tf_base_from_global.transform.rotation.w,
            ])
        except Exception as e:
            self._log_error(f'TF {self._esdf_global_frame}→{self._esdf_query_frame} failed: {e}')
            return None

        # Grid is world-axis-aligned, centered on robot (AABB was requested in world frame).
        # cuRobo's VoxelGrid.pose is grid-local-frame -> planning-frame:
        #   pose.position = grid CENTER in body frame
        #   pose.quaternion = rotation taking grid-local axes (= world axes) into body axes = R_body_from_world
        # The grid_size/2 offset is a world-axis vector and must be added BEFORE rotating to body.
        origin_vec_world = np.array([origin_global.x, origin_global.y, origin_global.z])
        grid_size = np.array(self.__grid_size_m)
        origin_relative_world = origin_vec_world - self._robot_pos_global
        grid_center_rel_world = origin_relative_world + grid_size / 2.0
        grid_center_body = self._rotate_by_quat(grid_center_rel_world, q_arr)

        # Roll/pitch/yaw of the world frame as seen from body (rad, for legibility)
        qx, qy, qz, qw = q_arr
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        sinp = 2.0 * (qw * qy - qz * qx)
        pitch = math.asin(max(-1.0, min(1.0, sinp)))
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        # Grid is world-axis-aligned; under rotation, body-frame AABB is the bounding box
        # of the 8 rotated corners.
        corners_world = np.array([
            [sx, sy, sz] for sx in (-grid_size[0] / 2, grid_size[0] / 2)
            for sy in (-grid_size[1] / 2, grid_size[1] / 2)
            for sz in (-grid_size[2] / 2, grid_size[2] / 2)
        ])
        corners_body = np.array([
            self._rotate_by_quat(c, q_arr) + grid_center_body for c in corners_world
        ])
        bb_min = corners_body.min(axis=0)
        bb_max = corners_body.max(axis=0)

        arm_inside = bool((bb_min <= 0).all() and (bb_max >= 0).all())
        center_msg = (
            f'ESDF grid_center (cuRobo pose in {self._esdf_query_frame}): '
            f'x={grid_center_body[0]:+.3f} y={grid_center_body[1]:+.3f} z={grid_center_body[2]:+.3f}'
        )
        tf_msg = (
            f'TF {self._esdf_global_frame}->{self._esdf_query_frame} rpy(deg)='
            f'({math.degrees(roll):+.1f},{math.degrees(pitch):+.1f},{math.degrees(yaw):+.1f}) '
            f'quat(xyzw)=({qx:+.3f},{qy:+.3f},{qz:+.3f},{qw:+.3f})'
        )
        bbox_msg = (
            f'Grid AABB in {self._esdf_query_frame}: '
            f'min=({bb_min[0]:+.2f},{bb_min[1]:+.2f},{bb_min[2]:+.2f}) '
            f'max=({bb_max[0]:+.2f},{bb_max[1]:+.2f},{bb_max[2]:+.2f}) '
            f'-> body origin {"INSIDE" if arm_inside else "OUTSIDE"} grid'
        )
        self._log_info(center_msg, event='esdf', throttle_key='esdf_1131')
        self._log_info(tf_msg, event='esdf', throttle_key='esdf_1132')
        self._log_info(bbox_msg, event='esdf', throttle_key='esdf_1133')
        # _log_info already writes to the terminal. Do not mirror each
        # update synchronously in the control executor; keep errors immediate.
        if not arm_inside:
            self.get_logger().error('[ESDF] ' + bbox_msg + '  <-- arm WILL miss obstacles!')

        # Stash for control-loop diagnostics
        self._last_grid_bb_min = bb_min
        self._last_grid_bb_max = bb_max
        self._last_grid_arm_inside = arm_inside

        # pose order: [x, y, z, qw, qx, qy, qz]
        pose = [
            float(grid_center_body[0]), float(grid_center_body[1]), float(grid_center_body[2]),
            float(qw), float(qx), float(qy), float(qz),
        ]

        return CuVoxelGrid(
            name='world_voxel',
            dims=self.__grid_size_m,
            pose=pose,
            voxel_size=self.__voxel_size,
            feature_dtype=torch.float32,
            feature_tensor=data,
        )

    def compute_attractive(self, current: np.ndarray, target: np.ndarray, k_att: float = 0.1) -> np.ndarray:
        return k_att * (target - current)

    def _get_gpu_stats(self):
        """Get GPU utilization and memory stats."""
        gpu_util = -1
        gpu_mem_used = 0
        gpu_mem_total = 0
        gpu_temp = -1
        
        if self._gpu_monitor_available:
            try:
                import pynvml
                util = pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                temp = pynvml.nvmlDeviceGetTemperature(self._gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
                gpu_util = util.gpu
                gpu_mem_used = mem.used // (1024 * 1024)  # MB
                gpu_mem_total = mem.total // (1024 * 1024)  # MB
                gpu_temp = temp
            except Exception:
                pass
        
        # Also get torch CUDA memory
        torch_alloc = torch.cuda.memory_allocated() // (1024 * 1024)  # MB
        torch_reserved = torch.cuda.memory_reserved() // (1024 * 1024)  # MB
        
        return gpu_util, gpu_mem_used, gpu_mem_total, gpu_temp, torch_alloc, torch_reserved

    def _get_sphere_distances(self) -> list:
        """Returns distance from each collision sphere to nearest obstacle."""
        # Access world collision checker inside MPC
        world_coll = None
        if hasattr(self.mpc.rollout_fn, 'world_coll_checker'):
            world_coll = self.mpc.rollout_fn.world_coll_checker

        # Fallback search if path varies
        if world_coll is None:
            # self._log_debug('Searching for world_coll_checker...')
            for attr in dir(self.mpc.rollout_fn):
                if 'prim' in attr.lower():
                    prim = getattr(self.mpc.rollout_fn, attr)
                    if hasattr(prim, 'world_coll_checker'):
                        world_coll = prim.world_coll_checker
                        break

        if world_coll is None:
            if not hasattr(self, '_coll_checker_none_logged'):
                self._log_error("ERROR: world_coll_checker is None! Collision detection not working!", event='collision')
                self._coll_checker_none_logged = True
            return []

        # Log collision checker type for debugging
        if not hasattr(self, '_coll_type_logged'):
            coll_types = getattr(world_coll, 'collision_types', {})
            self._log_info(f"Collision checker types: {coll_types}", event='collision')
            self._coll_type_logged = True

        # FK to get current sphere positions
        # rollout_fn.kinematics is CudaRobotModel which returns CudaRobotModelState with spheres
        pos = self.current_state.position.view(-1)  # [dof]
        if len(pos.shape) == 1:
            pos = pos.unsqueeze(0)  # [1, dof]

        # Using kinematics directly
        kin_state = self.mpc.rollout_fn.kinematics.get_state(pos)

        # Sphere positions: (batch, n_spheres, 4) -> [x, y, z, radius]
        spheres = kin_state.link_spheres_tensor

        if spheres is None:
             if not hasattr(self, '_sphere_none_logged'):
                 self._log_error("sphere_dist error: link_spheres_tensor is None")
                 self._sphere_none_logged = True
             return []

        # Log sphere positions for debugging (first few steps only)
        if not hasattr(self, '_sphere_positions_logged') and self.step_count % 100 == 0:
            sphere_positions = spheres[0, :, :3].cpu().numpy()  # First batch, all spheres, xyz
            self._log_info(f"Sphere positions (first 3): {sphere_positions[:3]}", event='collision')
            self._sphere_positions_logged = True

        # CollisionQueryBuffer expects [batch, horizon, n_spheres, 4]
        # Current shape is [batch, n_spheres, 4] (batch=1)
        if len(spheres.shape) == 3:
            spheres = spheres.unsqueeze(1)

        # Query buffer (lazy init)
        if not hasattr(self, '_query_buffer') or self._query_buffer is None:
            # Increase max_distance so ESDF reports distances beyond 10cm (default 0.1)
            world_coll.max_distance = self.tensor_args.to_device([0.5])
            try:
                # Initialize buffer for ALL types (voxel, mesh, primitive) to prevent fallbacks crashing
                self._query_buffer = CollisionQueryBuffer.initialize_from_shape(
                    spheres.shape, self.tensor_args,
                    collision_types={'voxel': True, 'mesh': True, 'primitive': True}
                )
            except Exception as e:
                self._log_error(f"CollisionQueryBuffer init error: {e}")
                return []

        # MANUAL FALLBACK: Ensure buffers exist if init failed to create them
        from curobo.geom.sdf.world import CollisionBuffer
        if self._query_buffer.voxel_collision_buffer is None:
             self._query_buffer.voxel_collision_buffer = CollisionBuffer.initialize_from_shape(
                 spheres.shape, self.tensor_args
             )
             self._query_buffer.voxel_collision_buffer.sparsity_index_buffer[:] = 0
             
        if self._query_buffer.mesh_collision_buffer is None:
             self._query_buffer.mesh_collision_buffer = CollisionBuffer.initialize_from_shape(
                 spheres.shape, self.tensor_args
             )

        if self._query_buffer.primitive_collision_buffer is None:
             self._query_buffer.primitive_collision_buffer = CollisionBuffer.initialize_from_shape(
                 spheres.shape, self.tensor_args
             )

        # act_distance = search radius (returns 0 outside range)
        act_dist = 0.5  # 50cm
        # Activation distance for Mesh Collision (Warp) expects 1D tensor [n_spheres]
        act_distance = torch.full(
            (spheres.shape[2],), 
            act_dist, 
            device=self.tensor_args.device, 
            dtype=self.tensor_args.dtype
        )
        
        # Weight for Mesh Collision (Warp) expects 1D tensor [n_spheres]
        weight = torch.ones(
            (spheres.shape[2],), 
            device=self.tensor_args.device, 
            dtype=self.tensor_args.dtype
        )

        try:
            # Reset distance buffer before each query to avoid stale values
            self._query_buffer.mesh_collision_buffer.distance_buffer.zero_()
            if self._query_buffer.primitive_collision_buffer is not None:
                self._query_buffer.primitive_collision_buffer.distance_buffer.zero_()

            # compute_esdf=True -> returns real distance (not just collision bool)
            # Args order: spheres, buffer, weight, activation_distance
            dist = world_coll.get_sphere_distance(
                spheres, self._query_buffer, weight, act_distance, compute_esdf=True
            )
            
            result_list = dist.squeeze().cpu().tolist()
            
            # If dist is scalar (0-d), tolist returns float, not list
            if not isinstance(result_list, list):
                result_list = [result_list]
                
            return result_list
        except Exception as e:
            if not hasattr(self, '_sphere_dist_calc_logged'):
                self._log_error(f"get_sphere_distance error: {e}")
                import traceback
                self._log_error(traceback.format_exc())
                self._sphere_dist_calc_logged = True
            return []

    def _on_clock(self, msg):
        """step_on_clock: one control_loop per 1/control_rate s of sim time (catches up without bursts after a gap)."""
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        period = 1.0 / self.control_rate
        if self._next_tick is None or t < self._next_tick - 10 * period:   # first message, or the sim restarted
            self._next_tick = t
        if t + 1e-9 < self._next_tick:
            return
        while self._next_tick <= t + 1e-9:
            self._next_tick += period
        self.control_loop()

    def control_loop(self):
        """Main MPC control loop."""
        t_loop_start = time.time()
        loop_gap = t_loop_start - self._last_loop_time  # time since last call
        self._last_loop_time = t_loop_start

        # Snapshot shared sensor state — brief lock, no GPU work inside
        with self._state_lock:
            _js_msg = self.current_joint_state
            _pose_msg = self._pose_msg
            _active = self._active
            _reinit = self._reinit_request
            self._reinit_request = False
        # Held-object spheres are installed in standby too (pure tensor writes, no solve), so the teleop gets the
        # ack right after the lift and a newer valid model replaces any earlier rejection before Start.
        self._apply_attached_spheres()
        if not _active:
            return
        if _reinit:
            # Forget the previous run: the last command (the tracking check compares against it), a latched fault and the
            # seeding; the start path below re-runs from the measured joints (mpc.reset, warm-up, goal = current hand pose).
            self.cmd_state_full = None
            self.goal_received = False
            self._init_goal_set = False
            self._tracking_fault = False

        # Apply latest pose goal (tensor conversion stays in control thread, not callback)
        if not self.debug_mode and _pose_msg is not None:
            pos = _pose_msg.pose.position
            ori = _pose_msg.pose.orientation
            position = self.tensor_args.to_device([pos.x, pos.y, pos.z])
            quaternion = self.tensor_args.to_device([ori.w, ori.x, ori.y, ori.z])
            if self.last_goal_pose is not None:
                self.last_goal_pose.position.copy_(position)
                self.last_goal_pose.quaternion.copy_(quaternion)
            else:
                self.last_goal_pose = Pose(position=position, quaternion=quaternion)
            self._last_wrist_target = (pos.x, pos.y, pos.z)

        # In debug mode, we don't need external goal
        if self.debug_mode:
            self.last_goal_pose = self._get_debug_pose()
            # In debug mode, if no joints received, use retract config
            if not self.joints_received:
                if _js_msg is None:
                    fake_js = JointState()
                    fake_js.name = list(self.j_names)
                    fake_js.position = list(self.default_config)
                    fake_js.velocity = [0.0] * len(self.j_names)
                    with self._state_lock:
                        self.current_joint_state = fake_js
                    _js_msg = fake_js
                    self.joints_received = True
        else:
            if not getattr(self, '_init_goal_set', False) and (time.time() - self.start_time >= self.startup_delay):
                # Before external goals arrive, maintain current EE pose to prevent jerking
                if self.joints_received and _js_msg is not None:
                    # Initialize goal_pose to current FK pose exactly once
                    if getattr(self, '_init_goal_set', False) is False:
                        positions = list(_js_msg.position)
                        joint_names_msg = list(_js_msg.name)
                        cu_js_init = CuJointState(
                            position=self.tensor_args.to_device(positions),
                            joint_names=joint_names_msg
                        ).get_ordered_joint_state(self.mpc.rollout_fn.joint_names)
                        
                        fk_init = self.mpc.rollout_fn.compute_kinematics(cu_js_init)
                        self.last_goal_pose = Pose(fk_init.ee_pos_seq.clone(), quaternion=fk_init.ee_quat_seq.clone())
                        
                        # === WARM-UP MPC with REAL joint state ===
                        # The MPC was initialized and warmed up with retract_config in __init__,
                        # so its internal particles/rollouts are optimized around a completely
                        # different joint configuration. We must re-warm the solver around the
                        # actual physical joint state to prevent the first commands from jumping
                        # to a different IK solution (which causes a dangerous jerk).
                        self._log_info(
                            f'Warm-up MPC with real joint state: '
                            f'[{", ".join(f"{p:.3f}" for p in cu_js_init.position.view(-1).cpu().numpy())}]'
                        )
                        # cuRobo filters the start state (wrap_mpc.py: position = 0.2 new + 0.8 old) and warm-starts the plan, both
                        # seeded by the __init__ step at retract_config. Reset them so the first filtered state is the real one
                        # (offline test 10-16: first command 0.086 rad from the arm without the reset, 0.038 rad with it).
                        self.mpc.reset()
                        self._set_current_state(cu_js_init)
                        self.goal_buffer.goal_pose.copy_(self.last_goal_pose)
                        self.mpc.update_goal(self.goal_buffer)
                        
                        WARMUP_ITERS = 10
                        _warmup_t0 = time.time()
                        for i in range(WARMUP_ITERS):
                            _it_t0 = time.time()
                            warmup_result = self.mpc.step(self.current_state, max_attempts=2)
                            torch.cuda.synchronize()  # so the timing reflects real GPU stall
                            _it_ms = (time.time() - _it_t0) * 1000.0
                            self._log_info(
                                f'Warm-up iter {i+1}/{WARMUP_ITERS}: mpc.step={_it_ms:.0f}ms '
                                f'(esdf_initialized={self._esdf_initialized}, '
                                f'esdf_call_pending={self._esdf_call_pending})',
                                event='warmup', mpc_step_ms=_it_ms, step=i + 1,
                            )
                            # Feed MPC output back as current state so particles converge
                            warmup_ordered = warmup_result.js_action.get_ordered_joint_state(
                                self.mpc.rollout_fn.joint_names
                            )
                            # But keep overriding with real state to anchor around it
                            self._set_current_state(cu_js_init)
                        self._log_info(
                            f'Warm-up loop wall time: {(time.time() - _warmup_t0)*1000.0:.0f}ms '
                            f'for {WARMUP_ITERS} iters', event='warmup',
                        )

                        # Log the first command after warm-up to verify convergence
                        warmup_cmd = warmup_ordered.position.view(-1).cpu().numpy()
                        real_pos = cu_js_init.position.view(-1).cpu().numpy()
                        max_diff = max(abs(warmup_cmd - real_pos))
                        self._log_info(
                            f'Warm-up done ({WARMUP_ITERS} iters). Max joint diff: {max_diff:.4f} rad\n'
                            f'  Real:    [{", ".join(f"{p:.3f}" for p in real_pos)}]\n'
                            f'  MPC cmd: [{", ".join(f"{p:.3f}" for p in warmup_cmd)}]'
                        )
                        
                        self.goal_received = True
                        self._init_goal_set = True
                        self._publish_mode_state('active')
                        self._log_info('Initialized goal to current physical pose to prevent jumping.')
                return
            if not self.joints_received or _js_msg is None or self.last_goal_pose is None:
                self._log_gate(
                    'inputs',
                    f'Control loop gated: joints_received={self.joints_received} '
                    f'js_msg={"set" if _js_msg is not None else "None"} '
                    f'last_goal_pose={"set" if self.last_goal_pose is not None else "None"}',
                )
                return
            self._held_tick(_js_msg)
            # NOTE: the control loop no longer waits for the first ESDF map. MPC
            # starts immediately against an empty collision world and obstacles
            # populate as soon as the first ESDF response arrives (the world is
            # updated in-place by _on_esdf_response). _esdf_initialized is kept
            # only for the one-time "First ESDF map received" log.

        # Guard: skip MPC if joint state is too stale (Isaac Sim stopped publishing)
        JS_STALE_THRESHOLD = self.joint_stale_s  # seconds
        if self._last_joint_stamp is not None:
            js_age_now = time.time() - self._last_joint_stamp
            if js_age_now > JS_STALE_THRESHOLD:
                self._log_gate(
                    'stale',
                    f'⚠️ Joint state is STALE ({js_age_now*1000:.0f}ms)! '
                    f'Source may have stopped publishing. Skipping MPC step.',
                    level='WARN',
                )
                return

        try:
            positions = list(_js_msg.position)
            velocities = list(_js_msg.velocity) if _js_msg.velocity else [0.0] * len(positions)
            joint_names_msg = list(_js_msg.name)
            # The 0.7 velocity scale is the legacy sim seed; the measured velocity is used as-is on the real arm.
            vel_scale = 1.0 if self.feedback_mode in ('measured', 'hybrid') else 0.7

            cu_js = CuJointState(
                position=self.tensor_args.to_device(positions),
                velocity=self.tensor_args.to_device(velocities) * vel_scale,
                acceleration=self.tensor_args.to_device(velocities) * 0.0,
                jerk=self.tensor_args.to_device(velocities) * 0.0,
                joint_names=joint_names_msg,
            )

            cu_js = cu_js.get_ordered_joint_state(self.mpc.rollout_fn.joint_names)

            if self.feedback_mode in ('measured', 'hybrid'):
                # Closed loop: plan from where the arm is. The gap to the last published command is the tracking error;
                # past the limit, stop publishing rather than plan from a state the bridge cannot follow.
                if self._tracking_fault:
                    return
                if self.cmd_state_full is not None:
                    last_cmd = self.cmd_state_full.get_ordered_joint_state(
                        self.mpc.rollout_fn.joint_names
                    ).position.view(-1)
                    tracking_err = float(torch.max(torch.abs(cu_js.position.view(-1) - last_cmd)))
                    if tracking_err > self.max_tracking_error:
                        self._tracking_fault = True
                        self._publish_mode_state('fault')
                        self._log_error(
                            f'Tracking error {tracking_err:.3f} rad exceeds {self.max_tracking_error:.3f} rad: '
                            f'node latched a fault and stopped publishing. Check the arm, then restart the node or call ~/set_active true.',
                            event='tracking_fault', tracking_error_rad=tracking_err,
                        )
                        return
                    self._log_gate(
                        'tracking',
                        f'tracking error {tracking_err:.4f} rad (limit {self.max_tracking_error:.3f}); hybrid: '
                        f'{self._own_steps} steps from own command, {self._reseeds} re-seeds from measured',
                        level='INFO' if self.feedback_mode == 'hybrid' else 'DEBUG',
                        period=5.0,
                    )
                    if self.feedback_mode == 'hybrid' and tracking_err <= self.reseed_error:
                        # the arm follows: continue from cuRobo's own state (keeps its velocity and acceleration)
                        self._own_steps += 1
                        self._set_current_state(self.cmd_state_full.get_ordered_joint_state(self.mpc.rollout_fn.joint_names))
                    else:
                        if self.feedback_mode == 'hybrid':
                            self._reseeds += 1
                        self._set_current_state(cu_js)
                else:
                    self._set_current_state(cu_js)
            elif self.cmd_state_full is None:
                self._set_current_state(cu_js)
            else:
                current_state_partial = self.cmd_state_full.get_ordered_joint_state(
                    self.mpc.rollout_fn.joint_names
                )
                self._set_current_state(current_state_partial)

            self.goal_buffer.goal_pose.copy_(self.last_goal_pose)
            
            # --- Attractive Potential Field Logic ---
            # Semi-autonomous: wrist_target (operator) is the primary goal; the PF
            # biases that goal toward the detected object when the wrist is near it.
            if self._pf_mode == 'grasp':
                self._apply_grasp_attraction()
            elif self._pf_mode == 'object':
                try:
                    # 1. Operator-commanded wrist target (in body frame), used as PF reference
                    wrist_target_tensor = self.goal_buffer.goal_pose.position
                    wrist_target_np = wrist_target_tensor.cpu().numpy().flatten()[:3]

                    # 2. Get Target Object in 'body' frame
                    # 'target_object' is published by detect_qwen.py
                    target_tf = self.tf_buffer.lookup_transform(
                        self.target_frame, # 'body'
                        'target_object',
                        rclpy.time.Time()
                    )

                    target_pos_np = np.array([
                        target_tf.transform.translation.x,
                        target_tf.transform.translation.y,
                        target_tf.transform.translation.z
                    ])
                    self._last_target_object = (
                        float(target_pos_np[0]),
                        float(target_pos_np[1]),
                        float(target_pos_np[2]),
                    )

                    # 3. Distance is measured from the operator's wrist target to the object,
                    #    so the assist engages based on where the operator is aiming.
                    dist = np.linalg.norm(target_pos_np - wrist_target_np)
                    self._last_target_dist = float(dist)

                    # 4. Bias wrist target toward object when close
                    if dist < 0.40:
                        delta = self.compute_attractive(wrist_target_np, target_pos_np, k_att=0.2)
                        new_pos_np = wrist_target_np + delta

                        # Update the goal position (keep orientation from last_goal_pose)
                        new_pos_tensor = self.tensor_args.to_device(new_pos_np)
                        self.goal_buffer.goal_pose.position.copy_(new_pos_tensor)
                    
                        if self.step_count % 30 == 0: # Log occasionally
                            self._log_info(
                                f'Attractive field active. Dist={dist:.3f}m',
                                event='target_object',
                                step=self.step_count,
                                target_object_x=self._last_target_object[0],
                                target_object_y=self._last_target_object[1],
                                target_object_z=self._last_target_object[2],
                                target_distance=self._last_target_dist,
                                wrist_target_x=self._last_wrist_target[0],
                                wrist_target_y=self._last_wrist_target[1],
                                wrist_target_z=self._last_wrist_target[2],
                            )
                    elif self.step_count % 30 == 0:
                         self._log_info(
                             f'Target detected. Dist={dist:.3f}m',
                             event='target_object',
                             step=self.step_count,
                             target_object_x=self._last_target_object[0],
                             target_object_y=self._last_target_object[1],
                             target_object_z=self._last_target_object[2],
                             target_distance=self._last_target_dist,
                             wrist_target_x=self._last_wrist_target[0],
                             wrist_target_y=self._last_wrist_target[1],
                             wrist_target_z=self._last_wrist_target[2],
                         )

                except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
                    # Target not detected or TF not ready
                    if self.step_count % 100 == 0:
                        self._log_info(
                            f'Target TF not found: {e}',
                            event='target_object',
                            step=self.step_count,
                            target_object_x=self._last_target_object[0],
                            target_object_y=self._last_target_object[1],
                            target_object_z=self._last_target_object[2],
                            target_distance=self._last_target_dist,
                        )
                    pass
                except Exception as e:
                    self._log_warn(f'Potential field error: {e}')
            
            # ----------------------------------------

            self.mpc.update_goal(self.goal_buffer)

            t_step_start = time.time()
            if self.get_parameter('mpc_on_infeasible').value == 'keep':
                mpc_result = self.mpc._step_once(self.current_state.clone(), 1, None)
                if torch.count_nonzero(torch.isnan(mpc_result.action.position)) != 0:
                    self.mpc.reset()
                    mpc_result.action.copy_(self.current_state)
            else:
                mpc_result = self.mpc.step(self.current_state, max_attempts=2)
            torch.cuda.synchronize()  # Ensure GPU work is done before timing
            t_step_end = time.time()
            step_dt = t_step_end - t_step_start
            self._step_times.append(step_dt)
            
            # Get collision/feasibility info
            is_feasible = mpc_result.metrics.feasible.item()
            coll_cost = 0.0
            coll_constraint = 0.0
            if mpc_result.metrics.cost is not None:
                coll_cost = mpc_result.metrics.cost.item()
            if mpc_result.metrics.constraint is not None:
                coll_constraint = mpc_result.metrics.constraint.item()
            
            self.step_count += 1
            self._publish_count += 1
            
            # --- Deviation Cost Logic ---
            evasion_dev = 0.0
            try:
                # We need the current EE pos
                fk_current = self.mpc.rollout_fn.compute_kinematics(self.current_state)
                current_ee_pos_tensor = fk_current.ee_pos_seq
                current_ee_pos_np = current_ee_pos_tensor.cpu().numpy().flatten()[:3]
                
                # And the goal pos
                goal_pos_tensor = self.goal_buffer.goal_pose.position
                goal_pos_np = goal_pos_tensor.cpu().numpy().flatten()[:3]
                
                # If goal shifted by more than 5cm, or no anchor exists, reset the straight-line anchor
                if not hasattr(self, 'anchor_goal_np') or np.linalg.norm(goal_pos_np - self.anchor_goal_np) > 0.05:
                    self.anchor_goal_np = goal_pos_np.copy()
                    self.anchor_start_np = current_ee_pos_np.copy()
                
                # The ideal Euclidean path is from anchor_start to anchor_goal
                line_vec = self.anchor_goal_np - self.anchor_start_np
                line_len = np.linalg.norm(line_vec)
                
                if line_len > 1e-3:
                    line_dir = line_vec / line_len
                    # Vector from start to current
                    point_vec = current_ee_pos_np - self.anchor_start_np
                    # Project current position onto the ideal line
                    proj = np.dot(point_vec, line_dir)
                    closest_pt = self.anchor_start_np + max(0.0, min(line_len, proj)) * line_dir
                    
                    # Deflection distance from the ideal straight line
                    evasion_dev = np.linalg.norm(current_ee_pos_np - closest_pt)
            except Exception as e:
                pass
            # ---------------------------

            # Always use MPC result - it will slide along obstacle surfaces
            self.cmd_state_full = mpc_result.js_action

            # Enforce using ONLY the configured controlled joints (e.g. 6 arm joints)
            # This explicitly filters out locked joints (like arm_f1x) from the command
            # (the Franka's locked finger joints are listed in its cspace, so drop them here)
            ordered_names = [n for n in self.j_names if n in self.mpc.rollout_fn.joint_names]

            cmd_state = self.cmd_state_full.get_ordered_joint_state(ordered_names)

            pos_list = cmd_state.position.view(-1).cpu().numpy().tolist()
            vel_list = cmd_state.velocity.view(-1).cpu().numpy().tolist()
            # acc_list = cmd_state.acceleration.view(-1).cpu().numpy().tolist()

            if self.use_ros2_control and not self.use_sim:
                # Publish JointCommand for spot_joint_controller
                joint_cmd = JointCommand()
                joint_cmd.name = ordered_names
                joint_cmd.position = pos_list
                joint_cmd.velocity = vel_list
                # Leave effort, k_q_p, k_qd_p empty to use SDK default gains
            elif self.get_parameter('command_type').value == 'joint_trajectory':
                joint_cmd = JointTrajectory()
                joint_cmd.joint_names = ordered_names
                pt = JointTrajectoryPoint()
                pt.positions, pt.velocities = pos_list, vel_list
                pt.time_from_start = Duration(nanosec=int(self.get_parameter('command_period').value * 1e9))
                joint_cmd.points = [pt]
            else:
                # Publish JointState for sim or legacy real robot path
                joint_cmd = JointState()
                joint_cmd.header.stamp = self.get_clock().now().to_msg()
                if self.use_sim:
                    joint_cmd.name = [n.replace('arm_', 'arm0_') for n in ordered_names]
                else:
                    joint_cmd.name = ordered_names
                joint_cmd.position = pos_list
                joint_cmd.velocity = vel_list
                joint_cmd.effort = []

            if not self._active:
                return  # standby requested during this step
            self.cmd_pub.publish(joint_cmd)
            if not getattr(self, '_first_cmd_logged', False):
                self._first_cmd_logged = True
                self._log_info(
                    f'Control loop STARTED: first command published '
                    f'{time.time() - self.start_time:.1f}s after node start',
                    event='control_step',
                )

            t_loop_end = time.time()
            total_loop_dt = t_loop_end - t_loop_start
            self._loop_times.append(total_loop_dt)

            # Compute joint state age
            js_age = -1.0
            if self._last_joint_stamp is not None:
                js_age = t_loop_start - self._last_joint_stamp

            # Keep only last 50 samples
            if len(self._loop_times) > 50:
                self._loop_times = self._loop_times[-50:]
            if len(self._step_times) > 50:
                self._step_times = self._step_times[-50:]

            # DETAILED LOGGING every 10 steps
            if self.step_count % 10 == 0:
                avg_loop = sum(self._loop_times) / len(self._loop_times)
                avg_step = sum(self._step_times) / len(self._step_times)
                effective_hz = 1.0 / avg_loop if avg_loop > 0 else 0
                
                gpu_util, gpu_mem_used, gpu_mem_total, gpu_temp, torch_alloc, torch_reserved = self._get_gpu_stats()
                
                # Get sphere distances
                sphere_dists = self._get_sphere_distances()
                # cuRobo ESDF: positive = inside obstacle, negative = outside
                # max() gives the sphere CLOSEST to (or inside) an obstacle  
                min_dist = max(sphere_dists) if sphere_dists else -1.0
                closest_sphere = sphere_dists.index(max(sphere_dists)) if sphere_dists else -1
                
                # Get current joint positions for logging
                curr_js_ordered = cu_js.get_ordered_joint_state(ordered_names)
                curr_pos_list = curr_js_ordered.position.view(-1).cpu().numpy().tolist()
                
                status = "BLOCKED" if not is_feasible else "OK"
                step_msg = f'Step {self.step_count} status={status}'
                self._log_info(
                    step_msg,
                    event='control_step',
                    step=self.step_count,
                    wrist_target_x=self._last_wrist_target[0],
                    wrist_target_y=self._last_wrist_target[1],
                    wrist_target_z=self._last_wrist_target[2],
                    target_object_x=self._last_target_object[0],
                    target_object_y=self._last_target_object[1],
                    target_object_z=self._last_target_object[2],
                    target_distance=self._last_target_dist,
                    pose_error=float(mpc_result.metrics.pose_error.item()),
                    constraint=coll_constraint,
                    coll_cost=coll_cost,
                    evasion_dev=evasion_dev,
                    loop_ms=total_loop_dt * 1000.0,
                    mpc_step_ms=step_dt * 1000.0,
                    gap_ms=loop_gap * 1000.0,
                    avg_loop_ms=avg_loop * 1000.0,
                    avg_step_ms=avg_step * 1000.0,
                    effective_hz=effective_hz,
                    gpu_util=gpu_util,
                    gpu_mem_used_mb=gpu_mem_used,
                    gpu_mem_total_mb=gpu_mem_total,
                    gpu_temp_c=gpu_temp,
                    torch_alloc_mb=torch_alloc,
                    torch_reserved_mb=torch_reserved,
                    js_age_ms=js_age * 1000.0,
                    publish_count=self._publish_count,
                    min_dist=min_dist,
                    closest_sphere=closest_sphere,
                    cmd_pos='|'.join(f'{v:.6f}' for v in pos_list),
                    curr_pos='|'.join(f'{v:.6f}' for v in curr_pos_list),
                )

                # Human-readable collision diagnostic to terminal.
                # cuRobo VoxelGrid convention here: positive = inside obstacle.
                # min_dist near the sentinel (~-100) means the sphere fell outside the voxel grid.
                if min_dist <= -50.0:
                    coll_status = f'NO-GRID-COVERAGE (sentinel min_dist={min_dist:.2f})'
                elif min_dist > 0.0:
                    coll_status = f'IN-COLLISION min_dist={min_dist:+.3f}m sphere#{closest_sphere}'
                elif min_dist > -0.05:
                    coll_status = f'NEAR-OBSTACLE min_dist={min_dist:+.3f}m sphere#{closest_sphere}'
                else:
                    coll_status = f'CLEAR min_dist={min_dist:+.3f}m sphere#{closest_sphere}'

                grid_status = ''
                if getattr(self, '_last_grid_arm_inside', None) is False:
                    grid_status = ' [grid does not cover body!]'

                self.get_logger().info(
                    f'{step_msg} | {coll_status} | coll_cost={coll_cost:.1f} '
                    f'pose_err={float(mpc_result.metrics.pose_error.item()):.3f}{grid_status}'
                )

        except Exception as e:
            import traceback
            self._log_error(f'Control loop error: {e}\n{traceback.format_exc()}')


def main(args=None):
    rclpy.init(args=args)

    if not torch.cuda.is_available():
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_path = os.path.join(os.getcwd(), f'curobo_mpc_log_{stamp}.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=['timestamp', 'level', 'event', 'message'])
            writer.writeheader()
            writer.writerow({
                'timestamp': datetime.now().isoformat(timespec='milliseconds'),
                'level': 'ERROR',
                'event': 'startup',
                'message': 'CUDA not available! cuRobo requires CUDA.',
            })
        return

    node = CuroboMpcNode()

    # MPC_EXECUTOR (2026-10-29): unset = MultiThreadedExecutor() as before, 'events' = rclpy EventsExecutor, 'multi:N' = N threads.
    # Sim + isolated lab tests: default executor 46.0 Hz delivered (25 % of 1-s windows >= 48 Hz), EventsExecutor 49.6 Hz (96 %).
    ex = os.environ.get('MPC_EXECUTOR', '')
    if ex == 'events':
        from rclpy.experimental import EventsExecutor
        executor = EventsExecutor()
    elif ex.startswith('multi:'):
        executor = MultiThreadedExecutor(num_threads=int(ex.split(':')[1]))
    else:
        executor = MultiThreadedExecutor()
    node.get_logger().info(f'executor: {type(executor).__name__} (MPC_EXECUTOR={ex!r})')
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(node, '_csv_fh') and node._csv_fh is not None:
            node._csv_fh.close()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
