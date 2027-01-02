"""Quick ROS grasp for the gamepad Y button (2026-11-23).

Replaces the broker path (host Unix-socket -> VM planner -> S1..S6 direct-JTC
stages, pre-grasp + tens of seconds of holds) with a direct ROS trigger:

  Y -> take the current /grasp_target (PoseStamped, fr3_hand in fr3_link0,
       published by the regrasp/interim publisher, domain 77 relay included)
    -> stream that ONE pose on /fr3_joystick_mpc/wrist_goal (the cuRobo MPC
       input today's proven lab runner used; no above/pre-grasp waypoint)
    -> when the measured fr3_hand is within tolerance, close the gripper
       (Franka Grasp action) and verify the held width.

No broker, no socket, no subprocess, no stage plan. Motion goes MPC ->
/fr3_joystick_mpc/joint_preview -> direct_topic_fwd -> fr3_arm_controller,
which only forwards while /teleop/engaged is true, so this module seeds the
teleop's engaged state for the move and disengages at the end (the JTC then
keeps its last target). Back (teleop stop) cancels: goal streaming stops,
the gripper action is cancelled, the arm holds where it is.

Y while holding = open the gripper (release in place). There is no held
collision model in this path, so Start while holding stays refused by the
teleop until the object is released.
"""
import collections
import json
import math
import time

import numpy as np

import held_fit
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, String
from visualization_msgs.msg import Marker
from std_srvs.srv import SetBool, Trigger
from controller_manager_msgs.srv import SwitchController

ARM = [f'fr3_joint{i}' for i in range(1, 8)]
HOME = [0., -math.pi / 4, 0., -3 * math.pi / 4, 0., math.pi / 2, math.pi / 4]


def _qangle(a, b):
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


class JoystickGrasp:
    def __init__(self, node):
        self.n = node
        P = lambda name, default: node.declare_parameter(name, default).value
        self.enabled = bool(P('auto_grasp_enabled', False))
        # PRIVATE topic (2026-11-23). NOT /grasp_target: the running cuRobo MPC (pf_mode 'grasp',
        # radius 0.30 m, max weight 0.65) subscribes to /grasp_target and pulls its goal toward that pose,
        # so at the via point (10 cm above) it dragged the hand ~6 cm below the via and then let go
        # ("dip then lift"), and made the final approach diagonal. Own topic = no attraction.
        self.target_topic = str(P('quick_grasp_target_topic', '/quick_grasp_target'))
        self.goal_topic = str(P('quick_grasp_goal_topic', '/fr3_joystick_mpc/wrist_goal'))
        self.tol_m = float(P('quick_grasp_tol_m', 0.02))
        self.tol_deg = float(P('quick_grasp_tol_deg', 10.0))
        self.width_m = float(P('quick_grasp_width_m', 0.04))
        self.held_margin_m = float(P('quick_grasp_held_margin_m', 0.015))   # clearance added to the measured half-width
        self.tcp_offset_m = 0.1034                                        # fr3_hand -> TCP along hand z
        self.eps_inner = float(P('quick_grasp_eps_inner_m', 0.035))
        self.eps_outer = float(P('quick_grasp_eps_outer_m', 0.040))
        self.grip_speed = float(P('quick_grasp_speed_m_s', 0.05))
        self.target_timeout = float(P('quick_grasp_target_timeout_s', 2.0))
        self.move_timeout = float(P('quick_grasp_timeout_s', 90.0))
        # Interpolated approach (2026-11-23): the streamed goal is rate-limited
        # instead of jumping straight at the grasp; final leg descends slowly.
        # 2026-11-23: the target is latched and the MPC attraction field no longer fights
        # the reference, so the slow v2 numbers (3 cm/s, 1.5 cm/s, 12 deg/s, 10 cm via) are not needed any more.
        # Via 6 cm: with the 17.7 deg tilted grasp a vertical via of V cm shifts the ball V*tan(17.7)... ~0.32*V
        # sideways in the wrist camera (25 mm at 10 cm, 15 mm at 6 cm), so a lower via is also a better visual check.
        self.move_speed = float(P('quick_grasp_move_speed_m_s', 0.07))
        self.descend_speed = float(P('quick_grasp_descend_speed_m_s', 0.025))
        self.rot_speed_deg = float(P('quick_grasp_rot_speed_deg_s', 30.0))
        self.via_m = float(P('quick_grasp_via_m', 0.06))
        self.close_tol_m = float(P('quick_grasp_close_tol_m', 0.012))
        self.close_tol_deg = float(P('quick_grasp_close_tol_deg', 6.0))
        # Target latch (2026-11-23): the pose is frozen at the press and used for the whole
        # motion; the live /grasp_target keeps updating but is never read mid-motion (the hand
        # occludes the ball from the ZEDs and the estimate jumps). A press is refused when the
        # last `stable_window_s` of the live target is not stable to `stable_mm`.
        self.stable_mm = float(P('quick_grasp_stable_mm', 10.0))
        # A hand parked low next to the ball is seen by the ZEDs as part of it: the estimate stays perfectly STABLE
        # but its height/xy are wrong (2026-11-23: target z 0.20 instead of 0.17, closed 3 cm above the ball).
        self.hover_xy_m = float(P('quick_grasp_hover_xy_m', 0.20))
        self.hover_z_m = float(P('quick_grasp_hover_z_m', 0.32))
        self.stable_window_s = float(P('quick_grasp_stable_window_s', 3.0))
        self.phase = 'idle'
        self.note = 'Y: quick grasp (direct to pose + close) · Back: cancel'
        self.held = False
        self.resume_teleop_until = 0.   # > now: the teleop re-engages the pad by itself (normal teleop after a hold)
        self.plan = None  # no stage plan in this path (the stage-based place logic stays off)
        # Collision proxy of the object in the fingers, fr3_hand frame [[x,y,z,r]] (None unless held). Built from the
        # VERIFIED finger width at the grasp TCP, so the pad can drive while holding it (teleop attaches it to cuRobo).
        self.held_spheres = None
        self._lost_since = 0.
        self.q = None
        self.width = None
        self.joint_at = 0.
        self.target = None       # (p[3], q[4]) LIVE fr3_hand pose in base frame (overwritten at every message)
        self.target_at = 0.
        self.hist = collections.deque(maxlen=128)  # (monotonic, p) of recent live targets, for the stability gate
        self.locked = None       # (p, q) frozen at the press; the ONLY pose the motion and the close gate use
        self.mode = 'grasp'      # 'grasp' (via + descend + close) or 'pregrasp' (via only, debug)
        self.pregrasp = None     # (via_p, via_q, target) reached in pregrasp mode
        self.ref = None          # interpolated wrist-goal reference (p, q)
        self.via = None          # (p, q) directly above the grasp in world Z
        self.leg = 'via'
        self._prev_hand = None   # (p, monotonic) for the settled-arrival speed gate
        self._last_ref_tick = 0.
        self.deadline = 0.
        self.action = None
        self.job = None
        self._stable = 0
        self._switch_future = None
        self._mpc_future = None
        self._mpc_sent = False
        self.pub = node.create_publisher(String, '/teleop/grasp_status', 1)
        self.goal_pub = node.create_publisher(PoseStamped, self.goal_topic, 1)
        # MPC attraction field (pf_mode 'grasp') listens on this topic. Raw teleop WANTS it (fed by
        # publish_grasp_target.py while this module is idle); the quick grasp must NOT be pulled by it,
        # so while we own the arm we publish the goal we are streaming as the "grasp": zero pull, and
        # zero held correction (pf_hold_after_release) when we stop. '' disables.
        self.pf_topic = str(P('quick_grasp_pf_topic', '/grasp_target'))
        self.pf_pub = node.create_publisher(PoseStamped, self.pf_topic, 1) if self.pf_topic else None
        # OPTIONAL (default off): while held, carve the ball from the MPC ESDF with a clear-box Marker. The MPC clears
        # (curobo_mpc_node target_clear_box, persisted, padded by target_clear_padding_m). Otherwise the ball that
        # the cameras still see stays in the map as an obstacle against the attached sphere (min_dist < 0).
        self.clear_topic = P('quick_grasp_clear_box_topic', '/target_object/clear_box')   # ON again 2026-11-23: the map filter now integrates while the ball is LOST
        self.clear_pad_m = float(P('quick_grasp_clear_pad_m', 0.03))   # = the MPC's target_clear_padding_m
        self.held_min_r_m = float(P('quick_grasp_held_min_radius_m', 0.045))   # soft ball squeezes below its size
        self.clear_pub = node.create_publisher(Marker, self.clear_topic, 1) if self.clear_topic else None
        self._clear_on, self._clear_at = False, 0.
        self._pf_last = None
        self.sub = node.create_subscription(JointState, '/joint_states', self.joints, 10)
        self.target_sub = node.create_subscription(PoseStamped, self.target_topic, self._on_target, 1)
        # The object's own cloud (base frame, flat xyz): frozen at the press, carried into the hand frame when the
        # fingers close, and fitted with <=4 spheres (held_fit.py). No cloud / no fit -> the finger-width sphere.
        self.cloud_topic = P('quick_grasp_cloud_topic', '/quick_grasp_cloud')
        self.table_z_m = float(P('quick_grasp_table_z_m', 0.029))
        # Clearance added to the fitted spheres. 1.2 cm (v3 default) let the carried ball graze a box (clearance -5 mm,
        # 2026-11-23 run): the avoidance is soft and the map/calibration are cm-level, the arm links are modelled with
        # much looser spheres. 3.5 cm brings the ball to the same standoff as the links.
        self.held_fit_margin_m = float(P('quick_grasp_held_fit_margin_m', 0.035))
        self.cloud = None            # (points[N,3], monotonic time) latest from the publisher
        self.locked_cloud = None     # frozen copy for this grasp
        self.held_source = ''
        self.cloud_sub = node.create_subscription(Float32MultiArray, self.cloud_topic, self._on_cloud, 1) \
            if self.cloud_topic else None
        self.switch_cli = node.create_client(SwitchController, '/controller_manager/switch_controller')
        node.create_service(Trigger, '/teleop/grasp', lambda rq, rs: self.service(rs, self.start()))
        node.create_service(Trigger, '/teleop/pregrasp', lambda rq, rs: self.service(rs, self.start_pregrasp()))
        node.create_service(Trigger, '/teleop/gripper_open', lambda rq, rs: self.service(rs, self.open_gripper()))
        node.create_service(Trigger, '/teleop/grasp_cancel', lambda rq, rs: self.service(rs, self.cancel()))
        self.timer = node.create_timer(.05, self.tick)

    @staticmethod
    def service(response, result):
        response.success, response.message = result
        return response

    @property
    def busy(self):
        return self.phase in ('preparing', 'moving', 'gripper', 'verifying')

    def joints(self, m):
        d = dict(zip(m.name, m.position))
        if all(j in d and math.isfinite(d[j]) for j in ARM):
            self.q = [d[j] for j in ARM]
            self.joint_at = time.monotonic()
        if all(j in d for j in ('fr3_finger_joint1', 'fr3_finger_joint2')):
            w = d['fr3_finger_joint1'] + d['fr3_finger_joint2']
            if math.isfinite(w):
                self.width = w

    def _on_cloud(self, m):
        a = np.asarray(m.data, float)
        if len(a) >= 300 and len(a) % 3 == 0 and np.all(np.isfinite(a)):
            self.cloud = (a.reshape(-1, 3), time.monotonic())

    def _on_target(self, m):
        p = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z], float)
        q = np.array([m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w], float)
        if m.header.frame_id not in (self.n.base, ''):
            self.n.get_logger().warn(f'quick grasp: target frame {m.header.frame_id!r} != {self.n.base}: ignored',
                                     throttle_duration_sec=5.0)
            return
        if not np.all(np.isfinite(np.r_[p, q])) or not .9 < np.linalg.norm(q) < 1.1:
            return
        self.target = (p, q / np.linalg.norm(q))
        self.target_at = time.monotonic()
        self.hist.append((self.target_at, p.copy()))

    def _latch(self):
        """Freeze the grasp pose for the whole motion. None on success, else the refusal reason."""
        now = time.monotonic()
        pts = np.array([p for t, p in self.hist if now - t <= self.stable_window_s])
        if len(pts) < 3:
            return f'grasp target stream too sparse ({len(pts)} samples in {self.stable_window_s:.0f} s)'
        med = np.median(pts, axis=0)
        spread = float(np.max(np.linalg.norm(pts - med, axis=1)))
        if spread * 1000. > self.stable_mm:
            return (f'grasp target unstable (±{spread * 1000:.0f} mm over the last {self.stable_window_s:.0f} s, '
                    f'limit {self.stable_mm:.0f} mm): ball occluded or the estimate is jumping')
        hand = self.n._measured(self.n.base, 'fr3_hand')
        if hand is not None and 0 <= hand[2] <= .5:
            lat = float(np.linalg.norm(np.asarray(hand[0], float)[:2] - med[:2]))
            if lat < self.hover_xy_m and float(hand[0][2]) < self.hover_z_m:
                return (f'hand is {lat * 100:.0f} cm from the ball at z {hand[0][2]:.2f} m: the cameras see the hand as '
                        f'part of the ball, so the target is wrong. Send the arm Home first (Pre-grasp from Home is fine)')
        self.locked = (med, self.target[1].copy())
        self.locked_cloud = None
        if self.cloud is not None and time.monotonic() - self.cloud[1] <= 3.0:
            self.locked_cloud = self.cloud[0].copy()     # the ball as the cameras see it NOW, before the hand covers it
        self.n.get_logger().info(
            f'quick grasp: target latched at ({med[0]:.3f},{med[1]:.3f},{med[2]:.3f}), '
            f'spread {spread * 1000:.1f} mm over {len(pts)} samples')
        return None

    def ready_reason(self):
        if not self.enabled:
            return 'automatic grasp disabled'
        if self.q is None or time.monotonic() - self.joint_at > .3:
            return 'robot joint feedback stale'
        if self.n._home_running():
            return 'Home is running'
        for ac in (self.n.grasp_ac, self.n.move_ac):
            if ac is None or not ac.server_is_ready():
                return 'Franka gripper action server unavailable'
        return None

    def _begin(self, mode, leg='via'):
        self.mode = mode
        self.deadline = time.monotonic() + 20.
        self._switch_future = None
        self._mpc_future = None
        self._mpc_sent = False
        self._stable = 0
        self._prev_hand = None
        self.ref = None
        self.via = None
        self.leg = leg
        self.phase = 'preparing'
        tp, tq = self.locked
        self.n.get_logger().info(
            f'quick grasp[{mode}]: LOCKED target hand ({tp[0]:.3f},{tp[1]:.3f},{tp[2]:.3f}) '
            f'quat ({tq[0]:.3f},{tq[1]:.3f},{tq[2]:.3f},{tq[3]:.3f})')
        self.note = ('preparing JTC + MPC, then to the pre-grasp (debug, no close)'
                     if mode == 'pregrasp' else
                     'preparing JTC + MPC, then via pre-grasp to the grasp pose')
        return True, self.note

    def _fresh_target_or_reason(self):
        if self.target is None or time.monotonic() - self.target_at > self.target_timeout:
            return f'no fresh grasp target on {self.target_topic} (>{self.target_timeout:.0f} s); generate/bind a grasp first'
        return None

    def start_pregrasp(self):
        """Debug: move only to directly above the grasp (world Z) and stop there (no close)."""
        if self.busy:
            return False, 'grasp already running; Back cancels'
        if self.held:
            return False, 'object held; release it before a pre-grasp check'
        if self.phase == 'at_pregrasp':
            return True, 'already at the pre-grasp; Grasp (Y) descends + closes, Cancel backs out'
        reason = self.ready_reason() or self._fresh_target_or_reason() or self._latch()
        if reason:
            return False, reason
        return self._begin('pregrasp')

    def start(self):
        if self.busy:
            return False, 'grasp already running; Back cancels'
        if self.held:
            return self._open('Y while held: opening gripper (release in place)')
        reason = self.ready_reason()
        if reason:
            return False, reason
        if self.phase == 'at_pregrasp' and self.pregrasp is not None:
            # Descend-only resume: the inspected snapshot is the ONLY pose used. The live target is
            # deliberately not consulted: with the hand over the ball the ZEDs are occluded and it jumps.
            stored = self.pregrasp[2]
            self.locked = (stored[0].copy(), stored[1].copy())
            return self._begin('grasp', leg='descend')
        reason = self._fresh_target_or_reason() or self._latch()
        if reason:
            return False, reason
        return self._begin('grasp')

    def _open(self, note):
        if self.n.move_ac is None or not self.n.move_ac.server_is_ready():
            return False, 'Franka gripper action server unavailable'
        from franka_msgs.action import Move
        g = Move.Goal()
        g.width, g.speed = .08, .05
        self.job = 'open'
        self.resume_teleop_until = 0.
        self.phase = 'gripper'
        self.deadline = time.monotonic() + 30.
        self.note = note
        future = self.n.move_ac.send_goal_async(g)
        future.add_done_callback(self.accepted)
        return True, note

    def open_gripper(self):
        """Explicit open (dashboard button): any non-motion state, incl. a
        gripper left closed by a failed/cancelled grasp (held=False)."""
        if self.phase in ('preparing', 'moving', 'verifying'):
            return False, 'grasp sequence is moving; Cancel it before opening the gripper'
        if self.phase == 'gripper' and self.job == 'open':
            return True, 'gripper is already opening'
        return self._open('opening gripper')

    def manual_open(self):
        if self.busy:
            return
        self.held = False
        self.held_spheres = None
        self.plan = None
        self.pregrasp = None
        self.ref = None
        self.phase = 'idle'
        self.note = 'released; Y starts a new quick grasp'

    def cancel(self, message='cancelled by operator'):
        self.resume_teleop_until = 0.
        if self.action is not None:
            self.action.cancel_goal_async()
            self.action = None
        self._switch_future = None
        self._mpc_future = None
        self.ref = None
        self.locked = None
        self.locked_cloud = None
        if not self.held:
            self.pregrasp = None
        if self.busy or self.phase != 'idle':
            self.n.disengage()
        self.phase = 'idle' if not self.held else 'held'
        self.note = message + '; gripper remains as commanded'
        return True, self.note

    def fail(self, message):
        self.note = message
        self.n.get_logger().error('quick grasp: ' + message)
        if self.action is not None:
            self.action.cancel_goal_async()
            self.action = None
        self.ref = None
        self.locked = None
        self.locked_cloud = None
        if not self.held:
            self.pregrasp = None
        self.n.disengage()
        self.phase = 'held' if self.held else 'idle'

    # ---- preparation: JTC on (cartesian off), MPC active, teleop engaged for the forwarder ----
    def _prepare(self, now):
        n = self.n
        if not (n.direct_jtc_active and now - n.direct_jtc_checked <= 1.5):
            if self._switch_future is None:
                if not self.switch_cli.service_is_ready():
                    return  # wait; deadline in tick handles a dead service
                req = SwitchController.Request()
                req.activate_controllers = ['fr3_arm_controller']
                req.deactivate_controllers = ['cartesian_impedance_target_controller']
                req.strictness = SwitchController.Request.BEST_EFFORT
                self._switch_future = self.switch_cli.call_async(req)
            elif self._switch_future.done():
                try:
                    if not self._switch_future.result().ok:
                        raise RuntimeError('switch_controllers not ok')
                except Exception as exc:
                    self.fail('could not activate fr3_arm_controller: ' + str(exc))
                    return
                self._switch_future = None  # re-check on the next poll; retry until JTC reads active
            return
        if not self._mpc_sent:
            if not n.mpc_active_cli.service_is_ready():
                return
            req = SetBool.Request()
            req.data = True
            self._mpc_future = n.mpc_active_cli.call_async(req)
            self._mpc_sent = True
            return
        if self._mpc_future is not None:
            if not self._mpc_future.done():
                return
            try:
                if not self._mpc_future.result().success:
                    raise RuntimeError('set_active refused')
            except Exception as exc:
                self.fail('MPC set_active(true) failed: ' + str(exc))
                return
            self._mpc_future = None
        if now - n.preview_at > .6:
            return  # MPC is reseeding from measured joints; preview not flowing yet
        m = n._measured()
        if m is None:
            self.fail('no live hand TF to seed the teleop')
            return
        p, q, _age = m
        with n.lock:
            n.cmd_p, n.cmd_q = p.copy(), q.copy()
            n.tgt_p, n.tgt_q = p.copy(), q.copy()
            n.meas_p, n.meas_q = p.copy(), q.copy()
            n.engaged = True
        n.engaged_pub.publish(self._bool(True))
        hand = n._measured(n.base, 'fr3_hand')
        if hand is None:
            self.fail('no live fr3_hand TF to start the interpolated approach')
            return
        tp, tq = self.locked
        # Pre-grasp = same X/Y as the grasp, only higher in world Z (2026-11-23:
        # the approach-axis offset moved the hand sideways on tilted grasps and
        # it clipped the ball; a vertical descend cannot).
        self.via = (tp + np.array([0., 0., self.via_m]), tq.copy())
        self.ref = (hand[0].copy(), hand[1].copy())
        self._last_ref_tick = now
        self._prev_hand = None
        self.phase = 'moving'
        self.deadline = now + self.move_timeout
        self.note = ('interpolated move to the pre-grasp (debug stop)'
                     if self.mode == 'pregrasp' else
                     f'interpolated approach via pre-grasp at {self.move_speed * 100:.0f} cm/s, '
                     f'final descend at {self.descend_speed * 100:.1f} cm/s')

    @staticmethod
    def _bool(v):
        from std_msgs.msg import Bool
        return Bool(data=v)

    @staticmethod
    def _slerp(a, b, t):
        d = float(np.dot(a, b))
        if d < 0:
            b, d = -b, -d
        if d > .9995:
            q = a + t * (b - a)
            return q / np.linalg.norm(q)
        th = math.acos(min(1.0, d))
        return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)

    def _step_reference(self, now):
        """Advance the interpolated goal reference toward the current leg."""
        if self.ref is None:
            return
        goal = self.via if self.leg == 'via' else self.locked
        speed = self.move_speed if self.leg == 'via' else self.descend_speed
        dt = max(0., min(.2, now - self._last_ref_tick))
        self._last_ref_tick = now
        gp, gq = goal
        rp, rq = self.ref
        delta = gp - rp
        dist = float(np.linalg.norm(delta))
        if dist > 0:
            step = min(dist, speed * dt)
            rp = rp + delta * (step / dist)
        ang = _qangle(rq, gq)
        max_ang = math.radians(self.rot_speed_deg) * dt
        rq = self._slerp(rq, gq, 1. if ang == 0 else min(1., max_ang / ang))
        self.ref = (rp, rq / np.linalg.norm(rq))

    def _neutralise_pf(self):
        """While a quick grasp moves the arm, point the MPC attraction field at our own goal (no pull)."""
        if self.pf_pub is None:
            return
        if self.phase not in ('preparing', 'moving', 'gripper', 'verifying'):
            self._pf_last = None   # idle / pre-grasp parked / held: stay silent (offset is already zero)
            return
        pose = self.ref if self.ref is not None else self._pf_last
        if pose is None:           # before the reference exists the MPC goal is the hand pose we seed
            m = self.n._measured(self.n.base, 'fr3_hand')
            if m is not None and 0 <= m[2] <= .3:
                pose = (m[0], m[1])
        if pose is None:
            return
        self._pf_last = (pose[0].copy(), pose[1].copy())
        m = PoseStamped()
        m.header.stamp = self.n.get_clock().now().to_msg()
        m.header.frame_id = self.n.base
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(c) for c in pose[0])
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = (float(c) for c in pose[1])
        self.pf_pub.publish(m)

    def _publish_goal(self):
        if self.ref is None:
            return
        p, q = self.ref
        m = PoseStamped()
        m.header.stamp = self.n.get_clock().now().to_msg()
        m.header.frame_id = self.n.base
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(c) for c in p)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = (float(c) for c in q)
        self.goal_pub.publish(m)

    def _settled_at(self, pose, tol_m, tol_deg, now):
        """(ok, err_m, err_deg, speed) once the measured hand is still there."""
        m = self.n._measured(self.n.base, 'fr3_hand')
        if m is None or m[2] < 0 or m[2] > .3:
            self._prev_hand = None
            return False, 9., 999., 9.
        p, q, _age = m
        tp, tq = pose
        err = float(np.linalg.norm(p - tp))
        ang = math.degrees(_qangle(q, tq))
        speed = 9.
        if self._prev_hand is not None:
            prev_p, prev_t = self._prev_hand
            if now > prev_t:
                speed = float(np.linalg.norm(p - prev_p) / (now - prev_t))
        self._prev_hand = (p.copy(), now)
        return err <= tol_m and ang <= tol_deg and speed <= .01, err, ang, speed

    def _finish_pregrasp(self, err, ang, speed):
        self.pregrasp = (self.via[0].copy(), self.via[1].copy(),
                         (self.locked[0].copy(), self.locked[1].copy()))
        self.n.disengage()
        self.phase = 'at_pregrasp'
        self.ref = None
        self.note = (f'at pre-grasp ({err * 1000:.0f} mm / {ang:.0f} deg from the via pose): '
                     'inspect the fingers, then Grasp (Y) for the slow descend + close')
        self.n.get_logger().info('quick grasp[pregrasp]: ' + self.note)

    def _close(self):
        from franka_msgs.action import Grasp
        g = Grasp.Goal()
        g.width = self.width_m
        g.speed = self.grip_speed
        g.force = float(self.n.grasp['force'])
        g.epsilon.inner = self.eps_inner
        g.epsilon.outer = self.eps_outer
        self.job = 'close'
        self.phase = 'gripper'
        self.deadline = time.monotonic() + 30.
        self.pregrasp = None
        self.note = f'closing gripper (width {self.width_m:.3f} m, force {g.force:.0f} N)'
        self.n.get_logger().info('quick grasp: ' + self.note)
        future = self.n.grasp_ac.send_goal_async(g)
        future.add_done_callback(self.accepted)

    def accepted(self, future):
        try:
            handle = future.result()
        except Exception as exc:
            self.fail('gripper goal failed: ' + str(exc))
            return
        if not handle.accepted:
            self.fail('gripper goal rejected')
            return
        if self.phase != 'gripper':
            handle.cancel_goal_async()
            return
        self.action = handle
        handle.get_result_async().add_done_callback(self.action_done)

    def action_done(self, future):
        if self.phase != 'gripper':
            return
        self.action = None
        try:
            result = future.result()
            if result.status != GoalStatus.STATUS_SUCCEEDED or not result.result.success:
                raise RuntimeError(str(result.result.error))
        except Exception as exc:
            if self.job == 'close':
                self.fail('grasp not held (gripper action failed: ' + str(exc) + '); not claiming a hold')
            else:
                self.fail('gripper failed: ' + str(exc))
            return
        if self.job == 'close':
            self.phase = 'verifying'
            self.deadline = time.monotonic() + 1.
        else:
            self.held = False
            self.held_spheres = None
            self.phase = 'idle'
            self.note = 'released; Y starts a new quick grasp'

    def tick(self):
        now = time.monotonic()
        if self.phase == 'preparing':
            if now > self.deadline:
                self.fail('preparation timed out (JTC/MPC/preview not ready)')
            else:
                self._prepare(now)
        elif self.phase == 'moving':
            if now > self.deadline:
                self.fail('move timed out before reaching the grasp pose')
            else:
                self._step_reference(now)
                self._publish_goal()
                if self.leg == 'via':
                    ok, err, ang, speed = self._settled_at(self.via, .015, 8., now)
                    if self.mode == 'pregrasp':
                        if ok:
                            self._stable += 1
                            if self._stable >= 5:
                                self._finish_pregrasp(err, ang, speed)
                        else:
                            self._stable = 0
                    elif ok and self.ref is not None and \
                            np.linalg.norm(self.ref[0] - self.via[0]) <= .01:
                        self.leg = 'descend'
                        self._stable = 0
                        self._prev_hand = None
                        self.note = 'at pre-grasp; descending slowly to close'
                        self.n.get_logger().info(
                            f'quick grasp: descend start (via settled {err * 1000:.0f} mm, '
                            f'{ang:.0f} deg, hand speed {speed * 100:.0f} mm/s)')
                else:
                    ok, err, ang, speed = self._settled_at(
                        self.locked, self.close_tol_m, self.close_tol_deg, now)
                    if ok:
                        self._stable += 1
                        if self._stable >= 5:
                            self.n.get_logger().info(
                                f'quick grasp: close gate pass (err {err * 1000:.0f} mm, '
                                f'{ang:.0f} deg, hand speed {speed * 100:.0f} mm/s)')
                            self._close()
                    else:
                        self._stable = 0
        elif self.phase == 'verifying':
            if now >= self.deadline:
                if self.width is None or not .010 <= self.width <= .075:
                    self.held = False
                    self.held_spheres = None
                    self.locked_cloud = None
                    self.fail('close did not confirm an object (width %s); holding position, gripper as-is'
                              % ('?' if self.width is None else f'{self.width:.3f} m'))
                else:
                    self.held = True
                    self.held_spheres, self.held_source = self._held_model_now()
                    self.resume_teleop_until = time.monotonic() + 15.
                    self.locked = None   # grasp succeeded: release the latch
                    self.n.disengage()
                    self.phase = 'held'
                    self.note = 'object held · Y: open (release) · Back: stop'
        elif self.phase == 'held':
            # Fingers shut on nothing (<10 mm) for 0.5 s = the object slipped/dropped: stop claiming a hold, so the
            # teleop does not keep the stale held-object model (or refuse Start for a ball that is no longer there).
            if self.width is not None and self.width < .010:
                self._lost_since = self._lost_since or now
                if now - self._lost_since > .5:
                    self.held, self.held_spheres, self.resume_teleop_until = False, None, 0.
                    self.plan, self.pregrasp, self.ref = None, None, None
                    self.phase = 'idle'
                    self.note = 'object lost (gripper closed on nothing); Y starts a new quick grasp'
                    self.n.get_logger().warn('quick grasp: ' + self.note)
            else:
                self._lost_since = 0.
        elif self.busy and now > self.deadline:
            self.fail('gripper operation timed out')
        self._neutralise_pf()
        self._clear_held_box(now)
        self.pub.publish(String(data=json.dumps(dict(
            enabled=self.enabled, phase=self.phase, note=self.note, held=self.held,
            busy=self.busy, backend='quick_ros_no_broker', target_locked=self.locked is not None,
            held_model=self.held_source if self.held else '',
            ready_reason=self.ready_reason() if not self.busy else None))))

    def _held_model_now(self):
        """Collision spheres (fr3_hand) of what the fingers closed on: the object's own cloud frozen at the press,
        carried into the hand frame with the hand pose NOW (so the grasp pose and where the object sits in the
        gripper are real, not assumed), else a sphere of the measured finger width at the TCP."""
        try:
            m = self.n._measured(self.n.base, 'fr3_hand')
            if self.locked_cloud is None:
                raise ValueError('no object cloud was frozen at the press')
            if m is None or not 0 <= m[2] <= .3:
                raise ValueError('no fresh hand pose')
            sp, cov = held_fit.held_model(self.locked_cloud, m[0], m[1], tcp_z=self.tcp_offset_m,
                                          support_z=self.table_z_m, margin=self.held_fit_margin_m)
            self.n.get_logger().info(f'quick grasp: held model from the object cloud, {len(sp)} spheres, '
                                     f'coverage {cov:.3f}: ' + ' '.join(f'r{s[3] * 1000:.0f}mm' for s in sp))
            return sp, 'cloud'
        except Exception as exc:
            r = min(max(self.width / 2.0 + self.held_margin_m, self.held_min_r_m), .06)
            self.n.get_logger().warn(f'quick grasp: held model falls back to the finger-width sphere ({exc})')
            return [[0.0, 0.0, self.tcp_offset_m, round(r, 4)]], 'width'
        finally:
            self.locked_cloud = None

    def _marker(self, c, half):
        m = Marker()
        m.header.stamp = self.n.get_clock().now().to_msg()
        m.header.frame_id = self.n.base
        m.ns, m.id, m.type, m.action = 'quick_grasp_held', 0, Marker.CUBE, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in c)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = float(2.0 * half)
        return m

    def _clear_held_box(self, now):
        # Carve the held object out of the MPC map at the hand-carried sphere (10 Hz); park the box on release.
        if self.clear_pub is None:
            return
        if self.held_spheres and self.phase == 'held':
            if now - self._clear_at < .1:
                return
            m = self.n._measured(self.n.base, 'fr3_hand')
            if m is None or not 0 <= m[2] <= .3:
                return
            x, y, z, w = (float(v) for v in m[1])
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            sx, sy, sz, r = self.held_spheres[0]
            c = np.asarray(m[0], float) + R @ np.array([sx, sy, sz])
            # the MPC adds clear_pad_m to each half extent: end up at ball radius + 1 cm, not + 3 cm
            self.clear_pub.publish(self._marker(c, max(r + .01 - self.clear_pad_m, .005)))
            self._clear_at, self._clear_on = now, True
        elif self.locked is not None and self.phase in ('preparing', 'moving', 'gripper', 'verifying', 'at_pregrasp'):
            # Approach: the map filter integrates uncarved frames once the tracker loses the ball (the hand covers
            # it), so keep the ball out of the MPC's ESDF around the locked grasp until it is in the gripper.
            if now - self._clear_at < .1:
                return
            tp, tq = self.locked
            c = np.asarray(tp, float) + held_fit.rot_from_quat(tq) @ np.array([0.0, 0.0, self.tcp_offset_m])
            self.clear_pub.publish(self._marker(c, max(self.held_min_r_m + .01 - self.clear_pad_m, .005)))
            self._clear_at, self._clear_on = now, True
        elif self._clear_on:
            # the box persists in the MPC: move it far out of the workspace so it carves nothing once the ball is gone
            self.clear_pub.publish(self._marker((0.0, -1.3, -0.6), .005))
            self._clear_on = False

    def close(self):
        self.cancel('teleop shutting down')
