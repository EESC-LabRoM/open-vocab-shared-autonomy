"""Operator-intent gate for the grasp attraction field ("the stick wins").

Problem (real run 2026-11-16 21:26-21:36Z): after a place, the grasp
attraction (pf_mode grasp, pf_dist_from hand, w up to 0.65 within 3 cm) held
the hand ~4.6 cm from the grasp pose. The pad goal is leashed to the arm
(fr3_input_teleop max_lead 5 cm, max_error 8 cm), so the operator could lead
the hand by at most ~5-8 cm. The hand settles where (1 - w) * lead = w * d,
so it can never reach the radius where the field fades out.

Fix: scale the field by a factor f in [0, 1] driven by how the OPERATOR goal
moves relative to the grasp target. Moving the goal away from the target
lowers f (escape_m of NET outward goal motion releases the field fully;
10 cm: real test 22:03Z showed that 3 cm is within normal pad corrections near
the object and killed the approach assist).
Moving it toward the target raises f again (reengage_m of inward motion
restores it). Holding still keeps f where it is, so a hand that was let go
does not creep back to the object. Distances are measured to the CURRENT
target for both the previous and the current goal, so target updates are not
read as operator motion; a target JUMP (> jump_reset_m, a rebind or a moved
object) is a new approach and resets f to 1. Changes smaller than deadband_m per step are
ignored (tracker jitter). escape_m <= 0 disables the gate (f == 1 always,
the old behaviour).

Pure numpy, no ROS: curobo_mpc_node.py calls update() once per control step
and multiplies its distance-based weights by the returned f.
"""
import numpy as np


class IntentGate:
    def __init__(self, escape_m=0.10, reengage_m=0.03, deadband_m=0.0005, jump_reset_m=0.02):
        self.escape_m = float(escape_m)
        self.reengage_m = float(reengage_m) if reengage_m > 0 else float(escape_m)
        self.deadband_m = max(float(deadband_m), 0.0)
        self.jump_reset_m = float(jump_reset_m)
        self.f = 1.0
        self._prev = None
        self._prev_target = None

    @property
    def enabled(self):
        return self.escape_m > 0.0

    def reset(self):
        """Target lost or replaced: next approach starts with the full field."""
        self.f = 1.0
        self._prev = None
        self._prev_target = None

    def update(self, p_goal, p_target):
        """p_goal: operator goal position (before the field), p_target: grasp position. Returns f."""
        if not self.enabled:
            return 1.0
        p_goal = np.asarray(p_goal, float).reshape(3)
        p_target = np.asarray(p_target, float).reshape(3)
        if (self._prev_target is not None and self.jump_reset_m > 0.0
                and np.linalg.norm(p_target - self._prev_target) > self.jump_reset_m):
            self.f = 1.0                                   # new / moved object: a fresh approach
        self._prev_target = p_target.copy()
        if self._prev is not None:
            dr = float(np.linalg.norm(p_target - p_goal) - np.linalg.norm(p_target - self._prev))
            mag = abs(dr) - self.deadband_m
            if mag > 0.0:
                if dr > 0.0:
                    self.f -= mag / self.escape_m
                else:
                    self.f += mag / self.reengage_m
                self.f = min(max(self.f, 0.0), 1.0)
        self._prev = p_goal.copy()
        return self.f
