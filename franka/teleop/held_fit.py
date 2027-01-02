"""Held-object collision spheres from the object's OWN cloud (numpy only).

The cloud the viewer measured before the grasp (base frame, frozen at the Y press) is carried into the hand
frame with the hand pose at the moment the fingers closed on it, then covered with <= 4 spheres (the MPC's
`attached_object` link has 4 slots). The fit is held_spheres_v3 (regrasp/held_spheres_v3.py, used for
the drill): three cut points searched along the hand z axis, one box-centred sphere per slab, r = p97 + margin,
far end capped at the object's real bottom + 1.5 cm; max coverage, tie -> smaller volume.
cuRobo's stock `attach_external_objects_to_robot` / `fit_spheres_to_mesh` was tried first and is NOT usable with 4
slots: it keeps the 4 voxels farthest from the mean and covered 6 % of the ball cloud.
"""
import itertools

import numpy as np

MARGIN, OVERSHOOT, RMAX = 0.012, 0.015, 0.06   # 11-24: 0.12 let a tennis ball fit r102mm -> table hit, avoidance dead; >6 cm falls back to the finger-width sphere


def extrude_to_support(P, support_z, step=0.01):
    """Complete the unseen underside: copy every point straight down to the support plane (objects rest on it)."""
    P = np.asarray(P, float)
    out = [P]
    lo = float(support_z)
    for dz in np.arange(step, float(np.max(P[:, 2])) - lo, step):
        Q = P.copy()
        Q[:, 2] -= dz
        out.append(Q[Q[:, 2] >= lo])
    return np.vstack(out)


def rot_from_quat(q):
    x, y, z, w = (float(v) for v in np.asarray(q, float) / np.linalg.norm(q))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def to_hand(P, hand_p, hand_q):
    """Base-frame points -> fr3_hand frame."""
    return (np.asarray(P, float) - np.asarray(hand_p, float)) @ rot_from_quat(hand_q)


def fit_spheres(H, max_spheres=4, margin=MARGIN):
    """H: Nx3 hand-frame points. Returns (spheres[[x,y,z,r],...], coverage)."""
    H = np.asarray(H, float)
    zfar = float(np.percentile(H[:, 2], 99.5))

    def sphere(Q):
        c = (np.percentile(Q, 2, 0) + np.percentile(Q, 98, 0)) / 2
        r = min(float(np.percentile(np.linalg.norm(Q - c, axis=1), 97)) + margin, RMAX)
        if c[2] + r > zfar + OVERSHOOT:
            c = c.copy()
            c[2] = zfar + OVERSHOOT - r
        return [*map(float, c), r]

    n_cuts = max_spheres - 1
    qs = np.percentile(H[:, 2], np.arange(5, 100, 5))
    best = None
    for cuts in itertools.combinations(qs, n_cuts):
        edges = [-np.inf, *cuts, np.inf]
        Sp = [sphere(H[(H[:, 2] >= a) & (H[:, 2] < b)]) for a, b in zip(edges[:-1], edges[1:])
              if ((H[:, 2] >= a) & (H[:, 2] < b)).sum() >= 20]
        if not Sp:
            continue
        Sp = np.array(Sp)
        cov = (np.linalg.norm(H[:, None] - Sp[None, :, :3], axis=-1) <= Sp[None, :, 3]).any(1).mean()
        key = (round(float(cov), 3), -float((Sp[:, 3] ** 3).sum()))
        if best is None or key > best[0]:
            best = (key, Sp)
    if best is None:
        raise ValueError('cloud too small to fit')
    return best[1].round(4).tolist(), best[0][0]


def held_model(cloud_base, hand_p, hand_q, tcp_z=0.1034, max_centroid_m=0.06, support_z=None, min_points=100,
               margin=MARGIN):
    """Spheres in fr3_hand for the object that was between the fingers, or raises ValueError (caller falls back).
    Refuses when the carried cloud's centroid is not within max_centroid_m of the TCP (the hand did not close on it)."""
    P = np.asarray(cloud_base, float).reshape(-1, 3)
    if len(P) < min_points or not np.all(np.isfinite(P)):
        raise ValueError(f'object cloud too small ({len(P)} points)')
    if support_z is not None:
        P = extrude_to_support(P, support_z)
    H = to_hand(P, hand_p, hand_q)
    off = float(np.linalg.norm(H.mean(0) - np.array([0.0, 0.0, tcp_z])))
    if off > max_centroid_m:
        raise ValueError(f'object cloud is {off * 1000:.0f} mm from the TCP: not what the fingers closed on')
    sp, cov = fit_spheres(H, margin=margin)
    sp = np.asarray(sp, float)
    if not (1 <= len(sp) <= 4 and np.all(np.isfinite(sp)) and np.all((sp[:, 3] >= .005) & (sp[:, 3] <= RMAX))
            and np.all(np.linalg.norm(sp[:, :3], axis=1) <= 0.45)):
        raise ValueError('invalid sphere fit')
    return sp.tolist(), cov
