"""Object cloud, grasp selection and pose conversion for grasp_node.py. numpy only.

Poses are the 4x4 hand poses of GraspGen in fr3_link0: approach along +Z, fingers closing along X. The Franka Hand
closes along Y, so the executed orientation is the GraspGen one turned by 90 degrees about the approach.
"""
import numpy as np


def erode_mask_np(M, px=2):
    """Binary erosion (pure numpy, no cv2): trims mask edge bleed that admits
    table/tag pixels at the silhouette border. M: uint8 0/255."""
    B = (M > 0)
    if px <= 0 or not B.any():
        return (B * 255).astype(np.uint8)
    K = B.copy()
    for d in range(1, px + 1):
        K[ d:, :] &= B[:-d, :]; K[:-d, :] &= B[d:, :]
        K[:,  d:] &= B[:, :-d]; K[:, :-d] &= B[:, d:]
    return (K * 255).astype(np.uint8)


def tcp_of_pose(R44):
    """Fingertip (TCP) = hand origin + 103 mm along the approach (+tool-z)."""
    R44 = np.asarray(R44, float).reshape(4, 4)
    return R44[:3, 3] + R44[:3, 2] * 0.103


def grasp_metrics(Pc, R44, center_xy, top_z):
    """Agnostic per-grasp geometry metrics (pure numpy, no ROS).

    Pc: (N,3) object cloud in fr3_link0. R44: 4x4 grasp pose (hand frame).
    center_xy: robust object center (XY). top_z: object top height.
    Closing axis is GraspGen's canonical X (fingers straddle it).
    """
    R44 = np.asarray(R44, float).reshape(4, 4)
    pos = R44[:3, 3]
    tcp = tcp_of_pose(R44)
    d = np.linalg.norm(np.asarray(Pc, float) - tcp, axis=1)
    near = np.asarray(Pc, float)[d < 0.040] - tcp
    nnear = int(len(near))
    if nnear:
        s = near @ R44[:3, 0]
        nL, nR = int((s >= 0).sum()), int((s < 0).sum())
        bil = min(nL, nR) / max(nL, nR, 1)
    else:
        bil = 0.0
    return dict(tcp=tcp, nnear=nnear, bilateral=float(bil),
                wrap=float(top_z - tcp[2]),
                off_xy=float(np.linalg.norm(tcp[:2] - np.asarray(center_xy, float)[:2])),
                vert=float(-R44[2, 2]))


def rank_score(conf, m, sigma, cloud_n):
    """Combined agnostic score: confidence x centering x contact.

    sigma: object XY radius (half of max horizontal extent) — the centering
    falloff scales with the object, not a tuned constant. cloud_n sizes the
    density term (10% of the cloud near the TCP = full marks).
    Returns (score, breakdown dict).
    """
    import math
    center_w = math.exp(-(m['off_xy'] ** 2) / (2 * sigma * sigma))
    density_w = min(1.0, m['nnear'] / max(1.0, 0.10 * cloud_n))
    bilateral_w = 0.3 + 0.7 * m['bilateral']
    w = m['wrap']
    if w < 0.0:
        wrap_w = max(0.0, 1.0 + w / 0.015)  # TCP above object top: fingertip graze
    elif w <= 0.060:
        wrap_w = 1.0 if w >= 0.015 else w / 0.015  # 15-60 mm = finger channel
    else:
        wrap_w = max(0.3, 1.0 - (w - 0.060) / 0.090 * 0.7)  # deep: risk of touching the table
    contact_w = density_w * bilateral_w * wrap_w
    return float(conf) * center_w * contact_w, dict(
        center_w=center_w, density_w=density_w, bilateral_w=bilateral_w,
        wrap_w=wrap_w, contact_w=contact_w)


def rank_grasps(G, Pc, center_xy, extent_xy, top_z, vert_min=0.7):
    """Rank grasp rows by the combined score. Returns sorted [(idx, score,
    metrics, breakdown)], best first. Side grasps below vert_min are gated
    (the live strategy descends 5 cm straight down, so the approach must be
    near-vertical); the gate relaxes rather than starving the pool."""
    G = np.asarray(G, float)
    Pc = np.asarray(Pc, float)
    robust = (np.percentile(Pc, 98, axis=0) - np.percentile(Pc, 2, axis=0))
    sigma = 0.5 * float(np.max(robust[:2]))
    pool = list(range(G.shape[0]))
    gate = vert_min
    for _ in range(3):
        keep = [i for i in pool if float(-G[i, :16].reshape(4, 4)[2, 2]) >= gate]
        if len(keep) >= 3 or gate <= 0.0:
            pool = keep if keep else pool
            break
        gate = 0.5 if gate > 0.5 else 0.0
    out = []
    for i in pool:
        R = G[i, :16].reshape(4, 4)
        m = grasp_metrics(Pc, R, center_xy, top_z)
        s, b = rank_score(float(G[i, 16]), m, sigma, len(Pc))
        out.append((i, s, m, b))
    # Hard centering cap (object-agnostic): a grasp whose TCP sits more than
    # half the cloud radius off the centroid closes across an edge chord, not
    # a centred squeeze -- no wrap/bilateral score may buy that back. Relax
    # rather than starve when the pool is too small to choose from.
    centred = [t for t in out if t[2]['off_xy'] <= 0.5 * sigma]
    if len(centred) >= 3:
        out = centred
    out.sort(key=lambda t: -t[1])
    return out


def density_gate(G, Pc, cand, radius=0.040, min_pts=None, fallback=5):
    """Keep candidates whose fingertip (TCP) sits in real geometry.

    Density is measured around the TCP, never around the hand origin:
    the fingers close around the TCP, so that is where the object must be.
    The required count scales with this cloud (a fixed count encodes one
    camera distance/resolution, not the target). If fewer than <fallback>
    candidates are dense, keep the top-<fallback> by confidence and report
    starved=True (better a flagged grasp than a dead run). Returns
    (kept, starved, scored). Pure numpy, no ROS.
    """
    G = np.asarray(G, float)
    Pc = np.asarray(Pc, float)
    if min_pts is None:
        min_pts = max(25, int(round(0.03 * len(Pc))))
    scored = []
    for i in cand:
        R = G[i, :16].reshape(4, 4)
        tcp = tcp_of_pose(R)
        nnear = int((np.linalg.norm(Pc - tcp, axis=1) < radius).sum())
        scored.append((i, nnear))
    dense = [i for i, nnear in scored if nnear >= min_pts]
    if len(dense) >= fallback:
        return dense, False, scored
    scored.sort(key=lambda t: float(G[t[0], 16]), reverse=True)
    return [i for i, _ in scored[:fallback]], True, scored


def quat_from_matrix(R):
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        return np.array([ (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s,
                          (R[1, 0] - R[0, 1]) * s, 0.25 / s ])
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([0.25 * s, (R[0, 1] + R[1, 0]) / s,
                         (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    if i == 1:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 1] + R[1, 0]) / s, 0.25 * s,
                         (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s,
                     0.25 * s, (R[1, 0] - R[0, 1]) / s])


_RZ90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def matrix_from_quat(q_xyzw):
    """Rotation matrix for a quaternion in xyzw order."""
    x, y, z, w = np.asarray(q_xyzw, float) / np.linalg.norm(q_xyzw)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def panda_tool_quat(q_canonical_xyzw):
    """Convert a GraspGen canonical orientation to the Panda hand frame.

    GraspGen closes along canonical +X, while the Panda fingers close along
    hand +Y. The tool rotation is R_canonical @ Rz(+90 degrees); the Z/TCP
    axis is unchanged.
    """
    return quat_from_matrix(matrix_from_quat(q_canonical_xyzw) @ _RZ90)


def execution_pose(pick, pos):
    """Full executable pose for a re-anchored pick.

    `pos` is the re-anchored hand position. Orientation and TCP follow the
    selected GraspGen pose, shifted by the same rigid translation as `pos`.
    """
    pos = np.asarray(pos, float)
    pos0 = np.asarray(pick['pos'], float)
    delta = pos - pos0
    if pick.get('tcp') is not None:
        tcp = np.asarray(pick['tcp'], float) + delta
    else:
        tcp = pos0 + matrix_from_quat(pick['quat_xyzw'])[:, 2] * 0.103 + delta
    tool_q = pick.get('tool_quat_xyzw') or panda_tool_quat(pick['quat_xyzw'])
    return dict(pos=pos, tool_quat_xyzw=np.asarray(tool_q, float), tcp=tcp)


def object_cloud(mask, depth, K, R, t, z_floor, max_pts=4000):
    """Points of the masked object in the base frame, or None.

    mask, depth: images of the same size (mono8, metres). K: 3x3 intrinsics. R, t: camera pose in the base frame.
    The mask is eroded by 2 px, because depth bleeds to the background at the rim. Readings from 2 cm in front of to
    20 cm behind the near side of the object are kept, then the points within 20 cm of their median and above z_floor.
    """
    v, u = np.nonzero(erode_mask_np(mask, 2))
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0.15) & (z < 2.5)
    u, v, z = u[ok], v[ok], z[ok]
    if len(z) < 150:
        return None
    z10 = np.percentile(z, 10)
    ok = (z > z10 - 0.02) & (z < z10 + 0.20)
    u, v, z = u[ok], v[ok], z[ok]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ R.T + t
    P = P[np.linalg.norm(P - np.median(P, 0), axis=1) < 0.20]
    P = P[P[:, 2] >= z_floor]
    if len(P) < 150:
        return None
    return P[::len(P) // max_pts + 1]


def object_box(P):
    """(low, high) corners of the top 8 cm of the cloud, 2nd to 98th percentile."""
    top = P[P[:, 2] > P[:, 2].max() - 0.08]
    if len(top) < 25:
        top = P
    return np.percentile(top, 2, axis=0), np.percentile(top, 98, axis=0)


def object_shift(box0, box1):
    """Translation of the object between two boxes: centre in x and y, top in z. Below 5 mm it is noise: zero."""
    (lo0, hi0), (lo1, hi1) = box0, box1
    d = np.array([(lo1[0] + hi1[0] - lo0[0] - hi0[0]) / 2, (lo1[1] + hi1[1] - lo0[1] - hi0[1]) / 2, hi1[2] - hi0[2]])
    return d if np.linalg.norm(d) >= 0.005 else np.zeros(3)


def select_grasp(G, P):
    """Best of the (M, 17) grasps [4x4 pose row-major, confidence] for the object cloud P. Raises ValueError."""
    G = np.asarray(G, float).reshape(-1, 17)
    extent = P.max(0) - P.min(0)
    lo, hi = P.mean(0) - extent / 2 - 0.05, P.mean(0) + extent / 2 + [0.05, 0.05, 0.08]
    pos = G[:, [3, 7, 11]]
    cand = [int(i) for i in np.nonzero(np.all((pos >= lo) & (pos <= hi), axis=1))[0]]
    if not cand:
        raise ValueError(f'none of the {len(G)} grasps is at the object')
    cand, starved, _ = density_gate(G, P, cand)
    i, score, m, _ = rank_grasps(G[cand], P, np.median(P, 0)[:2], extent[:2], float(P[:, 2].max()))[0]
    T = G[cand[i], :16].reshape(4, 4)
    return dict(pos=T[:3, 3], quat_xyzw=quat_from_matrix(T[:3, :3]), tcp=tcp_of_pose(T), conf=float(G[cand[i], 16]),
                score=float(score), n_total=len(G), few_points_at_fingertips=bool(starved), metrics=m)
