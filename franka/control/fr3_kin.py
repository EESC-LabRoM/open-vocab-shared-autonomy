"""FR3 forward kinematics and cheap capsule geometry for the floor and self-collision check of fr3_home.py. numpy only.
Base = fr3_link0; the last frame is fr3_hand_tcp."""
import numpy as np

A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088]          # modified (Craig) DH, FR3 = Panda link lengths
D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0]
AL = [0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2]
FLANGE_D, TCP_D = 0.107, 0.1034                           # flange -> hand_tcp along z; the hand is turned -45 deg about z


def _dh(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1.0]])


def fk_frames(q):
    """list of 4x4 base->frame for link1..link7 frames, flange, tcp (9 entries)."""
    T, out = np.eye(4), []
    for i in range(7):
        T = T @ _dh(A[i], D[i], AL[i], q[i]); out.append(T)
    Tf = out[-1] @ _dh(0, FLANGE_D, 0, 0)
    Tt = Tf @ _dh(0, TCP_D, 0, -np.pi / 4)
    return out + [Tf, Tt]


def skeleton(q):
    """arm points, capsule segments (name, p0, p1, radius) and frame origins."""
    F = fk_frames(q)
    o = [np.zeros(3)] + [f[:3, 3] for f in F]              # o[0]=base, o[1..7]=link frames, o[8]=flange, o[9]=tcp
    Tf, Tt = F[7], F[8]
    fing = [Tt[:3, 3] + Tt[:3, 1] * s * 0.04 + Tt[:3, 2] * 0.0 for s in (-1, 1)]
    elbow = o[4] + F[3][:3, 2] * 0.0
    pts = np.array([o[2], o[3], o[4], o[5], o[6], o[7], o[8], Tf[:3, 3] + Tf[:3, 2] * 0.05, o[9], fing[0], fing[1]])
    segs = [("upper", o[3], o[4], 0.065), ("fore", o[4], o[5], 0.065), ("fore2", o[5], o[6], 0.06),
            ("wrist", o[6], o[8], 0.06), ("hand", Tf[:3, 3], o[9], 0.075)]
    return pts, segs, o


def seg_dist(p0, p1, q0, q1):
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, b = d1 @ d1, d2 @ d2, d1 @ d2
    c, f = d1 @ r, d2 @ r
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
    t = (b * s + f) / e if e > 1e-12 else 0.0
    if t < 0: t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1: t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p0 + d1 * s) - (q0 + d2 * t)))


def self_collision_margin(q):
    """smallest (distance - radii) between non-adjacent capsules, plus the column (base..link2) against forearm and below, in m."""
    _, segs, o = skeleton(q)
    col = ("col", np.zeros(3), o[2], 0.08)
    S = {n: (p0, p1, r) for n, p0, p1, r in segs}
    pairs = [("upper", "fore2"), ("upper", "wrist"), ("upper", "hand")]      # fore/wrist/hand are adjacent or rigidly coupled: skipped
    m = min(seg_dist(S[a][0], S[a][1], S[b][0], S[b][1]) - S[a][2] - S[b][2] for a, b in pairs)
    for n in ("fore", "fore2", "wrist", "hand"):
        m = min(m, seg_dist(col[1], col[2], S[n][0], S[n][1]) - col[3] - S[n][2])
    return m


def floor_margin(q, z_floor=0.0):
    """lowest point of the arm segments before the hand, minus their radius; the hand is judged by its fingertips instead."""
    pts, segs, _ = skeleton(q)
    arm = min(min(p0[2], p1[2]) - r - z_floor for n, p0, p1, r in segs[1:] if n != "hand")
    return min(arm, pts[9:, 2].min() - 0.04 - z_floor)
