"""Tests of the grasp selection on a synthetic box and recorded poses. numpy only:

  python3 grasp/tests/test_grasp_rank.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from grasp_select import (density_gate, execution_pose, grasp_metrics,
                          matrix_from_quat, object_box, object_cloud,
                          object_shift, panda_tool_quat, rank_grasps,
                          rank_score, select_grasp, tcp_of_pose)


def _box_cloud(cx=0.5, cy=-0.2, z0=0.05, z1=0.20, sx=0.10, sy=0.06, n=4000,
               seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(cx - sx / 2, cx + sx / 2, n),
                            rng.uniform(cy - sy / 2, cy + sy / 2, n),
                            rng.uniform(z0, z1, n)])


def _top_down(x, y, z_hand, yaw=0.0):
    """Top-down hand pose: approach +tool-z pointing down (-world-z)."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, -1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z_hand]
    return T


def test_tcp_and_wrap_geometry():
    top = 0.20
    T = _top_down(0.5, -0.2, top + 0.103 - 0.030)  # TCP 30 mm below top
    tcp = tcp_of_pose(T)
    assert abs(tcp[2] - (top - 0.030)) < 1e-9, f'tcp z wrong: {tcp[2]}'
    m = grasp_metrics(_box_cloud(), T, [0.5, -0.2], top)
    assert abs(m['wrap'] - 0.030) < 1e-9, f'wrap wrong: {m["wrap"]}'
    assert abs(m['vert'] - 1.0) < 1e-9, f'vert wrong: {m["vert"]}'
    assert m['off_xy'] < 1e-9, f'off wrong: {m["off_xy"]}'


def test_centered_beats_offcenter_despite_lower_conf():
    Pc = _box_cloud()
    top, C = 0.20, [0.5, -0.2]
    good = _top_down(0.5, -0.2, top + 0.103 - 0.030)          # centered, conf .70
    bad = _top_down(0.5 + 0.09, -0.2, top + 0.103 - 0.030)    # 90 mm off, conf .90
    mg = grasp_metrics(Pc, good, C, top)
    mb = grasp_metrics(Pc, bad, C, top)
    sg, _ = rank_score(0.70, mg, 0.05, len(Pc))
    sb, _ = rank_score(0.90, mb, 0.05, len(Pc))
    assert sg > sb, f'centered {sg:.4f} must beat off-center {sb:.4f}'


def test_straddle_beats_edge():
    Pc = _box_cloud()
    top, C = 0.20, [0.5, -0.2]
    mid = _top_down(0.5, -0.2, top + 0.103 - 0.030)            # TCP in the box
    edge = _top_down(0.5 + 0.049, -0.2, top + 0.103 - 0.030)   # TCP at +x face
    mm = grasp_metrics(Pc, mid, C, top)
    me = grasp_metrics(Pc, edge, C, top)
    assert mm['bilateral'] > 0.7, f'mid bilateral too low: {mm["bilateral"]}'
    assert me['bilateral'] < 0.4, f'edge bilateral too high: {me["bilateral"]}'
    sm, _ = rank_score(0.7, mm, 0.05, len(Pc))
    se, _ = rank_score(0.7, me, 0.05, len(Pc))
    assert sm > se, 'straddle must beat edge at equal confidence'


def test_side_grasps_gated():
    Pc = _box_cloud()
    top = 0.20
    side = np.eye(4)  # approach +x (horizontal): vert = -R[2,2] = -1
    side[:3, 3] = [0.5, -0.2, 0.15]
    downs = []
    for k in range(4):
        T = _top_down(0.5 + 0.007 * k, -0.2, top + 0.103 - 0.030)
        downs.append(np.concatenate([T.reshape(-1), [0.5]]))
    G = np.vstack([np.concatenate([side.reshape(-1), [0.99]])] + downs)
    ranked = rank_grasps(G, Pc, [0.5, -0.2], [0.10, 0.06], top)
    idxs = [i for i, _, _, _ in ranked]
    assert 0 not in idxs, 'side grasp (conf 0.99) must be gated out'
    assert len(ranked) == 4, f'expected 4 survivors, got {len(ranked)}'


def test_shallow_graze_loses():
    Pc = _box_cloud()
    top, C = 0.20, [0.5, -0.2]
    deep = _top_down(0.5, -0.2, top + 0.103 - 0.030)
    shallow = _top_down(0.5, -0.2, top + 0.103 + 0.010)  # TCP 10 mm above top
    md = grasp_metrics(Pc, deep, C, top)
    ms = grasp_metrics(Pc, shallow, C, top)
    sd, _ = rank_score(0.7, md, 0.05, len(Pc))
    ss, _ = rank_score(0.7, ms, 0.05, len(Pc))
    assert sd > ss, '30 mm wrap must beat a fingertip graze'


def test_full_ranking_orders_sensibly():
    Pc = _box_cloud()
    top = 0.20
    T_best = _top_down(0.5, -0.2, top + 0.103 - 0.030)
    T_off = _top_down(0.5 + 0.08, -0.2, top + 0.103 - 0.030)
    T_air = _top_down(0.5, -0.2 + 0.20, top + 0.103 - 0.030)  # outside cloud
    G = np.vstack([np.concatenate([T.reshape(-1), [c]]) for T, c in
                   [(T_air, 0.95), (T_off, 0.90), (T_best, 0.70)]])
    ranked = rank_grasps(G, Pc, [0.5, -0.2], [0.10, 0.06], top)
    assert ranked[0][0] == 2, f'centered grasp must win, got idx {ranked[0][0]}'
    assert ranked[-1][0] == 0, 'air grasp must rank last'
    _, _, _, b = ranked[0]
    for k in ('center_w', 'density_w', 'bilateral_w', 'wrap_w', 'contact_w'):
        assert k in b, f'breakdown missing {k}'


def _tilted_grasp(x, y, z_hand, tilt_deg=30.0):
    """Hand pose leaning tilt_deg off vertical: tool-z is NOT world -z."""
    t = np.radians(tilt_deg)
    R = np.array([[np.cos(t), 0.0, np.sin(t)],
                  [0.0, 1.0, 0.0],
                  [-np.sin(t), 0.0, -np.cos(t)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z_hand]
    return T


def test_density_gate_measures_at_tool_tcp():
    T = _tilted_grasp(0.5, -0.2, 0.30, tilt_deg=30.0)
    tcp = tcp_of_pose(T)  # true fingertip, 51 mm sideways of hand-z projection
    rng = np.random.default_rng(1)
    Pc = tcp + rng.normal(0, 0.008, (2000, 3))  # dense exactly at the TCP
    rows = []
    for k in range(5):  # five near-identical tilted candidates (gate needs 5)
        Tk = T.copy()
        Tk[:3, 3] += [0.002 * k, 0.0, 0.0]
        rows.append(np.concatenate([Tk.reshape(-1), [0.9 - 0.01 * k]]))
    G = np.vstack(rows)
    keep, starved, scored = density_gate(G, Pc, list(range(5)))
    assert keep == list(range(5)), f'true-TCP grasps must survive, got {keep}'
    assert not starved, f'gate must not starve on dense TCP (nnears={[n for _, n in scored]})'
    assert all(n >= 150 for _, n in scored), 'too few pts at the TCP'


def test_off_xy_measured_at_tcp_not_hand_origin():
    Pc = _box_cloud()
    top, C = 0.20, [0.5, -0.2]
    # 30-degree tilt: hand origin is 51.5 mm sideways of centre, TCP is centred.
    T = _tilted_grasp(0.5 - 0.0515, -0.2, 0.30, tilt_deg=30.0)
    m = grasp_metrics(Pc, T, C, top)
    assert abs(tcp_of_pose(T)[0] - C[0]) < 1e-3
    assert m['off_xy'] < 0.001, \
        f"centering must use TCP, not hand origin: off_xy={m['off_xy']:.4f}"


def _quat_angle_deg(a, b):
    d = abs(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
    return np.degrees(2 * np.arccos(min(1.0, d)))


def test_panda_tool_orientation_matches_executed_grasp():
    # a GraspGen orientation and the hand orientation that was executed for it
    q_canonical = [0.8762567043304443, 0.48027971386909485,
                   0.03399773687124252, -0.018704233691096306]
    q_runner = [0.959216, -0.279998, 0.010814, -0.037266]
    q_tool = panda_tool_quat(q_canonical)
    assert _quat_angle_deg(q_tool, q_runner) < 0.1, \
        f'converted tool orientation differs: {q_tool}'


def test_panda_tool_orientation_preserves_tcp_axis():
    q_canonical = [0.07228361070156097, 0.9624422192573547,
                   0.18621748685836792, 0.18385641276836395]  # grasp of a ball
    Rc = matrix_from_quat(q_canonical)
    Rt = matrix_from_quat(panda_tool_quat(q_canonical))
    assert np.allclose(Rt[:, 2], Rc[:, 2], atol=1e-9), 'tool Z/TCP axis changed'
    assert np.allclose(Rt[:, 0], Rc[:, 1], atol=1e-9), \
        'Panda closing axis must come from canonical +Y after Rz90'


def test_execution_pose_shifts_tcp_and_keeps_tool_orientation():
    pick = dict(pos=[0.3215, -0.1801, 0.1590],
                quat_xyzw=[0.07228361070156097, 0.9624422192573547,
                           0.18621748685836792, 0.18385641276836395])
    pose = execution_pose(pick, np.array([0.3315, -0.1701, 0.1690]))
    assert np.allclose(pose['pos'], [0.3315, -0.1701, 0.1690])
    # Original TCP (0.3607,-0.1459,0.0701) shifted by the same (+10,+10,+10) mm.
    assert np.allclose(pose['tcp'], [0.3707, -0.1359, 0.0801], atol=0.001), \
        f"shifted TCP wrong: {pose['tcp']}"
    assert _quat_angle_deg(pose['tool_quat_xyzw'],
                           panda_tool_quat(pick['quat_xyzw'])) < 1e-9


def test_density_gate_scales_with_cloud_size():
    T = _tilted_grasp(0.5, -0.2, 0.30, tilt_deg=30.0)
    tcp = tcp_of_pose(T)
    rng = np.random.default_rng(2)
    near = tcp + rng.normal(0, 0.008, (100, 3))
    far = tcp + np.array([0.4, 0.4, 0.4]) + rng.normal(0, 0.01, (400, 3))
    Pc = np.vstack([near, far])
    rows = []
    for k in range(5):
        Tk = T.copy()
        Tk[:3, 3] += [0.001 * k, 0.0, 0.0]
        rows.append(np.concatenate([Tk.reshape(-1), [0.9]]))
    keep, starved, _ = density_gate(np.vstack(rows), Pc, list(range(5)))
    assert keep == list(range(5)) and not starved, \
        '100 dense points in a 500-point cloud must not look sparse'


def test_edge_grasp_hard_rejected_in_large_pool():
    """A grasp with its TCP 34.5 mm off the centroid of a ball (about one
    radius) used to win on the contact terms. With enough candidates, a grasp
    on the edge is excluded, not only outscored."""
    Pc = _box_cloud()
    top = 0.20
    rows = []
    for k, dx in enumerate((0.0, 0.005, 0.010, 0.015)):
        T = _top_down(0.5 + dx, -0.2, top + 0.103 - 0.030)
        rows.append(np.concatenate([T.reshape(-1), [0.50 + 0.05 * k]]))
    T_edge = _top_down(0.5 + 0.035, -0.2, top + 0.103 - 0.030)
    rows.append(np.concatenate([T_edge.reshape(-1), [0.99]]))
    ranked = rank_grasps(np.vstack(rows), Pc, [0.5, -0.2], [0.10, 0.06], top)
    idxs = [r[0] for r in ranked]
    assert 4 not in idxs, f'edge grasp (35 mm off) must be rejected, got {idxs}'
    assert all(r[2]['off_xy'] <= 0.025 for r in ranked), \
        'every survivor must sit within half the cloud radius of centre'


def test_cloud_and_selection_from_images():
    """Ray-cast a 6 cm box on a table, move it, and follow it."""
    K = np.array([[500., 0, 320.], [0, 500., 180.], [0, 0, 1.]])
    R = np.array([[1., 0, 0], [0, -1., 0], [0, 0, -1.]])   # camera 1 m above the table, looking down
    t = np.array([0.5, -0.2, 1.0])

    def images(dx, dy):
        v, u = np.mgrid[0:360, 0:640]
        x, y = (u - 320) / 500., (v - 180) / 500.
        depth = np.full((360, 640), 1.0, np.float32)
        top = (np.abs(x * 0.94 - dx) < 0.03) & (np.abs(y * 0.94 + dy) < 0.03)
        depth[top] = 0.94
        return (top * 255).astype(np.uint8), depth
    P = object_cloud(*images(0., 0.), K, R, t, 0.015)
    assert P is not None and abs(P[:, 2].mean() - 0.06) < 1e-3, 'box top is at z = 6 cm'
    assert np.allclose(np.median(P, 0)[:2], [0.5, -0.2], atol=0.003)
    P2 = object_cloud(*images(0.05, -0.04), K, R, t, 0.015)
    shift = object_shift(object_box(P), object_box(P2))
    assert np.allclose(shift, [0.05, -0.04, 0.], atol=0.004), f'shift {shift}'
    assert np.all(object_shift(object_box(P), object_box(P)) == 0)
    rows = [np.r_[_top_down(0.5 + 0.004 * k, -0.2, 0.06 + 0.103 - 0.03).reshape(-1), 0.6] for k in range(5)]
    rows.append(np.r_[_top_down(0.9, 0.3, 0.14).reshape(-1), 0.99])          # away from the object
    pick = select_grasp(np.vstack(rows), P)
    assert np.allclose(pick['pos'][:2], [0.5, -0.2], atol=0.01), f'picked {pick["pos"]}'
    pose = execution_pose(pick, pick['pos'] + shift)
    assert np.allclose(pose['pos'] - pick['pos'], shift)
    assert object_cloud(np.zeros((360, 640), np.uint8), images(0, 0)[1], K, R, t, 0.015) is None


if __name__ == '__main__':
    test_tcp_and_wrap_geometry()
    test_centered_beats_offcenter_despite_lower_conf()
    test_straddle_beats_edge()
    test_side_grasps_gated()
    test_shallow_graze_loses()
    test_full_ranking_orders_sensibly()
    test_density_gate_measures_at_tool_tcp()
    test_off_xy_measured_at_tcp_not_hand_origin()
    test_panda_tool_orientation_matches_executed_grasp()
    test_panda_tool_orientation_preserves_tcp_axis()
    test_execution_pose_shifts_tcp_and_keeps_tool_orientation()
    test_density_gate_scales_with_cloud_size()
    test_edge_grasp_hard_rejected_in_large_pool()
    test_cloud_and_selection_from_images()
    print('14/14 PASS')
