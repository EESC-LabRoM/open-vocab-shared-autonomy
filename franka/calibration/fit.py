#!/usr/bin/env python3
"""Fit the camera pose, and a depth scale, to the captures of capture_pose.py.

  python3 fit.py RUN_DIR --init rough.json [--cam zed1] [--table-z 0.0] [--no-fit-scale]

--init is a JSON with a rough T_base_cam (4x4, camera optical frame in fr3_link0), within about 10 cm of the truth.
Arm pixels = within 12 cm of the arm model under --init AND (moved between poses OR within 4 cm), above the table.
Gates: residual and pose spread when one pose is left out, and the height of the table. Writes RUN_DIR/extrinsic_<cam>.json
with T_base_cam and depth_scale, which belong together: camera_tf.py takes the file, robot_segmenter.py the scale.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robotfit_lib as rf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('--init', required=True, help='JSON with a rough T_base_cam')
ap.add_argument('--cam', default='zed1')
ap.add_argument('--table-z', type=float, default=0.0, help='height of the table in fr3_link0 (m)')
ap.add_argument('--max-pts', type=int, default=0, help='cap the arm points per pose (0 = no cap; 8000 is 3-4x faster)')
ap.add_argument('--fit-scale', action=argparse.BooleanOptionalAction, default=True,
                help='7 DOF: pose and depth scale')
a = ap.parse_args()
GATE_LOO_MM, GATE_SPREAD_MM, GATE_SPREAD_DEG, GATE_TABLE_MM = 6.0, 6.0, 0.5, 10.0

POSES = rf.poses_in(a.run)
if len(POSES) < 4:
    sys.exit(f'only {len(POSES)} poses in {a.run}: need >= 4')
init = json.load(open(a.init))
T0, s0 = np.array(init['T_base_cam'], float), float(init.get('depth_scale', 1.0))
r = rf.fit(rf.load(a.run, a.cam, POSES, depth_scale=s0), a.cam, T0, table_z=a.table_z, fit_scale=a.fit_scale,
           max_pts=a.max_pts or None)
print(f'{a.cam}: {len(r["usable"])}/{len(POSES)} usable poses (>= 800 arm points): {r["npts"]}')
if 'T' not in r:
    sys.exit(f'FAIL: {r["fail"]}')
T, scale = r['T'], s0 * r.get('scale', 1.0)
print(f'  residual before (mm): {np.round(r["r0"], 1).tolist()}')
print(f'  residual after  (mm): {np.round(r["r1"], 1).tolist()}')
print(f'  correction: {r["corr"][0]:.2f} deg, {r["corr"][1]:.1f} mm; camera at {np.round(T[:3, 3], 4).tolist()}; '
      f'depth scale {scale:.4f}')
print(f'  leave one pose out: residual {r["loo_med"]:.1f} mm, spread {r["spread"][0]:.2f} deg / {r["spread"][1]:.1f} mm')
tb = r['table']
if tb:
    print(f'  table under the fit: {tb["z_at_0.5_-0.1_mm"]:.1f} mm (expected {1000 * a.table_z:.1f}), '
          f'tilt {tb["tilt_deg"]:.2f} deg')
gates = {'loo_resid': bool(r['loo_med'] <= GATE_LOO_MM),
         'loo_spread': bool(r['spread'][1] <= GATE_SPREAD_MM and r['spread'][0] <= GATE_SPREAD_DEG),
         'table_height': bool(tb) and bool(abs(tb['z_at_0.5_-0.1_mm'] - 1000 * a.table_z) <= GATE_TABLE_MM)}
ok = all(gates.values())
p = f'{a.run}/extrinsic_{a.cam}.json'
json.dump({'T_base_cam': [[float(v) for v in row] for row in T], 'depth_scale': float(scale), 'gates': gates,
           'gates_pass': ok}, open(p, 'w'), indent=1)
print(f'  {"PASS" if ok else "FAIL"} {gates}\n  wrote {p}')
sys.exit(0 if ok else 1)
