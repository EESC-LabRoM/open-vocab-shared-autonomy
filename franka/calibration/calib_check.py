#!/usr/bin/env python3
"""Is the camera calibration still right? Checks it on ONE capture, without moving the arm.

  python3 calib_check.py RUN_DIR POSE --calib extrinsic_zed1.json [--cam zed1] [--table-z 0.0]

  arm_resid_mm   median point-to-plane distance of the depth pixels within 2 cm of the arm model
  arm_inlier     fraction of the pixels near the arm (< 6 cm) within 5 mm of its surface
  table_dz_mm    height of the table under the calibration minus --table-z
  icp_shift_mm   correction of a single-pose ICP (one pose constrains it poorly: for information only)
Verdict: OK | DRIFT (calibrate again) | NO_VIEW (arm not seen) | INCONCLUSIVE (too little of the arm in view: spread the
arm and repeat). Exit 0 = OK, 1 = DRIFT, 2 = not checkable.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robotfit_lib as rf  # noqa: E402
import calib_verdict as cv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('pose')
ap.add_argument('--calib', required=True, help='JSON with T_base_cam and depth_scale')
ap.add_argument('--cam', default='zed1')
ap.add_argument('--table-z', type=float, default=0.0)
# a good calibration gave resid 4.1-5.0 mm, inlier 0.43-0.53 and table 1.3-3.1 mm; a drifted one 8.4-8.9 mm and 0.10-0.17
ap.add_argument('--max-resid-mm', type=float, default=6.5)
ap.add_argument('--min-inlier', type=float, default=0.30)
ap.add_argument('--max-table-mm', type=float, default=8.0)
# below this many close arm points a failed arm gate is INCONCLUSIVE, not DRIFT (see calib_verdict.py)
ap.add_argument('--min-close', type=int, default=10000)
ap.add_argument('--json-out', default='')
a = ap.parse_args()

meta = json.load(open(f'{a.run}/{a.pose}.json'))
MP, MN = rf.model(meta['links'])
tree = cKDTree(MP)
if a.cam not in meta:
    sys.exit(f'{a.cam} is not in {a.pose}.json')
calib = json.load(open(a.calib))
T = np.array(calib['T_base_cam'], float)
D = np.load(f'{a.run}/{a.pose}_{a.cam}_depth.npy') * np.float32(calib.get('depth_scale', 1.0))
K = np.array(meta[a.cam]['K']).reshape(3, 3)
P, _, _ = rf.cam_pts(D, K, D.shape[1] / meta[a.cam]['w'])
B = P @ T[:3, :3].T + T[:3, 3]
d, j = tree.query(B)
near = (d < 0.06) & (B[:, 2] > 0.08)
close = (d < 0.02) & (B[:, 2] > 0.08)
r = {'n_near': int(near.sum()), 'n_close': int(close.sum())}
if near.sum() < 800:
    r['verdict'] = 'NO_VIEW'
else:
    pp = np.abs(np.einsum('ij,ij->i', MP[j[close]] - B[close], MN[j[close]])) if close.sum() else np.array([np.nan])
    r['arm_resid_mm'] = round(float(1000 * np.median(pp)), 2)
    pn = np.abs(np.einsum('ij,ij->i', MP[j[near]] - B[near], MN[j[near]]))
    r['arm_inlier'] = round(float((pn < 0.005).mean()), 3)
    tb = rf.table(T, P, a.table_z)
    r['table_dz_mm'] = round(tb['z_at_0.5_-0.1_mm'] - 1000 * a.table_z, 1) if tb else None
    sel = (d < 0.12) & (B[:, 2] > 0.08)
    Ti = rf.icp(T, [(P[sel], MP, MN, tree)])
    r['icp_shift_mm'] = round(rf.dT(T, Ti)[1], 1)
    r['icp_rot_deg'] = round(rf.dT(T, Ti)[0], 2)
    r['verdict'], r['failed'] = cv.judge(
        r['n_close'], r['arm_resid_mm'], r['arm_inlier'], r['table_dz_mm'],
        a.max_resid_mm, a.min_inlier, a.max_table_mm, a.min_close)
print(f'{a.cam}: {r["verdict"]} ' + ' '.join(f'{k}={v}' for k, v in r.items() if k != 'verdict'))
if a.json_out:
    json.dump({a.cam: r}, open(a.json_out, 'w'), indent=1)
sys.exit({'OK': 0, 'DRIFT': 1}.get(r['verdict'], 2))
