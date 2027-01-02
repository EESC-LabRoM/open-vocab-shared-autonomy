#!/usr/bin/env python3
"""Capture one calibration pose: the depth of a ZED with the arm in view, and the joint angles.

  python3 capture_pose.py OUT_DIR POSE_NAME [N=8] [--raw] [--cams zed1]
    --raw   subscribe to the 32FC1 depth_registered (default: compressedDepth)
Writes OUT/POSE.json {q, finger, links (FK of the URDF), zed1: K, w, h, ...} and OUT/POSE_zed1_depth.npy, the per-pixel
median over N frames (0 = invalid). Keep the arm still. Exit 0 ok, 2 no joints, 4 no frames, 5 not synchronized.
"""
from collections import deque
import argparse
import json
import os
import struct
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fr3_fk import ARM, fk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('pose')
ap.add_argument('n', nargs='?', type=int, default=8)
ap.add_argument('--raw', action='store_true')
ap.add_argument('--cams', default='zed1')
ap.add_argument('--timeout', type=float, default=40.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
CAMS = [c for c in a.cams.split(',') if c]
q_be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)


def decode_cd(m):
    raw = bytes(m.data)
    _fmt, A, B = struct.unpack('<iff', raw[:12])
    png = cv2.imdecode(np.frombuffer(raw[12:], np.uint8), cv2.IMREAD_UNCHANGED)
    if png is None:
        return None
    if png.dtype == np.uint16 and 'compressedDepth' in m.format and '32FC1' in m.format:
        f = png.astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            d = np.where(f > 0, A / (f - B), 0.0)
        return d.astype(np.float32)
    return png.astype(np.float32) / (1000.0 if png.dtype == np.uint16 else 1.0)


def decode_raw(m):
    if m.encoding == '32FC1':
        return np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width).copy()
    if m.encoding in ('16UC1', 'mono16'):
        return np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width).astype(np.float32) / 1000.0
    return None


rclpy.init()
n = Node('calib_capture')
js = {'q': None, 'fing': None, 't': None, 'hist': []}


def on_js(m):
    d = dict(zip(m.name, m.position))
    if all(k in d for k in ARM):
        q = [float(d[k]) for k in ARM]
        js['q'], js['t'] = q, time.time()
        js['fing'] = [float(d.get('fr3_finger_joint1', 0.04)), float(d.get('fr3_finger_joint2', 0.04))]
        js['hist'].append(q)


n.create_subscription(JointState, '/joint_states', on_js, 10)
fr = {c: deque(maxlen=a.n) for c in CAMS}
info = {}
stamps={c:deque(maxlen=a.n) for c in CAMS}
def on_depth(c,m,decoder):
    fr[c].append(decoder(m))
    stamps[c].append(m.header.stamp.sec+m.header.stamp.nanosec*1e-9)

for c in CAMS:
    if a.raw:
        n.create_subscription(Image, f'/{c}/zed_node/depth/depth_registered',
                              lambda m,c=c:on_depth(c,m,decode_raw), q_be)
    else:
        n.create_subscription(CompressedImage, f'/{c}/zed_node/depth/depth_registered/compressedDepth',
                              lambda m,c=c:on_depth(c,m,decode_cd), q_be)
    n.create_subscription(CameraInfo, f'/{c}/zed_node/depth/camera_info', lambda m, c=c: info.__setitem__(c, m), q_be)

t0 = time.time()
while js['q'] is None and time.time() - t0 < 10:
    rclpy.spin_once(n, timeout_sec=0.1)
if js['q'] is None:
    print(f'{a.pose} FAIL: no /joint_states with fr3_joint1..7'); sys.exit(2)
q0 = list(js['q'])
for c in CAMS:  # drop frames that arrived before q0 was known
    fr[c].clear(); stamps[c].clear()
t0 = time.time()
def synchronized():
    return all(len(fr[c])>=a.n and c in info and stamps[c]
               and 0<=time.time()-stamps[c][-1]<.5
               for c in CAMS) and time.time()-js['t']<.2
while time.time()-t0<a.timeout:
    rclpy.spin_once(n,timeout_sec=.02)
    if synchronized():break
if not synchronized():
    print('FAIL: cameras/joints did not become fresh and synchronized')
    sys.exit(5)
capture_time=time.time()
q1 = list(js['q'])
L0, L1 = fk(q0, js['fing'][0]), fk(q1, js['fing'][0])
moved = max(np.linalg.norm(np.array(L0[k][:3]) - np.array(L1[k][:3])) for k in L0)
H = np.array(js['hist'])
out = {'q': q1, 'q_start': q0, 'finger': js['fing'], 'links': L1,
       'moved_during_capture_m': float(moved), 'q_std_rad': float(H.std(0).max()) if len(H) > 1 else 0.0,
       'n_joint_msgs': len(H), 't': capture_time}
short = []
for c in CAMS:
    D = [d for d in fr[c] if d is not None]
    if not D or c not in info:
        short.append(c)
        continue
    D = np.stack(D).astype(np.float32)
    D[(D <= 0) | ~np.isfinite(D)] = np.nan
    with np.errstate(all='ignore'):
        med = np.nanmedian(D, 0)
    np.save(f'{a.out}/{a.pose}_{c}_depth.npy', np.nan_to_num(med, nan=0.0).astype(np.float32))
    m = info[c]
    out[c] = {'K': list(m.k), 'w': m.width, 'h': m.height, 'frame': m.header.frame_id,
              'n': int(len(D)), 'shape': list(D.shape[1:]), 'format': 'raw' if a.raw else 'compressedDepth'}
for c in CAMS:
    if c in out and stamps[c]:
        out[c]['depth_stamps_s']=list(stamps[c])
        out[c]['depth_last_age_s']=capture_time-stamps[c][-1]
json.dump(out, open(f'{a.out}/{a.pose}.json', 'w'))
print(a.pose, {c: out[c]['n'] for c in CAMS if c in out}, 'moved during capture (m):', round(moved, 4),
      'MISSING:' if short else '', ','.join(short))
sys.exit(4 if short else 0)
