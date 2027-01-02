#!/usr/bin/env python3
"""FR3 forward kinematics from the URDF: link poses in fr3_link0 as {link: [x, y, z, qx, qy, qz, qw]}.

  links = fk(q7, finger=0.04)

The URDF is fr3.urdf next to this file, generated from franka_description (see the README).
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fr3.urdf')


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(a, t):
    a = np.asarray(a, float) / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def _quat(R):  # -> x,y,z,w
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    return [x, y, z, w]


JOINTS = []
for j in ET.parse(URDF).getroot().findall('joint'):
    o = j.find('origin')
    xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
    rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
    ax = j.find('axis')
    JOINTS.append(dict(name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'),
                       child=j.find('child').get('link'), xyz=np.array(xyz), R=_rpy(*rpy),
                       axis=[float(v) for v in ax.get('xyz').split()] if ax is not None else None))

ARM = [f'fr3_joint{i}' for i in range(1, 8)]
KEEP = ['fr3_link0', 'fr3_link1', 'fr3_link2', 'fr3_link3', 'fr3_link4', 'fr3_link5', 'fr3_link6',
        'fr3_link7', 'fr3_hand', 'fr3_leftfinger', 'fr3_rightfinger', 'fr3_hand_tcp']


def fk_T(q, finger=0.04):
    """q: 7 arm joints (rad). finger: each finger's opening (m). -> {link: 4x4}"""
    val = dict(zip(ARM, [float(v) for v in q]))
    val['fr3_finger_joint1'] = val['fr3_finger_joint2'] = float(finger)
    T = {'fr3_link0': np.eye(4), 'base': np.eye(4)}
    pending = list(JOINTS)
    while pending:
        rest = []
        for j in pending:
            if j['parent'] not in T:
                rest.append(j)
                continue
            A = np.eye(4)
            A[:3, :3], A[:3, 3] = j['R'], j['xyz']
            M = np.eye(4)
            v = val.get(j['name'], 0.0)
            if j['type'] in ('revolute', 'continuous'):
                M[:3, :3] = _axis_angle(j['axis'], v)
            elif j['type'] == 'prismatic':
                M[:3, 3] = np.asarray(j['axis']) * v
            T[j['child']] = T[j['parent']] @ A @ M
        if len(rest) == len(pending):
            break
        pending = rest
    return T


def fk(q, finger=0.04):
    T = fk_T(q, finger)
    return {k: [float(v) for v in T[k][:3, 3]] + [float(v) for v in _quat(T[k][:3, :3])] for k in KEEP if k in T}


if __name__ == '__main__':
    import json
    import sys
    q = [float(v) for v in sys.argv[1].split(',')]
    print(json.dumps({k: np.round(v, 4).tolist() for k, v in fk(q).items()}))
