#!/usr/bin/env python3
"""Camera-to-robot calibration against the arm itself.

Trimmed point-to-plane ICP of the camera depth onto the visual meshes of the FR3 (config.json, meshes/franka_description)
at the link poses of each capture, all poses jointly: 6 DOF pose, or 7 DOF with a depth scale.
"""
import glob
import json
import os

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(f'{HERE}/config.json'))
TRIMS = (0.08, 0.04, 0.02, 0.012, 0.008)


def qR(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_LINK = None


def link_samples():
    global _LINK
    if _LINK is None:
        _LINK = {}
        for v in CFG['visuals']:
            m = trimesh.load(f'{HERE}/meshes/{v["mesh"]}', force='mesh')
            n = int(np.clip(m.area * 2.5e5, 1500, 9000))
            P, fi = trimesh.sample.sample_surface(m, n, seed=0)
            _LINK.setdefault(v['link'], []).append((np.asarray(P), np.asarray(m.face_normals[fi])))
    return _LINK


def model(links):
    P, N = [], []
    for l, parts in link_samples().items():
        if l not in links:
            continue
        R, t = qR(links[l][3:]), np.array(links[l][:3])
        for p, nn in parts:
            P.append(p @ R.T + t)
            N.append(nn @ R.T)
    return np.vstack(P), np.vstack(N)


def cam_pts(depth, K, sx):
    fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sx, K[0, 2] * sx, K[1, 2] * sx
    v, u = np.nonzero((depth > 0.2) & (depth < 2.5))
    z = depth[v, u]
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1), v, u


def se3(x):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(x[:3], float))[0]
    T[:3, 3] = x[3:]
    return T


def icp(T0, data, trims=TRIMS, iters=15):
    T = T0.copy()
    for trim in trims:
        for _ in range(iters):
            A, b = [], []
            for Popt, MP, MN, tree in data:
                S = Popt @ T[:3, :3].T + T[:3, 3]
                d, j = tree.query(S)
                m = d < trim
                s, n = S[m], MN[j[m]]
                A.append(np.hstack([np.cross(s, n), n]))
                b.append(np.einsum('ij,ij->i', MP[j[m]] - s, n))
            A, b = np.vstack(A), np.concatenate(b)
            if len(b) < 6:
                return T
            x = np.linalg.lstsq(A, b, rcond=None)[0]
            T = se3(x) @ T
            if np.abs(x).max() < 1e-6:
                break
    return T


def icp7(T0, data, s0=1.0, trims=TRIMS, iters=15):
    """Pose + depth scale s (optical-frame points scaled by s == z' = s*z along each ray). -> (T, s).
    Linearised point-to-plane: n.(dR x S + dt) + n.(R P) ds = n.(M - S)."""
    T, sc = T0.copy(), float(s0)
    for trim in trims:
        for _ in range(iters):
            A, b = [], []
            for Popt, MP, MN, tree in data:
                RP = (sc * Popt) @ T[:3, :3].T
                S = RP + T[:3, 3]
                d, j = tree.query(S)
                m = d < trim
                ss, n = S[m], MN[j[m]]
                A.append(np.hstack([np.cross(ss, n), n, np.einsum('ij,ij->i', RP[m] / sc, n)[:, None]]))
                b.append(np.einsum('ij,ij->i', MP[j[m]] - ss, n))
            A, b = np.vstack(A), np.concatenate(b)
            if len(b) < 7:
                return T, sc
            x = np.linalg.lstsq(A, b, rcond=None)[0]
            T = se3(x[:6]) @ T
            sc += x[6]
            if np.abs(x).max() < 1e-6:
                break
    return T, sc


def resid_s(T, data, sc, trim=0.02):
    return resid(T, [(sc * P, MP, MN, tr) for P, MP, MN, tr in data], trim)


def resid(T, data, trim=0.02):
    out = []
    for Popt, MP, MN, tree in data:
        S = Popt @ T[:3, :3].T + T[:3, 3]
        d, j = tree.query(S)
        m = d < trim
        pp = np.abs(np.einsum('ij,ij->i', MP[j[m]] - S[m], MN[j[m]]))
        out.append(float(1000 * np.median(pp)) if m.sum() else float('nan'))
    return out


def dT(Ta, Tb):
    """(rotation deg, optical-centre distance mm) between two T_base_cam."""
    D = np.linalg.inv(Ta) @ Tb
    return (float(np.degrees(np.linalg.norm(cv2.Rodrigues(D[:3, :3])[0]))),
            float(1000 * np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])))


def table(T, Pcam, table_z):
    """Table plane in base from points near z~table_z inside the workspace box."""
    B = Pcam @ T[:3, :3].T + T[:3, 3]
    m = (B[:, 0] > 0.30) & (B[:, 0] < 0.80) & (np.abs(B[:, 1]) < 0.40) & (np.abs(B[:, 2] - table_z) < 0.06)
    B = B[m]
    if len(B) < 2000:
        return None
    for _ in range(3):  # LSQ plane z = a x + b y + c, trimmed
        A = np.c_[B[:, 0], B[:, 1], np.ones(len(B))]
        c = np.linalg.lstsq(A, B[:, 2], rcond=None)[0]
        r = B[:, 2] - A @ c
        B = B[np.abs(r) < max(0.004, 2.5 * np.median(np.abs(r)))]
    nrm = np.array([-c[0], -c[1], 1.0])
    nrm /= np.linalg.norm(nrm)
    return {'z_at_0.5_-0.1_mm': float(1000 * (c[0] * 0.5 + c[1] * -0.1 + c[2])), 'normal': nrm, 'n': int(len(B)),
            'tilt_deg': float(np.degrees(np.arccos(nrm[2])))}


def poses_in(run):
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{run}/P*.json'))


def load(run, cam, poses=None, depth_scale=1.0):
    """-> list of (pose, meta, links, scaled depth)."""
    out = []
    for p in poses or poses_in(run):
        meta = json.load(open(f'{run}/{p}.json'))
        if cam not in meta:
            continue
        D = np.load(f'{run}/{p}_{cam}_depth.npy')
        out.append((p, meta, meta['links'], D * np.float32(depth_scale)))
    return out


def select(frames, cam, T0, sel_far=0.12, sel_near=0.04, zmin=0.08, max_pts=None, seed=0):
    """Robot pixels: near the URDF model under T0 (sel_far) AND (moved between poses OR within
    sel_near), above the table (base z > zmin). -> data [(Popt, MP, MN, tree)], npts, raw0, names"""
    deps = [f[3] for f in frames]
    bg = np.nanmax(np.stack([np.where(d > 0, d, np.nan) for d in deps]), 0)
    data, npts, raw0, names = [], [], None, []
    rng = np.random.default_rng(seed)
    for p, meta, links, D in frames:
        K = np.array(meta[cam]['K']).reshape(3, 3)
        Popt, v, u = cam_pts(D, K, D.shape[1] / meta[cam]['w'])
        if raw0 is None:
            raw0 = Popt
        moved = (bg[v, u] - D[v, u]) > 0.02
        MP, MN = model(links)
        tree = cKDTree(MP)
        Pb = Popt @ T0[:3, :3].T + T0[:3, 3]
        dist, _ = tree.query(Pb)
        sel = (dist < sel_far) & (moved | (dist < sel_near)) & (Pb[:, 2] > zmin)
        P = Popt[sel]
        if max_pts and len(P) > max_pts:
            P = P[rng.choice(len(P), max_pts, replace=False)]
        data.append((P, MP, MN, tree))
        npts.append(int(sel.sum()))
        names.append(p)
    return data, npts, raw0, names


def fit(frames, cam, T0, min_pts=800, min_poses=4, loo=True, table_z=0.0, sel=None, max_pts=None, fit_scale=False):
    """Fit one camera. -> dict, with 'fail' when too few poses see the arm."""
    data, npts, raw0, names = select(frames, cam, T0, max_pts=max_pts, **(sel or {}))
    usable = [i for i, n in enumerate(npts) if n >= min_pts]
    res = {'npts': dict(zip(names, npts)), 'usable': [names[i] for i in usable]}
    data = [data[i] for i in usable]
    names = [names[i] for i in usable]
    if len(data) < min_poses:
        res['fail'] = f'only {len(data)} usable poses'
        return res
    res['r0'] = resid(T0, data)
    if fit_scale:  # 7 DOF: pose + depth scale on top of the applied one
        T = icp(T0, data)  # 6 DOF first (robust basin), then release the scale
        T, sc = icp7(T, data)
        res['scale'] = sc
        data = [(sc * P, MP, MN, tr) for P, MP, MN, tr in data]
        raw0 = sc * raw0
    else:
        T = icp(T0, data)
    res['T'] = T
    res['r1'] = resid(T, data)
    res['corr'] = dT(T0, T)
    if loo:
        lo, spread = [], []
        for k in range(len(data)):
            Tk = icp(T, [d for i, d in enumerate(data) if i != k])
            lo.append(resid(Tk, [data[k]])[0])
            spread.append(dT(T, Tk))
        res['loo'] = dict(zip(names, lo))
        res['loo_med'] = float(np.median(lo))
        res['spread'] = (max(s[0] for s in spread), max(s[1] for s in spread))
    res['table'] = table(T, raw0, table_z)
    return res
