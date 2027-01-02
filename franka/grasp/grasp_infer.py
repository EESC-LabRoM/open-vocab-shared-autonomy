#!/usr/bin/env python3
"""GraspGenX inference, run by grasp_node.py with the Python of the GraspGenX environment.

  python grasp_infer.py cloud.npy grasps.npy [--num 100] [--assets GRASPGENX/assets]

Reads an (N, 3) object cloud and writes (M, 17) float32 rows: the 4x4 hand pose, row-major, and the confidence.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

import graspgenx
from graspgenx import get_checkpoints_version_dir
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.utils.checkpoint_io import load_model_cfg

ap = argparse.ArgumentParser()
ap.add_argument('cloud')
ap.add_argument('out')
ap.add_argument('--num', type=int, default=100)
ap.add_argument('--assets', default=str(Path(graspgenx.__file__).resolve().parents[1] / 'assets'))
a = ap.parse_args()

pcd = torch.from_numpy(np.load(a.cloud).astype(np.float32)).cuda()
assert pcd.ndim == 2 and pcd.shape[1] == 3 and len(pcd) >= 50, f'bad cloud {tuple(pcd.shape)}'
ck = Path(get_checkpoints_version_dir())
cfg = load_model_cfg(str(ck / 'gen'), str(ck / 'dis'))
sampler = GraspGenXSampler(cfg, gripper_name='franka_panda',
                           assets_dir=a.assets)
t0 = time.time()
grasps, conf, _ = sampler.sample(pcd, num_grasps=a.num)
G = grasps.cpu().numpy().reshape(-1, 16)
C = conf.cpu().numpy().reshape(-1, 1)
out = np.concatenate([G, C], axis=1).astype(np.float32)
np.save(a.out, out)
print(f'grasps {out.shape} conf [{out[:, 16].min():.3f}, {out[:, 16].max():.3f}] in {time.time() - t0:.1f} s',
      flush=True)
