#!/usr/bin/env python3
"""Pairs the SAM 2 mask with every depth frame for nvblox.

nvblox matches mask and depth by their header, and the mask arrives later and at a lower rate. This node republishes the
latest mask on each robot-free depth frame with the header of the depth. A mask older than --max-age is not used: the
frame gets no mask and nvblox skips it. After --release-after seconds without a mask the target counts as gone and the
masks are empty.
"""
import argparse
import time

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--depth', default='/franka_seg/depth')
ap.add_argument('--sam2', default='/zed1/segmentation_mask')
ap.add_argument('--out', default='/target_mask')
ap.add_argument('--max-age', type=float, default=1.5)
ap.add_argument('--release-after', type=float, default=10.0)
ap.add_argument('--dilate', type=int, default=12,
                help='grow the mask by N px so the rim of the object and the '
                     'flying pixels of the depth never enter the static map')
a = ap.parse_args()

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

q = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
               reliability=ReliabilityPolicy.RELIABLE)


class MaskHold:
    def __init__(self, max_age, release_after):
        self.max_age, self.release_after = max_age, release_after
        self.mask, self.t = None, None

    def update(self, mask, now):
        self.mask, self.t = mask, now

    def decide(self, shape, now):
        if self.mask is None:
            return 'empty', np.zeros(shape, np.uint8)
        age = now - self.t
        if age <= self.max_age:
            m = self.mask
            if m.shape != shape:
                m = cv2.resize(m, (shape[1], shape[0]),
                               interpolation=cv2.INTER_NEAREST)
            return 'mask', m
        if age <= self.release_after:
            return 'skip', None
        self.mask, self.t = None, None
        return 'empty', np.zeros(shape, np.uint8)


def grow(mask, px):
    """Dilate a mono8 mask by px pixels (elliptical); px <= 0 or empty: as is."""
    if px <= 0 or not mask.any():
        return mask
    k = 2 * px + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


class MaskSync(Node):
    def __init__(self):
        super().__init__('mask_sync')
        self.hold = MaskHold(a.max_age, a.release_after)
        self.n = dict(mask=0, empty=0, skip=0, sam2=0)
        self.pub = self.create_publisher(Image, a.out, q)
        self.create_subscription(Image, a.sam2, self.on_sam2, q)
        self.create_subscription(Image, a.depth, self.on_depth, q)
        self.create_timer(30.0, self.log)
        self.get_logger().info(f'{a.depth} + {a.sam2} -> {a.out} (dilate {a.dilate})')

    def on_sam2(self, m):
        if m.encoding != 'mono8':
            return
        g = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width]
        self.hold.update(g.copy(), time.monotonic())
        self.n['sam2'] += 1

    def on_depth(self, d):
        kind, mask = self.hold.decide((d.height, d.width), time.monotonic())
        self.n[kind] += 1
        if mask is None:
            return
        if kind == 'mask':
            mask = grow(mask, a.dilate)
        self.pub.publish(self._img(d, mask))

    @staticmethod
    def _img(d, mask):
        return Image(header=d.header, height=d.height, width=d.width,
                     encoding='mono8', step=d.width,
                     data=np.ascontiguousarray(mask).tobytes())

    def log(self):
        v = self.n
        age = '' if self.hold.t is None else f' (mask age {time.monotonic() - self.hold.t:.1f} s)'
        self.get_logger().info(
            f'sam2 {v["sam2"]}, published mask {v["mask"]} / empty {v["empty"]}, skipped {v["skip"]}{age}')


rclpy.init()
try:
    rclpy.spin(MaskSync())
except KeyboardInterrupt:
    pass
