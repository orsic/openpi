"""Shared utilities for encoding LIBERO segmentation masks as pseudo-RGB.

Used by both `examples/libero/main.py` (eval-time intervention) and
`examples/libero/convert_libero_seg_to_lerobot.py` (offline dataset
generation). Keeping the palette code in one place ensures the colors a
finetuned policy sees at training time match what it sees at eval time.
"""

from __future__ import annotations

import colorsys
import hashlib

import numpy as np
from openpi_client import image_tools
from PIL import Image

# Robot meshes the user may want to neutralize (paint a fixed gray) so the
# encoder doesn't latch onto the robot's own pixels. Names match the keys in
# `env.env.model.instances_to_ids` for the LIBERO Panda setup.
ROBOT_INSTANCE_NAMES = frozenset({"Panda0", "RethinkMount0", "PandaGripper0"})

_ROBOT_GRAY = (60, 60, 60)
_DEFAULT_GRAY = 128  # for unmapped IDs (incl. id 0 = background / pad)


def name_to_rgb(name: str) -> tuple[int, int, int]:
    """Map an instance name to a vivid, deterministic RGB triple via HSV.

    Stable across processes (uses MD5, not Python's salted `hash`).
    """
    h_byte = hashlib.md5(name.encode()).digest()[0]
    r, g, b = colorsys.hsv_to_rgb(h_byte / 255.0, 0.7, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


def build_palette(env, neutralize_robot: bool = False) -> np.ndarray:
    """Return a uint8[256, 3] LUT mapping seg pixel values to RGB.

    Index 0 (and any unused ID) is gray; index i+1 corresponds to the i-th key
    in `env.env.model.instances_to_ids`, matching the convention used by
    LIBERO's segmentation sensor (see `SegmentationRenderEnv.reset` in
    third_party/libero/.../env_wrapper.py).
    """
    palette = np.full((256, 3), _DEFAULT_GRAY, dtype=np.uint8)
    instance_names = list(env.env.model.instances_to_ids.keys())
    if len(instance_names) >= 255:
        raise RuntimeError(f"Too many instances for uint8 palette: {len(instance_names)}")
    for i, name in enumerate(instance_names):
        seg_id = i + 1
        if neutralize_robot and name in ROBOT_INSTANCE_NAMES:
            palette[seg_id] = _ROBOT_GRAY
        else:
            palette[seg_id] = name_to_rgb(name)
    return palette


def encode_seg_to_rgb(
    seg: np.ndarray,
    palette: np.ndarray,
    *,
    resize_to: int | None = None,
) -> np.ndarray:
    """Convert a raw seg mask (H, W, 1) int -> uint8 RGB (H, W, 3) via palette lookup.

    Always applies the same `[::-1, ::-1]` 180° flip the rest of the LIBERO
    pipeline uses, so all consumers see one orientation. Optionally
    NEAREST-resizes the mask before palette lookup; NEAREST preserves IDs
    (a BILINEAR resize on the integer mask would invent fractional IDs).
    Used by both eval and the training-data converter, so any change here
    moves both at once.
    """
    mask = np.ascontiguousarray(seg.squeeze(-1)[::-1, ::-1].astype(np.uint8))
    if resize_to is not None and mask.shape != (resize_to, resize_to):
        # resize_with_pad expects [..., H, W, C]; for a 2D mask it returns
        # shape (1, H', W'), so index [0] to drop the leading batch dim.
        mask = image_tools.resize_with_pad(mask, resize_to, resize_to, method=Image.NEAREST)[0]
    return palette[mask]
