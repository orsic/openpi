"""Shared utilities for encoding LIBERO segmentation masks as pseudo-RGB.

Used by both `examples/libero/main.py` (eval-time intervention) and
`examples/libero/convert_libero_seg_to_lerobot.py` (offline dataset
generation). Keeping the palette code in one place ensures the colors a
finetuned policy sees at training time match what it sees at eval time.
"""

from __future__ import annotations

import colorsys
import hashlib

import matplotlib.cm
import matplotlib.colors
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


def encode_seg_depth_to_rgb(
    seg: np.ndarray,
    depth: np.ndarray,
    *,
    resize_to: int | None = None,
) -> np.ndarray:
    """Encode instance seg + depth into a 3-channel uint8 image.

    R = instance_id >> 8  (high byte)
    G = instance_id & 0xFF (low byte)
    B = depth normalized to [0, 255]

    This encoding is lossless for up to 65535 unique instance IDs and encodes
    depth without requiring a palette. Applies the same 180° flip as
    encode_seg_to_rgb for consistency across the pipeline.

    Args:
        seg: (H, W, 1) integer array of instance IDs.
        depth: (H, W, 1) float32 array in [0, 1] (MuJoCo convention).
        resize_to: if given, NEAREST-resize both channels to this square size.
    Returns:
        (H, W, 3) uint8 array.
    """
    # IDs are < 256 for all current LIBERO scenes (build_palette enforces this),
    # so uint8 resize is safe; we still split into two channels for future-proofing.
    ids = np.ascontiguousarray(seg.squeeze(-1)[::-1, ::-1].astype(np.uint8))
    b = np.ascontiguousarray(np.clip(depth.squeeze(-1)[::-1, ::-1] * 255, 0, 255).astype(np.uint8))

    if resize_to is not None and ids.shape != (resize_to, resize_to):
        ids = image_tools.resize_with_pad(ids, resize_to, resize_to, method=Image.NEAREST)[0]
        b = image_tools.resize_with_pad(b, resize_to, resize_to, method=Image.NEAREST)[0]

    ids16 = ids.astype(np.uint16)
    r = ((ids16 >> 8) & 0xFF).astype(np.uint8)
    g = (ids16 & 0xFF).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def encode_panoptic(
    seg_class: np.ndarray,
    seg_instance: np.ndarray,
    *,
    resize_to: int | None = None,
) -> np.ndarray:
    """Encode class + instance seg masks into a 2-channel uint8 array.

    Channel 0 = class ID, channel 1 = instance ID.
    Applies the standard 180° flip and optional NEAREST resize.

    Args:
        seg_class: (H, W, 1) integer class IDs.
        seg_instance: (H, W, 1) integer instance IDs.
        resize_to: if given, NEAREST-resize to this square size.
    Returns:
        (H, W, 2) uint8 array.
    """
    cls = np.ascontiguousarray(seg_class.squeeze(-1)[::-1, ::-1].astype(np.uint8))
    inst = np.ascontiguousarray(seg_instance.squeeze(-1)[::-1, ::-1].astype(np.uint8))
    if resize_to is not None and cls.shape != (resize_to, resize_to):
        cls = image_tools.resize_with_pad(cls, resize_to, resize_to, method=Image.NEAREST)[0]
        inst = image_tools.resize_with_pad(inst, resize_to, resize_to, method=Image.NEAREST)[0]
    return np.stack([cls, inst], axis=-1)


def encode_depth_u16(
    depth: np.ndarray,
    *,
    resize_to: int | None = None,
) -> np.ndarray:
    """Encode a float depth map to uint16 with range [0, 65535].

    Applies the standard 180° flip and optional NEAREST resize.

    Args:
        depth: (H, W, 1) float32 in [0, 1] (MuJoCo convention).
        resize_to: if given, NEAREST-resize to this square size.
    Returns:
        (H, W, 1) uint16 array.
    """
    d = np.ascontiguousarray(depth.squeeze(-1)[::-1, ::-1])
    if resize_to is not None and d.shape != (resize_to, resize_to):
        d = image_tools.resize_with_pad(d, resize_to, resize_to, method=Image.NEAREST)[0]
    return np.clip(d * 65535, 0, 65535).astype(np.uint16)[..., np.newaxis]


def visualize_seg_depth(
    seg_instance: np.ndarray,
    seg_class: np.ndarray,
    depth: np.ndarray,
    *,
    resize_to: int | None = None,
    depth_min: float | None = None,
    depth_max: float | None = None,
) -> np.ndarray:
    """Visualization image for video: plasma depth + 5% opacity instance overlay.

    Class ID determines the base hue (golden-angle spacing); instance ID adds a
    small hue offset. Background pixels (instance ID = 0) show plain plasma depth.

    Args:
        seg_instance: (H, W, 1) int, instance IDs from MuJoCo.
        seg_class: (H, W, 1) int, class IDs from MuJoCo.
        depth: (H, W, 1) float32 in [0, 1] (MuJoCo normalized depth buffer).
        resize_to: if given, NEAREST-resize to this square size.
        depth_min: lower bound for depth normalization. Defaults to per-frame min.
        depth_max: upper bound for depth normalization. Defaults to per-frame max.
    Returns:
        (H, W, 3) uint8 visualization image.
    """
    inst = np.ascontiguousarray(seg_instance.squeeze(-1)[::-1, ::-1].astype(np.uint8))
    cls = np.ascontiguousarray(seg_class.squeeze(-1)[::-1, ::-1].astype(np.uint8))
    d = np.ascontiguousarray(depth.squeeze(-1)[::-1, ::-1])

    if resize_to is not None and inst.shape != (resize_to, resize_to):
        inst = image_tools.resize_with_pad(inst, resize_to, resize_to, method=Image.NEAREST)[0]
        cls = image_tools.resize_with_pad(cls, resize_to, resize_to, method=Image.NEAREST)[0]
        d = image_tools.resize_with_pad(d, resize_to, resize_to, method=Image.NEAREST)[0]

    lo = d.min() if depth_min is None else depth_min
    hi = d.max() if depth_max is None else depth_max
    depth_f = np.clip((d - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    bg_f = matplotlib.cm.plasma(depth_f)[..., :3]

    mask = inst > 0
    h_inst = np.zeros_like(depth_f)
    h_inst[mask] = (
        cls[mask].astype(np.float64) * (137.508 / 360.0)
        + inst[mask].astype(np.float64) * (7.3 / 360.0)
    ) % 1.0

    seg_f = matplotlib.colors.hsv_to_rgb(np.stack([h_inst, np.where(mask, 0.9, 0.0), np.where(mask, 1.0, 0.0)], axis=-1))
    alpha = np.where(mask, 0.5, 0.0)[..., np.newaxis]
    out_f = seg_f * alpha + bg_f * (1.0 - alpha)
    return (np.clip(out_f, 0.0, 1.0) * 255).astype(np.uint8)


def panoptic_depth_to_old_rgb(
    seg_panoptic: np.ndarray,
    depth_u16: np.ndarray,
) -> np.ndarray:
    """Reconstruct the encode_seg_depth_to_rgb output from the new storage format.

    R = 0  (LIBERO instance IDs are < 256, so id >> 8 was always 0)
    G = instance_id  (channel 1 of seg_panoptic)
    B = depth_u16 // 257  (approximate inverse of floor(d_float * 255); ±1 error)

    Args:
        seg_panoptic: (H, W, 2) uint8, channel 0 = class, channel 1 = instance.
        depth_u16: (H, W, 1) uint16.
    Returns:
        (H, W, 3) uint8 array matching the old encoding.
    """
    r = np.zeros(seg_panoptic.shape[:2], dtype=np.uint8)
    g = seg_panoptic[..., 1]
    b = (depth_u16.squeeze(-1).astype(np.uint32) // 257).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)
