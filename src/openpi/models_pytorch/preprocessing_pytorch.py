from collections.abc import Sequence
import logging

import torch
import torch.nn.functional as F  # noqa: N812

from openpi.shared import image_tools

logger = logging.getLogger("openpi")

# Constants moved from model.py
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)

IMAGE_RESOLUTION = (224, 224)


def _build_affine_grid(
    batch_size: int,
    height: int,
    width: int,
    theta: torch.Tensor,  # [B, 2, 3]
    device: torch.device,
) -> torch.Tensor:
    """Build a normalised sampling grid from per-sample affine matrices [B, 2, 3]."""
    return F.affine_grid(theta, (batch_size, 3, height, width), align_corners=False)


def preprocess_observation_pytorch(
    observation,
    *,
    train: bool = False,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
):
    """Preprocess observations for PyTorch training/inference.

    Augmentations are applied independently per sample in the batch (matching
    JAX's jax.vmap behaviour) so each image in a batch sees a different random
    crop, rotation, and colour jitter.
    """
    if not set(image_keys).issubset(observation.images):
        raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation.images)}")

    batch_shape = observation.state.shape[:-1]

    out_images = {}
    for key in image_keys:
        image = observation.images[key]

        # Handle both [B, C, H, W] and [B, H, W, C] formats
        is_channels_first = image.shape[1] == 3
        if is_channels_first:
            image = image.permute(0, 2, 3, 1)  # [B, C, H, W] → [B, H, W, C]

        if image.shape[1:3] != image_resolution:
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}")
            image = image_tools.resize_with_pad_torch(image, *image_resolution)

        if train:
            B = image.shape[0]
            height, width = image.shape[1], image.shape[2]
            device = image.device

            # [0, 1] range for augmentation
            image = image / 2.0 + 0.5

            if "wrist" not in key:
                # ── Per-sample crop + rotation via a single affine_grid call ──────
                # Crop: scale factor 1/0.95 (we crop 95% then resize back, i.e. the
                # affine scale is 1/0.95 ≈ 1.0526 in normalised coords, which corresponds
                # to a tighter crop).  Per-sample random offset in [-delta, delta].
                crop_scale = 1.0 / 0.95  # how much of the image is kept
                # Fractional offset range: (1 - 0.95) / 2 = 0.025 of the image size.
                # In normalised [-1, 1] coords, the max shift is (1 - crop_scale⁻¹).
                max_shift = 1.0 - 1.0 / crop_scale  # = 0.05
                shift_x = (torch.rand(B, device=device) * 2 - 1) * max_shift  # [B]
                shift_y = (torch.rand(B, device=device) * 2 - 1) * max_shift  # [B]

                # Rotation: per-sample angle in [-5, 5] degrees
                angle_deg = (torch.rand(B, device=device) * 10 - 5)  # [B]
                angle_rad = angle_deg * (torch.pi / 180.0)
                cos_a = torch.cos(angle_rad)  # [B]
                sin_a = torch.sin(angle_rad)  # [B]

                # Build per-sample 2×3 affine matrix:
                # [cos_a*s  -sin_a*s  tx]
                # [sin_a*s   cos_a*s  ty]
                # where s = 1/crop_scale (zoom out ≡ crop in source space)
                s = 1.0 / crop_scale
                theta = torch.stack([
                    torch.stack([cos_a * s, -sin_a * s, shift_x], dim=1),
                    torch.stack([sin_a * s,  cos_a * s, shift_y], dim=1),
                ], dim=1)  # [B, 2, 3]

                # Apply combined crop + rotation in one grid_sample
                grid = F.affine_grid(theta, (B, 3, height, width), align_corners=False)
                image = F.grid_sample(
                    image.permute(0, 3, 1, 2),  # [B, H, W, C] → [B, C, H, W]
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                ).permute(0, 2, 3, 1)  # [B, C, H, W] → [B, H, W, C]

            # ── Per-sample colour jitter ──────────────────────────────────────
            # All factor tensors are [B, 1, 1, 1] so they broadcast over H, W, C.

            # Brightness: factor in [0.7, 1.3]
            brightness_factor = 0.7 + torch.rand(B, 1, 1, 1, device=device) * 0.6
            image = image * brightness_factor

            # Contrast: factor in [0.6, 1.4] — match augmax luminance-weighted mean
            contrast_factor = 0.6 + torch.rand(B, 1, 1, 1, device=device) * 0.8
            lum_weights = torch.tensor([0.2989, 0.587, 0.114], device=device, dtype=image.dtype)
            mean_hw = image.mean(dim=[1, 2])  # [B, C]
            lum_mean = (mean_hw * lum_weights).sum(dim=-1).reshape(B, 1, 1, 1)
            image = (image - lum_mean) * contrast_factor + lum_mean

            # Saturation: factor in [0.5, 1.5] — match augmax luminance-weighted gray
            saturation_factor = 0.5 + torch.rand(B, 1, 1, 1, device=device) * 1.0
            gray = (0.2989 * image[..., 0:1] + 0.587 * image[..., 1:2] + 0.114 * image[..., 2:3])
            image = gray + (image - gray) * saturation_factor

            # Back to [-1, 1]
            image = image * 2.0 - 1.0

        # Convert back to [B, C, H, W] if it was originally channels-first
        if is_channels_first:
            image = image.permute(0, 3, 1, 2)

        out_images[key] = image

    # obtain mask
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            out_masks[key] = torch.ones(batch_shape, dtype=torch.bool, device=observation.state.device)
        else:
            out_masks[key] = observation.image_masks[key]

    class SimpleProcessedObservation:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    return SimpleProcessedObservation(
        images=out_images,
        image_masks=out_masks,
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=observation.token_ar_mask,
        token_loss_mask=observation.token_loss_mask,
    )
