"""Graft the vision tower from a trained PyTorch checkpoint onto the base model.

Used to test whether the vision encoder alone captures what was learned during
fine-tuning, without re-training. Simulates JAX's vision-only freeze.

Usage (inside train container):
    GRAFT_ARGS="--base /checkpoints/pi05_libero_pytorch/model.safetensors \
        --trained /checkpoints/pi05_libero_panoptic_depth_compat/pi05_pt_panoptic_depth_v5/4000/model.safetensors \
        --output /checkpoints/pi05_libero_panoptic_depth_compat/pi05_pt_panoptic_depth_v5/4000_grafted" \
    podman compose -f scripts/podman/train-compose.yml run --rm -e GRAFT_ARGS train bash -c \
        "uv run python scripts/graft_vision_tower.py $GRAFT_ARGS"
"""

from __future__ import annotations

import pathlib
import shutil

import safetensors.torch
import torch
import tyro


def main(
    base: str,
    trained: str,
    output: str,
    vision_prefix: str = "paligemma_with_expert.paligemma.model.vision_tower.",
) -> None:
    """Graft vision tower weights from `trained` into `base`, write to `output/model.safetensors`.

    Args:
        base: path to base model.safetensors (e.g. converted pi05_libero).
        trained: path to fine-tuned model.safetensors (e.g. full-FT checkpoint EMA file).
        output: directory to write the grafted model.safetensors and copied assets.
        vision_prefix: named_parameters prefix for the SigLIP vision tower.
    """
    print(f"Loading base: {base}")
    base_sd = safetensors.torch.load_file(base)
    print(f"Loading trained: {trained}")
    trained_sd = safetensors.torch.load_file(trained)

    vision_keys = [k for k in trained_sd if k.startswith(vision_prefix)]
    non_vision_keys_trained = [k for k in trained_sd if not k.startswith(vision_prefix)]

    print(f"Vision tower keys:     {len(vision_keys)}")
    print(f"Non-vision keys (trained, discarded): {len(non_vision_keys_trained)}")

    grafted = dict(base_sd)
    for k in vision_keys:
        if k not in base_sd:
            print(f"  WARNING: {k!r} in trained but not in base — skipping")
            continue
        grafted[k] = trained_sd[k]

    out_dir = pathlib.Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model.safetensors"
    print(f"Saving grafted model → {out_path}")
    safetensors.torch.save_file(grafted, out_path)

    # Copy assets (norm_stats) from the trained checkpoint dir so serve_policy finds them.
    trained_dir = pathlib.Path(trained).parent
    assets_src = trained_dir / "assets"
    if assets_src.exists():
        assets_dst = out_dir / "assets"
        if assets_dst.exists():
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)
        print(f"Copied assets: {assets_src} → {assets_dst}")

    # Copy metadata.pt if present (LoRA config etc.)
    meta_src = trained_dir / "metadata.pt"
    if meta_src.exists():
        shutil.copy2(meta_src, out_dir / "metadata.pt")

    print("Done.")
    print(f"\nEval command:")
    print(f'  SERVER_ARGS="--env LIBERO policy:checkpoint \\')
    print(f'      --policy.config pi05_libero \\')
    print(f'      --policy.dir {output} \\')
    print(f'      --policy.repo-id local/libero_panoptic_depth" \\')
    print(f'  CLIENT_ARGS="--use-segmentation --seg-type instance --task-suite-name libero_spatial" \\')
    print(f'  podman compose -f scripts/podman/libero-compose.yml up')


if __name__ == "__main__":
    tyro.cli(main)
