"""Convert LIBERO .hdf5 demos into a LeRobot dataset of seg-encoded pseudo-RGB.

Replays each recorded demo through the LIBERO sim with `camera_segmentations="instance"`
enabled, applies the same colorize-then-resize pipeline that `examples/libero/main.py`
uses at eval, and writes (image, wrist_image, state, actions, task) tuples to a new
LeRobot dataset. The resulting dataset has the same schema as
`physical-intelligence/libero` so it drops into the existing `pi05_libero` config via
`--data.repo-id=...`.

Usage (inside the libero podman runtime):

    python examples/libero/convert_libero_seg_to_lerobot.py \\
        --hdf5-dir /libero_hdf5 \\
        --repo-id local/libero_seg \\
        --resize-size 224

The .hdf5 files are expected to be the raw LIBERO demonstrations (downloadable via
`libero/benchmark_scripts/download_libero_datasets.py`). Each .hdf5 carries one task
with multiple demos under `data/demo_*/`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import pathlib
import re
import shutil

import h5py
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.utils.utils import postprocess_model_xml
import numpy as np
import segmentation as _seg
import tqdm
import tyro


# Frames to drop at the start of each demo: LIBERO's force sensor needs a few
# steps to settle, mirroring `third_party/libero/scripts/create_dataset.py`.
_CAP_FRAMES = 5

# LIBERO assets live here in the submodule (absolute path at runtime).
_LIBERO_ASSETS = str(pathlib.Path(get_libero_path("assets")).resolve())


def _fix_libero_paths(xml_str: str) -> str:
    """Replace hardcoded LIBERO developer asset paths with the local submodule path.

    HDF5 model XMLs embed absolute paths from the original recording machine
    (e.g. /home/yifengz/…/chiliocosm/assets/…). We locate the 'assets/'
    component and rebase everything after it onto _LIBERO_ASSETS.
    Robosuite paths (containing "robosuite" in the prefix) are left unchanged
    so that postprocess_model_xml can handle them separately.
    """

    def _replace(m: re.Match) -> str:
        prefix = m.group(0)
        if "robosuite" in prefix:
            return prefix
        return _LIBERO_ASSETS + "/"

    return re.sub(r"[^\s\"']*?/assets/", _replace, xml_str)


@dataclasses.dataclass
class Args:
    hdf5_dir: pathlib.Path
    repo_id: str = "local/libero_seg"
    seg_type: str = "instance"  # "instance" or "class"
    neutralize_robot: bool = False
    render_size: int = 256  # MuJoCo render size; matches LIBERO demos.
    resize_size: int = 224  # Final stored resolution; matches the model input.
    fps: int = 10
    overwrite: bool = False  # If True, delete any existing dataset at repo_id.
    divergence_warn: float = 0.05  # Warn if state replay diverges by this much.
    max_demos_per_task: int | None = None  # Cap demos per .hdf5 (None = all).


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    # Same convention as examples/libero/main.py.
    quat = quat.copy()
    quat[3] = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((quat[:3] * 2.0 * math.acos(quat[3])) / den).astype(np.float32)


def _resolve_bddl(bddl_attr: str | bytes) -> pathlib.Path:
    """Map an .hdf5's stored BDDL path to the local LIBERO install."""
    raw = bddl_attr.decode() if isinstance(bddl_attr, bytes) else bddl_attr
    parts = raw.split("bddl_files/")
    if len(parts) < 2:
        raise ValueError(f"BDDL path missing 'bddl_files/' prefix: {raw}")
    return pathlib.Path(get_libero_path("bddl_files")) / parts[-1]


def _build_state(obs: dict) -> np.ndarray:
    """Construct the 8-dim state vector matching openvla / pi05 training data."""
    return np.concatenate(
        [
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            _quat2axisangle(np.asarray(obs["robot0_eef_quat"])),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
        ]
    ).astype(np.float32)


def _replay_demo(
    env: OffScreenRenderEnv,
    demo_grp: h5py.Group,
    *,
    palette: np.ndarray,
    seg_type: str,
    resize_size: int,
    divergence_warn: float,
    task_str: str,
    dataset: LeRobotDataset,
) -> int:
    """Replay one demo, push frames to dataset. Returns number of frames written."""
    model_xml = postprocess_model_xml(_fix_libero_paths(demo_grp.attrs["model_file"]), {})
    states = demo_grp["states"][()]
    actions = np.asarray(demo_grp["actions"][()], dtype=np.float32)

    env.reset()
    env.reset_from_xml_string(model_xml)
    env.env.sim.reset()
    env.env.sim.set_state_from_flattened(states[0])
    env.env.sim.forward()
    env._update_observables(force=True)
    obs = env.env._get_observations()

    written = 0
    for j, action in enumerate(actions):
        if j >= _CAP_FRAMES:
            agent_seg = obs[f"agentview_segmentation_{seg_type}"]
            wrist_seg = obs[f"robot0_eye_in_hand_segmentation_{seg_type}"]
            dataset.add_frame(
                {
                    "image": _seg.encode_seg_to_rgb(agent_seg, palette, resize_to=resize_size),
                    "wrist_image": _seg.encode_seg_to_rgb(wrist_seg, palette, resize_to=resize_size),
                    "state": _build_state(obs),
                    "actions": action,
                    "task": task_str,
                }
            )
            written += 1

        obs, _, _, _ = env.step(action.tolist())

        # Sanity check: replayed sim state should track recorded state.
        if j + 1 < len(states):
            err = float(np.linalg.norm(env.env.sim.get_state().flatten() - states[j + 1]))
            if err > divergence_warn:
                logging.warning(f"  state divergence at step {j}: {err:.4f}")

    return written


def _convert_hdf5(
    hdf5_path: pathlib.Path,
    *,
    args: Args,
    dataset: LeRobotDataset,
) -> tuple[int, int]:
    """Convert one .hdf5 → frames in dataset. Returns (num_demos, num_frames)."""
    with h5py.File(hdf5_path, "r") as f:
        problem_info = json.loads(f["data"].attrs["problem_info"])
        task_str = problem_info["language_instruction"]
        bddl_path = _resolve_bddl(f["data"].attrs["bddl_file_name"])
        if not bddl_path.exists():
            raise FileNotFoundError(f"BDDL file not found locally: {bddl_path}")

        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=args.render_size,
            camera_widths=args.render_size,
            camera_segmentations=args.seg_type,
        )
        try:
            # Build palette once from the first reset; instances_to_ids is BDDL-derived
            # and stable for this task.
            env.reset()
            palette = _seg.build_palette(env, args.neutralize_robot)

            demo_keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            if args.max_demos_per_task is not None:
                demo_keys = demo_keys[: args.max_demos_per_task]

            num_demos = 0
            num_frames = 0
            for demo_key in tqdm.tqdm(demo_keys, desc=hdf5_path.name, leave=False):
                wrote = _replay_demo(
                    env,
                    f["data"][demo_key],
                    palette=palette,
                    seg_type=args.seg_type,
                    resize_size=args.resize_size,
                    divergence_warn=args.divergence_warn,
                    task_str=task_str,
                    dataset=dataset,
                )
                if wrote > 0:
                    dataset.save_episode()
                    num_demos += 1
                    num_frames += wrote
        finally:
            env.close()

    return num_demos, num_frames


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    hdf5_paths = sorted(args.hdf5_dir.rglob("*.hdf5"))
    if not hdf5_paths:
        raise FileNotFoundError(f"No .hdf5 files found under {args.hdf5_dir}")
    logging.info(f"Found {len(hdf5_paths)} .hdf5 files under {args.hdf5_dir}")

    output_path = HF_LEROBOT_HOME / args.repo_id
    if output_path.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_path} exists. Pass --overwrite to replace it.")
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        robot_type="panda",
        fps=args.fps,
        features={
            "image": {
                "dtype": "image",
                "shape": (args.resize_size, args.resize_size, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (args.resize_size, args.resize_size, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    total_demos = 0
    total_frames = 0
    for hdf5_path in hdf5_paths:
        logging.info(f"Replaying {hdf5_path}")
        try:
            d, fr = _convert_hdf5(hdf5_path, args=args, dataset=dataset)
        except Exception as e:
            logging.error(f"Failed on {hdf5_path}: {e}")
            continue
        total_demos += d
        total_frames += fr
        logging.info(f"  +{d} demos, +{fr} frames (running totals: {total_demos} demos, {total_frames} frames)")

    logging.info(f"Done. Wrote {total_demos} demos / {total_frames} frames to {output_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
