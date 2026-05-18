"""Convert LIBERO .hdf5 demos into a LeRobot dataset with panoptic seg + depth.

Replays each recorded demo through the LIBERO sim with both instance and class
segmentation enabled, and stores raw panoptic segmentation and uint16 depth
arrays (no color encoding). Features per frame:

    agent_seg / wrist_seg  (H, W, 2) uint8  — ch0=class ID, ch1=instance ID
    agent_depth / wrist_depth  (H, W, 1) uint16  — depth * 65535

Use the `pi05_libero_panoptic_depth_compat` training config to load this
dataset and reconstruct the legacy encode_seg_depth_to_rgb encoding on the fly,
so existing checkpoints see byte-identical inputs.

Usage (inside the libero podman runtime):

    python examples/libero/convert_libero_seg_to_lerobot.py \\
        --hdf5-dir /libero_hdf5 \\
        --repo-id local/libero_panoptic_depth \\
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
import lerobot.common.datasets.lerobot_dataset as _lerobot_dataset_module
from lerobot.common.datasets.compute_stats import get_feature_stats
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.utils.utils import postprocess_model_xml
import numpy as np
import segmentation as _seg
import tqdm
import tyro


def _compute_episode_stats_scalar(
    episode_data: dict, features: dict
) -> dict:
    """Replacement for LeRobot's compute_episode_stats that avoids per-pixel stats.

    LeRobot's default reducer applies axis=0 to (T, H, W, C) arrays, producing
    (H, W, C) stats per episode — ~12 MB/episode for our seg+depth fields and
    ~51 GB total for episodes_stats.jsonl. We only need accurate stats for
    low-dim features (state, actions); image-like fields get scalar stubs.
    """
    ep_stats = {}
    for key, data in episode_data.items():
        if features[key]["dtype"] == "string":
            continue
        if features[key]["dtype"] in ("image", "video") or (
            isinstance(data, np.ndarray) and data.ndim > 2
        ):
            ep_stats[key] = {
                "min": np.array([0.0]),
                "max": np.array([0.0]),
                "mean": np.array([0.0]),
                "std": np.array([0.0]),
                "count": np.array([len(data)]),
            }
        else:
            ep_stats[key] = get_feature_stats(data, axis=0, keepdims=(data.ndim == 1))
    return ep_stats


_lerobot_dataset_module.compute_episode_stats = _compute_episode_stats_scalar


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
    repo_id: str = "local/libero_panoptic_depth"
    render_size: int = 256  # MuJoCo render size; matches LIBERO demos.
    resize_size: int = 224  # Final stored resolution; matches the model input.
    fps: int = 10
    overwrite: bool = False  # If True, delete any existing dataset at repo_id.
    resume: bool = False  # If True, skip already-persisted episodes and continue.
    divergence_warn: float = 0.05  # Warn if state replay diverges by this much.
    max_demos_per_task: int | None = None  # Cap demos per .hdf5 (None = all).
    num_shards: int = 1  # Total parallel shards; repo becomes {repo_id}_shardN when >1.
    shard_index: int = 0  # This shard's 0-based index.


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


def _drop_in_memory_accumulators(dataset: LeRobotDataset) -> None:
    """Drop in-memory copies of episode data that LeRobot keeps but we don't need.

    LeRobot's `_save_episode_table` concatenates each episode into `hf_dataset`
    (~85 MB/episode for our 224x224 image features), and `meta.save_episode`
    keeps per-episode stats in `meta.episodes_stats` (~12.5 MB/episode for
    per-pixel arrays). Both are already persisted to disk; the running
    aggregate `meta.stats` is the only thing we actually need across episodes.
    """
    dataset.hf_dataset = dataset.create_hf_dataset()
    dataset.meta.episodes_stats.clear()


def _replay_demo(
    env: OffScreenRenderEnv,
    demo_grp: h5py.Group,
    *,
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
            agent_depth = obs["agentview_depth"]
            wrist_depth = obs["robot0_eye_in_hand_depth"]
            dataset.add_frame(
                {
                    "agent_seg": _seg.encode_panoptic(
                        obs["agentview_segmentation_class"],
                        obs["agentview_segmentation_instance"],
                        resize_to=resize_size,
                    ),
                    "wrist_seg": _seg.encode_panoptic(
                        obs["robot0_eye_in_hand_segmentation_class"],
                        obs["robot0_eye_in_hand_segmentation_instance"],
                        resize_to=resize_size,
                    ),
                    "agent_depth": _seg.encode_depth_u16(agent_depth, resize_to=resize_size),
                    "wrist_depth": _seg.encode_depth_u16(wrist_depth, resize_to=resize_size),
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


def _reopen_for_append(repo_id: str, fps: int) -> LeRobotDataset:
    """Reconstruct a writable LeRobotDataset from an existing partial write.

    Mirrors LeRobotDataset.create() but loads metadata from disk instead of
    creating a fresh directory (which would fail with exist_ok=False).
    """
    from lerobot.common.datasets.video_utils import get_safe_default_codec

    meta = LeRobotDatasetMetadata(repo_id)
    obj = LeRobotDataset.__new__(LeRobotDataset)
    obj.meta = meta
    obj.repo_id = meta.repo_id
    obj.root = meta.root
    obj.revision = None
    obj.tolerance_s = 1e-4
    obj.image_writer = None
    obj.episode_buffer = obj.create_episode_buffer()
    obj.episodes = None
    obj.hf_dataset = obj.create_hf_dataset()
    obj.image_transforms = None
    obj.delta_timestamps = None
    obj.delta_indices = None
    obj.episode_data_index = None
    obj.video_backend = get_safe_default_codec()
    return obj


def _count_demos(hdf5_path: pathlib.Path, max_demos: int | None) -> int:
    with h5py.File(hdf5_path, "r") as f:
        n = len(f["data"].keys())
    return min(n, max_demos) if max_demos is not None else n


def _convert_hdf5(
    hdf5_path: pathlib.Path,
    *,
    args: Args,
    dataset: LeRobotDataset,
    skip_demos: int = 0,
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
            camera_segmentations=["instance", "class"],
            camera_depths=True,
        )
        try:
            env.reset()

            demo_keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            if args.max_demos_per_task is not None:
                demo_keys = demo_keys[: args.max_demos_per_task]
            demo_keys = demo_keys[skip_demos:]

            num_demos = 0
            num_frames = 0
            for demo_key in tqdm.tqdm(demo_keys, desc=hdf5_path.name, leave=False):
                wrote = _replay_demo(
                    env,
                    f["data"][demo_key],
                    resize_size=args.resize_size,
                    divergence_warn=args.divergence_warn,
                    task_str=task_str,
                    dataset=dataset,
                )
                if wrote > 0:
                    dataset.save_episode()
                    _drop_in_memory_accumulators(dataset)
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

    if args.num_shards > 1:
        hdf5_paths = hdf5_paths[args.shard_index :: args.num_shards]
        repo_id = f"{args.repo_id}_shard{args.shard_index}"
        logging.info(f"Shard {args.shard_index}/{args.num_shards}: {len(hdf5_paths)} files → {repo_id}")
    else:
        repo_id = args.repo_id

    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        if args.resume:
            pass  # handled below
        elif not args.overwrite:
            raise FileExistsError(
                f"{output_path} exists. Pass --overwrite to replace it or --resume to continue."
            )
        else:
            shutil.rmtree(output_path)

    H = W = args.resize_size
    if args.resume and output_path.exists():
        dataset = _reopen_for_append(repo_id, args.fps)
        # load_metadata pulls all existing episodes_stats into RAM (~12.5 MB
        # per episode). meta.stats is already the aggregate, so drop the rest.
        _drop_in_memory_accumulators(dataset)
        episodes_done = dataset.meta.total_episodes
        logging.info(f"Resuming: {episodes_done} episodes already persisted, skipping first {episodes_done} demos")
    else:
        episodes_done = 0
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            robot_type="panda",
            fps=args.fps,
            features={
                "agent_seg": {"dtype": "uint8", "shape": (H, W, 2), "names": ["height", "width", "channel"]},
                "wrist_seg": {"dtype": "uint8", "shape": (H, W, 2), "names": ["height", "width", "channel"]},
                "agent_depth": {"dtype": "uint16", "shape": (H, W, 1), "names": ["height", "width", "channel"]},
                "wrist_depth": {"dtype": "uint16", "shape": (H, W, 1), "names": ["height", "width", "channel"]},
                "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
                "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
            },
        )

    # Skip demos already persisted when resuming.
    skipped_globally = 0
    total_demos = 0
    total_frames = 0
    for hdf5_path in hdf5_paths:
        n_in_file = _count_demos(hdf5_path, args.max_demos_per_task)
        file_skip = max(0, min(episodes_done - skipped_globally, n_in_file))
        skipped_globally += file_skip
        if file_skip == n_in_file:
            logging.info(f"Skipping {hdf5_path.name} ({n_in_file} demos already done)")
            continue
        if file_skip:
            logging.info(f"Partial skip in {hdf5_path.name}: skipping first {file_skip} demos")
        logging.info(f"Replaying {hdf5_path}")
        try:
            d, fr = _convert_hdf5(hdf5_path, args=args, dataset=dataset, skip_demos=file_skip)
        except Exception as e:
            logging.error(f"Failed on {hdf5_path}: {e}")
            continue
        total_demos += d
        total_frames += fr
        logging.info(f"  +{d} demos, +{fr} frames (running totals: {total_demos} demos, {total_frames} frames)")

    logging.info(f"Done. Wrote {total_demos} demos / {total_frames} frames to {output_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
