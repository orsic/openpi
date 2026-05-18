"""Compute normalization statistics for a config.

This script is used to compute the normalization statistics for a given config. It
will compute the mean and standard deviation of the data in the dataset and save it
to the config assets directory.
"""

import json
from collections.abc import Iterator

import numpy as np
import pyarrow.parquet as pq
import tqdm

import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def create_torch_dataloader(
    data_config: _config.DataConfig,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[Iterator, int]:
    """Read state+actions directly from LeRobot parquets, bypassing transforms.

    LeRobot's load_dataset materialises the full nested-list Arrow cache for every
    column (including 224x224 seg/depth arrays), which takes >24h on this dataset.
    We only need state and actions — two fixed_size_list<float> columns that read in
    seconds. RunningStats.update reshapes to (-1, last_dim) so per-frame (B,7) and
    chunked (B,10,7) produce identical (7,) statistics.
    """
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    data_dir = HF_LEROBOT_HOME / data_config.repo_id / "data"
    parquet_files = sorted(data_dir.glob("chunk-*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")

    info = json.loads((HF_LEROBOT_HOME / data_config.repo_id / "meta" / "info.json").read_text())
    total_frames = info["total_frames"]
    if max_frames is not None:
        total_frames = min(total_frames, max_frames)
    num_batches = total_frames // batch_size

    def _iter() -> Iterator[dict]:
        frames_left = total_frames
        buf_state: list[np.ndarray] = []
        buf_actions: list[np.ndarray] = []
        buf_len = 0

        for path in parquet_files:
            if frames_left <= 0:
                break
            table = pq.read_table(path, columns=["state", "actions"])
            if frames_left < len(table):
                table = table.slice(0, frames_left)
            s = np.array(table.column("state").to_pylist(), dtype=np.float32)
            a = np.array(table.column("actions").to_pylist(), dtype=np.float32)
            buf_state.append(s)
            buf_actions.append(a)
            buf_len += len(s)
            frames_left -= len(s)

            while buf_len >= batch_size:
                all_s = np.concatenate(buf_state)
                all_a = np.concatenate(buf_actions)
                yield {"state": all_s[:batch_size], "actions": all_a[:batch_size]}
                remainder_s = all_s[batch_size:]
                remainder_a = all_a[batch_size:]
                buf_state = [remainder_s] if len(remainder_s) else []
                buf_actions = [remainder_a] if len(remainder_a) else []
                buf_len = len(remainder_s)

    return _iter(), num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        # NOTE: this length is currently hard-coded for DROID.
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def main(config: _config.TrainConfig, max_frames: int | None = None):
    data_config = config.data.create(config.assets_dirs, config.model)

    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, max_frames
        )
    else:
        data_loader, num_batches = create_torch_dataloader(
            data_config, config.batch_size, max_frames
        )

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}

    output_path = config.assets_dirs / data_config.repo_id
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    import sys

    # exp_name is required by TrainConfig but unused here; supply a default so the
    # user only needs to specify the config name and data overrides.
    if not any(a.startswith("--exp-name") for a in sys.argv[1:]):
        sys.argv.append("--exp-name=norm_stats")
    main(_config.cli())
