"""Merge sharded LeRobot datasets into one.

Each shard is written by convert_libero_seg_to_lerobot.py with --num-shards N
--shard-index K, producing datasets named {base_repo_id}_shardK.

Episode/frame/task indices are renumbered globally; the Arrow schema of every
parquet file is preserved exactly (pyarrow round-trip, not pandas).

Usage:
    python examples/libero/merge_lerobot_shards.py \\
        --base-repo-id local/libero_panoptic_depth \\
        --num-shards 4 \\
        [--output-repo-id local/libero_panoptic_depth]
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
import re
import shutil
from typing import TextIO

import pyarrow as pa
import pyarrow.parquet as pq
import tyro
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

# Matches the top-level "episode_index": K field in an episodes_stats.jsonl
# line. We patch this without parsing the whole record (records can be MBs of
# nested per-pixel image stats — parsing them into Python lists blows up RAM
# by ~10x and OOMs the merge across many shards).
_EP_INDEX_RE = re.compile(r'"episode_index"\s*:\s*(-?\d+)')


@dataclasses.dataclass
class Args:
    base_repo_id: str
    num_shards: int
    output_repo_id: str | None = None  # defaults to base_repo_id
    overwrite: bool = False


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: pathlib.Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def _scan_stats_lines(path: pathlib.Path) -> dict[int, str]:
    """Map old episode_index → raw jsonl line. Keeps records as strings to
    avoid inflating 220MB-per-shard nested JSON into multi-GB Python lists.
    Returns {} if the file does not exist (e.g. after disk cleanup)."""
    if not path.exists():
        return {}
    by_old: dict[int, str] = {}
    with path.open() as f:
        for line in f:
            stripped = line.rstrip("\n")
            if not stripped.strip():
                continue
            m = _EP_INDEX_RE.search(stripped)
            if m is None:
                continue
            by_old[int(m.group(1))] = stripped
    return by_old


def _write_stats_line(out: TextIO, raw_line: str, new_episode_index: int) -> None:
    out.write(_EP_INDEX_RE.sub(f'"episode_index": {new_episode_index}', raw_line, count=1))
    out.write("\n")


def _copy_episode(
    src: pathlib.Path,
    dst: pathlib.Path,
    new_episode_index: int,
    frame_offset: int,
    task_remap: dict[int, int],
) -> int:
    """Copy one parquet file with updated indices. Returns number of frames."""
    table = pq.read_table(src)
    n = len(table)

    schema = table.schema
    table = table.set_column(
        schema.get_field_index("episode_index"),
        "episode_index",
        pa.array([new_episode_index] * n, type=pa.int64()),
    )
    table = table.set_column(
        schema.get_field_index("index"),
        "index",
        pa.array(range(frame_offset, frame_offset + n), type=pa.int64()),
    )
    old_task_ids = table.column("task_index").to_pylist()
    table = table.set_column(
        schema.get_field_index("task_index"),
        "task_index",
        pa.array([task_remap[t] for t in old_task_ids], type=pa.int64()),
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst)
    return n


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_repo_id = args.output_repo_id or args.base_repo_id
    out_root = HF_LEROBOT_HOME / output_repo_id

    if out_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_root} exists. Pass --overwrite to replace.")
        shutil.rmtree(out_root)
    (out_root / "meta").mkdir(parents=True)
    (out_root / "data").mkdir()

    shard_roots = [HF_LEROBOT_HOME / f"{args.base_repo_id}_shard{i}" for i in range(args.num_shards)]
    for r in shard_roots:
        if not r.exists():
            raise FileNotFoundError(f"Shard not found: {r}")

    # Build unified task list: task_str → new global task_index
    unified_tasks: dict[str, int] = {}
    shard_task_remaps: list[dict[int, int]] = []
    for r in shard_roots:
        remap: dict[int, int] = {}
        for entry in _read_jsonl(r / "meta/tasks.jsonl"):
            task_str = entry["task"]
            if task_str not in unified_tasks:
                unified_tasks[task_str] = len(unified_tasks)
            remap[entry["task_index"]] = unified_tasks[task_str]
        shard_task_remaps.append(remap)

    # Load info from any shard to get schema constants
    base_info = json.loads((shard_roots[0] / "meta/info.json").read_text())
    chunks_size: int = base_info["chunks_size"]

    global_ep = 0
    global_frame = 0
    merged_episodes: list[dict] = []

    stats_out_path = out_root / "meta/episodes_stats.jsonl"
    with stats_out_path.open("w") as stats_out:
        for shard_idx, (shard_root, task_remap) in enumerate(zip(shard_roots, shard_task_remaps)):
            shard_episodes = sorted(
                _read_jsonl(shard_root / "meta/episodes.jsonl"),
                key=lambda e: e["episode_index"],
            )
            stats_by_old_ep = _scan_stats_lines(shard_root / "meta/episodes_stats.jsonl")
            shard_info = json.loads((shard_root / "meta/info.json").read_text())
            ep_per_chunk: int = shard_info["chunks_size"]

            for ep in shard_episodes:
                old_ep_idx: int = ep["episode_index"]
                old_chunk = old_ep_idx // ep_per_chunk
                src = shard_root / "data" / f"chunk-{old_chunk:03d}" / f"episode_{old_ep_idx:06d}.parquet"

                new_chunk = global_ep // chunks_size
                dst = out_root / "data" / f"chunk-{new_chunk:03d}" / f"episode_{global_ep:06d}.parquet"

                n_frames = _copy_episode(src, dst, global_ep, global_frame, task_remap)

                merged_episodes.append({"episode_index": global_ep, "tasks": ep["tasks"], "length": ep["length"]})
                if old_ep_idx in stats_by_old_ep:
                    _write_stats_line(stats_out, stats_by_old_ep[old_ep_idx], global_ep)

                global_frame += n_frames
                global_ep += 1

            del stats_by_old_ep
            logging.info(f"Shard {shard_idx}: merged {len(shard_episodes)} episodes")

    # Write metadata
    _write_jsonl(out_root / "meta/episodes.jsonl", merged_episodes)
    _write_jsonl(
        out_root / "meta/tasks.jsonl",
        [{"task_index": idx, "task": task} for task, idx in unified_tasks.items()],
    )

    out_info = dict(base_info)
    out_info["total_episodes"] = global_ep
    out_info["total_frames"] = global_frame
    out_info["total_tasks"] = len(unified_tasks)
    out_info["total_chunks"] = (global_ep + chunks_size - 1) // chunks_size
    out_info["splits"] = {"train": f"0:{global_ep}"}
    (out_root / "meta/info.json").write_text(json.dumps(out_info, indent=2))

    logging.info(f"Done. Merged {global_ep} episodes / {global_frame} frames → {out_root}")


if __name__ == "__main__":
    main(tyro.cli(Args))
