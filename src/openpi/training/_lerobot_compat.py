"""Patches LeRobot internals that OOM or hit the Hub for local datasets.

Two issues patched here:

1. load_episodes_stats parses meta/episodes_stats.jsonl entirely upfront. For
   seg+depth datasets each record stores per-pixel min/max/mean/std arrays
   (~12 MB/episode), turning a 51 GB file into ~750 GB of Python objects before
   any training step. openpi never reads meta.stats or meta.episodes_stats, so
   returning {} is safe.

2. get_safe_version unconditionally queries the HuggingFace Hub to resolve a
   repo version, even for local datasets (repo_ids like "local/..."). For local
   repos the Hub call fails with a 401. We short-circuit it by reading the
   codebase_version directly from meta/info.json when the dataset exists locally.
"""
import json

from lerobot.common.constants import HF_LEROBOT_HOME
import lerobot.common.datasets.lerobot_dataset as _ld_module

_orig_get_safe_version = _ld_module.get_safe_version


def _get_safe_version_local(repo_id: str, version: str | None) -> str:
    local_root = HF_LEROBOT_HOME / repo_id
    if local_root.is_dir():
        info = json.loads((local_root / "meta" / "info.json").read_text())
        return info["codebase_version"]
    return _orig_get_safe_version(repo_id, version)


_ld_module.get_safe_version = _get_safe_version_local
_ld_module.load_episodes_stats = lambda _root: {}
