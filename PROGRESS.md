# Progress since 467c1ab

Branch: `exp/seg-panoptic-mimic-rgb`

---

## 1. Segmentation pipeline (987ec68)

Initial integration of LIBERO segmentation as a policy input modality.

**New files**
- `examples/libero/segmentation.py` — shared encoding utilities used by both the converter and eval runtime:
  - `build_palette()` — deterministic per-instance RGB LUT from LIBERO env; optionally paints robot meshes neutral gray
  - `encode_seg_to_rgb()` — uint8 palette lookup with optional NEAREST resize (preserves IDs)
  - `encode_seg_depth_to_rgb()` — packs instance ID (R+G) and normalized depth (B) into a 3-channel pseudo-RGB image
- `examples/libero/convert_libero_seg_to_lerobot.py` — offline converter: replays raw `.hdf5` LIBERO demos through the sim with seg+depth sensors and writes a LeRobot dataset
- `examples/libero/Dockerfile.convert` — separate Docker image for the converter (MuJoCo + LeRobot; no JAX)

**Modified**
- `examples/libero/main.py` — `--use-segmentation` flag; applies `encode_seg_to_rgb` to wrist/agent cameras at eval time
- `examples/libero/README.md` — end-to-end panoptic pipeline instructions

---

## 2. Train/eval containerisation (7121d33, 6aff30b)

Wired the full pipeline into podman compose so each stage runs in the right image.

**Modified**
- `scripts/podman/train-compose.yml` — added `train`, `convert`, and `merge` services; GPU passthrough; mounts for HF cache, checkpoint dir, HDF5 dir
- `scripts/podman/libero-compose.yml` — `server` + `runtime` services for eval
- `Containerfile` / `examples/libero/Dockerfile` — dependency fixes for JAX + LeRobot co-existence
- `scripts/serve_policy.py` — `--env LIBERO` flag wires `LIBEROInputs` repack transform
- `scripts/compute_norm_stats.py` — accept config name on CLI; write stats to correct asset path
- `src/openpi/shared/normalize.py` — minor fix for stat loading
- `src/openpi/training/config.py` — `pi05_libero_vision_only`, `pi05_libero_vision_depth` training configs

---

## 3. Panoptic seg + uint16 depth storage (f5f658f, 4dfbdf0)

Switched from pre-encoded pseudo-RGB to raw panoptic IDs + uint16 depth in the dataset, enabling flexible re-encoding at training time.

**`examples/libero/segmentation.py` additions**
- `encode_panoptic()` — stores raw (class_id << 8 | instance_id) as uint16
- `encode_depth_u16()` — stores raw depth as uint16 (mm resolution)
- `panoptic_depth_to_old_rgb()` — reconstructs the legacy encode_seg_depth_to_rgb encoding on the fly
- `visualize_seg_depth()` — plasma-colormap depth with 50% opacity golden-angle instance overlay (used for eval videos)

**`src/openpi/training/config.py` additions**
- `LiberoPanopticDepthToRGB` repack transform — called at train and eval time to reconstruct legacy encoding from stored raw data
- `pi05_libero_panoptic_depth_compat` training config — loads `pi05_libero` base weights, reads `local/libero_panoptic_depth` dataset

**`src/openpi/policies/libero_policy.py`**
- `LIBEROInputs` extended to handle both RGB and seg+depth modalities

---

## 4. Parallel dataset conversion + shard merge (a923981)

Enables N-worker parallel conversion with per-GPU shards.

**`examples/libero/convert_libero_seg_to_lerobot.py`**
- `--num-shards` / `--shard-index` flags to partition demos across workers
- Each shard writes to a separate repo-id (`local/libero_panoptic_depth_shardK`)

**New file: `examples/libero/merge_lerobot_shards.py`**
- Renumbers episode/frame/task indices globally; merges parquet files and metadata from all shards into a single dataset

**`scripts/podman/train-compose.yml`** — `merge` service

---

## 5. Memory and performance fixes (995490b, 43d65e2)

### Converter memory leak (995490b)
LeRobot's `save_episode` kept two unbounded in-memory copies of persisted data — `hf_dataset` (≈85 MB/episode via `concatenate_datasets`) and `meta.episodes_stats` (≈12.5 MB/episode of per-pixel image stats). At ~6.5k episodes this would have consumed >600 GB and was OOM-killed around episode 998. Fixed by monkey-patching `compute_episode_stats` to write scalar stubs (0.6 KB/episode) instead of per-pixel arrays (12 MB/episode).

### Data loading performance (43d65e2)
**`src/openpi/training/data_loader.py`**
- `FastLeRobotDataset` — reads frames via direct pyarrow parquet reads with a buffer trick (0.001 ms/sample hot-cache vs 267 ms via HF datasets nested-list path)
- `EpisodeBatchSampler` — episode-sequential sampling for cache locality; batches never cross episode boundaries

**New file: `src/openpi/training/_lerobot_compat.py`**
- Patches `load_episodes_stats` to return `{}` (prevents 750 GB OOM from parsing a 51 GB `episodes_stats.jsonl`)
- Patches `get_safe_version` to read `meta/info.json` locally instead of querying the HuggingFace Hub (which fails 401 for `local/…` repo IDs)

**`scripts/compute_norm_stats.py`**
- Reads state+actions directly from parquets, bypassing HF datasets Arrow cache generation (>24 h → seconds)

**Other fixes**
- `Tensor.astype` → `.to()` and int32 dtype errors in `_panoptic_depth_to_old_rgb`
- `merge_lerobot_shards.py`: stream stats as raw strings to avoid RAM blowup; handle missing `episodes_stats.jsonl` gracefully

---

## 6. PyTorch LoRA fine-tuning (4fa76a7)

Parameter-efficient fine-tuning for memory-constrained GPUs. Frozen base parameters consume no gradient buffers or AdamW moments.

**New file: `src/openpi/models_pytorch/lora.py`**
- `LoraConfig` — `enabled`, `rank`, `alpha`, `dropout`, `components` (`vision`/`language`/`action`/`projector`), `target_modules`
- `LoRALinear` — drop-in `nn.Linear` wrapper; `lora_B` zero-init (delta starts at zero); `lora_A` Kaiming uniform; `.weight`/`.bias` properties proxy to `base_layer` for existing dtype-check code
- `apply_lora(model, cfg)` — injects adapters into selected components; must be called after base weights are loaded so safetensors keys match plain `nn.Linear`
- `freeze_non_lora_params(model)` — sets `requires_grad=False` on all non-adapter params

**New file: `src/openpi/models_pytorch/lora_test.py`** — 13 unit tests covering zero-init delta, output shape, weight/bias proxy, component isolation, projector wrapping, invalid component error, freeze correctness, optimizer state isolation, SDPA vs eager numerics

**`src/openpi/models_pytorch/gemma_pytorch.py`**
- Replaced `eager_attention_forward` with `F.scaled_dot_product_attention` — avoids materializing the full (B, H, S, S) softmax matrix
- `repeat_kv` for GQA (8 query heads, 1 KV head) before SDPA
- Cast `attn_mask` to query dtype to fix bfloat16 mismatch

**`scripts/train_pytorch.py`**
- New order: construct model → gradient checkpointing → **load base weights** → **apply_lora + freeze** → DDP → optimizer
- `trainable_params = [p for p in model.parameters() if p.requires_grad]` passed to AdamW, grad clip, and zero_grad loop
- `find_unused_parameters=not config.lora.enabled` (DDP skips frozen params automatically)
- Friendly `FileNotFoundError` with the convert command when the safetensors file is missing

**`src/openpi/models/model.py` — `load_pytorch`**
- Reads `metadata.pt` from the checkpoint directory and reconstructs `LoraConfig` automatically, so `--policy.config pi05_libero` works transparently with a LoRA checkpoint without extra eval flags

**`examples/convert_jax_model_to_pytorch.py`**
- Routes GCS paths through `maybe_download` (gsutil) before passing to the Orbax reader — bypasses the `commit_success.txt` marker and Application Default Credentials requirements

**`scripts/podman/train-compose.yml`** — `convert_checkpoint` service (mounts gcloud config for gsutil auth)

**`src/openpi/training/config.py`** — `LoraConfig` imported and `lora: LoraConfig` field added to `TrainConfig`

**`examples/libero/README.md`** — LoRA training section: convert JAX checkpoint → LoRA train command → component/target override examples
