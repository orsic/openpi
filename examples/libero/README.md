# LIBERO Benchmark

This example runs the LIBERO benchmark: https://github.com/Lifelong-Robot-Learning/LIBERO

Note: When updating requirements.txt in this directory, there is an additional flag `--extra-index-url https://download.pytorch.org/whl/cu113` that must be added to the `uv pip compile` command.

This example requires git submodules to be initialized. Don't forget to run:

```bash
git submodule update --init --recursive
```

## With Docker (recommended)

```bash
# Grant access to the X11 server:
sudo xhost +local:docker

# To run with the default checkpoint and task suite:
SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build

# To run with glx for Mujoco instead (use this if you have egl errors):
MUJOCO_GL=glx SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build
```

You can customize the loaded checkpoint by providing additional `SERVER_ARGS` (see `scripts/serve_policy.py`), and the LIBERO task suite by providing additional `CLIENT_ARGS` (see `examples/libero/main.py`).
For example:

```bash
# To load a custom checkpoint (located in the top-level openpi/ directory):
export SERVER_ARGS="--env LIBERO policy:checkpoint --policy.config pi05_libero --policy.dir ./my_custom_checkpoint"

# To run the libero_10 task suite:
export CLIENT_ARGS="--args.task-suite-name libero_10"
```

## Without Docker (not recommended)

Terminal window 1:

```bash
# Create virtual environment
uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate
uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero

# Run the simulation
python examples/libero/main.py

# To run with glx for Mujoco instead (use this if you have egl errors):
MUJOCO_GL=glx python examples/libero/main.py
```

Terminal window 2:

```bash
# Run the server
uv run scripts/serve_policy.py --env LIBERO
```

## Finetuning with panoptic segmentation + depth inputs

This example fine-tunes the policy on **panoptic segmentation + depth** instead
of raw RGB. The dataset stores raw instance/class IDs and uint16 depth; the
training pipeline reconstructs the policy's image input on the fly. At eval
time `main.py --use-segmentation` applies the same encoding live from the sim.

All four steps run inside podman. Steps 1–3 use the `openpi_server` image (has
lerobot + JAX); step 4 uses the `libero` image (MuJoCo eval).

Prerequisites:

```bash
git submodule update --init third_party/libero
```

### 1. Generate dataset

Replays each raw LIBERO `.hdf5` demo through the sim with both instance and
class segmentation enabled, and writes `(agent_seg, wrist_seg, agent_depth,
wrist_depth, state, actions, task)` tuples to a LeRobot dataset. Output lands
at `~/.cache/huggingface/lerobot/local/libero_panoptic_depth`.

You need the raw LIBERO `.hdf5` demos (downloadable via
`third_party/libero/benchmark_scripts/download_libero_datasets.py`) mounted or
symlinked at `/libero_hdf5`.

**Single process:**

```bash
CONVERT_ARGS="--hdf5-dir /libero_hdf5 --repo-id local/libero_panoptic_depth --resize-size 224" \
podman compose -f scripts/podman/train-compose.yml run --rm convert
```

**Parallel (sharded) conversion** — run N workers simultaneously, each on a
separate GPU or terminal. Each shard writes to `local/libero_panoptic_depth_shardK`:

```bash
NUM_SHARDS=4
for i in $(seq 0 $((NUM_SHARDS - 1))); do
  MEM=4g \
  CONVERT_ARGS="--hdf5-dir /libero_hdf5 --repo-id local/libero_panoptic_depth \
    --resize-size 224 --num-shards $NUM_SHARDS --shard-index $i" \
  podman compose -f scripts/podman/train-compose.yml run -T --rm convert &
done
wait
```

After all shards finish, merge them into a single dataset (step 1b below).

### 1b. Merge shards

Renumbers episode/frame/task indices globally and writes the unified dataset
to `~/.cache/huggingface/lerobot/local/libero_panoptic_depth`.

Build the base image first if it isn't already present:

```bash
podman compose -f scripts/podman/train-compose.yml build train
```

Then merge:

```bash
MERGE_ARGS="--base-repo-id local/libero_panoptic_depth --num-shards 4 --overwrite" \
podman compose -f scripts/podman/train-compose.yml run --rm merge
```

`--overwrite` is required when the output directory already exists (e.g. on a
re-run). Omit it to get an error instead of silently clobbering an existing
dataset.

### 2. Compute normalization statistics

Computes per-key mean/std stats for state and action normalization from the
new dataset. Stats are saved to `~/.cache/openpi/local/libero_panoptic_depth/`.

```bash
OPENPI_DATA_HOME="$HOME/.cache/openpi" \
TRAIN_SCRIPT=scripts/compute_norm_stats.py \
TRAIN_ARGS="pi05_libero_panoptic_depth_compat" \
podman compose -f scripts/podman/train-compose.yml run --rm train
```

### 3. Train

Loads `pi05_libero` weights and fine-tunes on the panoptic depth dataset. The
`pi05_libero_panoptic_depth_compat` config reconstructs the legacy
seg+depth RGB encoding on the fly, so the model sees the same image format at
training and eval. The compose file sets `shm_size: 2g` for NCCL.

```bash
WANDB_API_KEY=$(cat ~/.config/wandb/api.key) \
TRAIN_SCRIPT=scripts/train.py \
OPENPI_DATA_HOME="$HOME/.cache/openpi" \
TRAIN_ARGS="pi05_libero_panoptic_depth_compat \
    --exp-name=pi05_libero_panoptic_depth_compat \
    --overwrite \
    --num-train-steps=4000" \
podman compose -f scripts/podman/train-compose.yml run --rm train
```

Checkpoints are written to `./checkpoints/pi05_libero_panoptic_depth_compat/`.

**Alternative: LoRA fine-tuning (PyTorch, recommended for memory-constrained GPUs)**

Uses the PyTorch trainer with LoRA adapters. By default only the SigLIP vision
tower Q/K/V projections are adapted — appropriate when adapting a checkpoint
trained on RGB to a new visual modality. All other parameters are frozen and
consume no gradient or optimizer-moment memory.

The PyTorch trainer requires a `model.safetensors` file. Convert the public
`pi05_libero` JAX checkpoint once before training. The conversion downloads via
`gsutil`, so regular `gcloud auth login` credentials are sufficient (no ADC
required). If gsutil is not yet authenticated run `gcloud auth login` on the host first.

```bash
CONVERT_CHECKPOINT_ARGS="--checkpoint_dir gs://openpi-assets/checkpoints/pi05_libero \
    --config_name pi05_libero \
    --output_path /checkpoints/pi05_libero_pytorch" \
podman compose -f scripts/podman/train-compose.yml run --rm convert_checkpoint
```

Output lands at `${CHECKPOINT_BASE_DIR:-~/saves/openpi}/pi05_libero_pytorch/model.safetensors`
on the host. Then launch LoRA training from the converted base:

```bash
WANDB_API_KEY=$(cat ~/.config/wandb/api.key) \
TRAIN_SCRIPT=scripts/train_pytorch.py \
OPENPI_DATA_HOME="$HOME/.cache/openpi" \
TRAIN_ARGS="pi05_libero_panoptic_depth_compat \
    --exp-name=pi05_libero_panoptic_depth_compat_lora \
    --pytorch-weight-path=/checkpoints/pi05_libero_pytorch \
    --lora.enabled=True \
    --overwrite \
    --num-train-steps=4000" \
podman compose -f scripts/podman/train-compose.yml run --rm train
```

To tune a different subset of weights, override `--lora.components` and
`--lora.target_modules`:

```bash
# Adapt vision + multi-modal projector, attention Q/K/V/O:
--lora.components='["vision","projector"]' --lora.target_modules='["q_proj","k_proj","v_proj","o_proj"]'

# Adapt vision attention + MLP (SigLIP fc1/fc2):
--lora.components='["vision"]' --lora.target_modules='["q_proj","k_proj","v_proj","out_proj","fc1","fc2"]'

# Adapt all components (vision + language + action expert):
--lora.components='["vision","language","action"]'
```

Checkpoints are written to `./checkpoints/pi05_libero_panoptic_depth_compat/`.

### 4. Evaluate

Serve the trained checkpoint and run the eval client with `--use-segmentation`
so the rendered obs at eval match the encoding seen during training:

```bash
OPENPI_DATA_HOME="$HOME/.cache/openpi" \
SERVER_ARGS="--env LIBERO policy:checkpoint \
    --policy.config pi05_libero \
    --policy.dir /checkpoints/pi05_libero_panoptic_depth_compat/pi05_libero_panoptic_depth_compat/<step> \
    --policy.repo-id local/libero_panoptic_depth" \
CLIENT_ARGS="--use-segmentation --seg-type instance --task-suite-name libero_spatial" \
podman compose -f scripts/podman/libero-compose.yml up
```

Replace `<step>` with the checkpoint step to evaluate (e.g. `3999`).

## Results

If you want to reproduce the following numbers, you can evaluate the checkpoint at `gs://openpi-assets/checkpoints/pi05_libero/`. This
checkpoint was trained in openpi with the `pi05_libero` config.

| Model | Libero Spatial | Libero Object | Libero Goal | Libero 10 | Average |
|-------|---------------|---------------|-------------|-----------|---------|
| π0.5 @ 30k (finetuned) | 98.8 | 98.2 | 98.0 | 92.4 | 96.85
