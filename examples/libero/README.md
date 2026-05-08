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

## Finetuning with segmentation inputs

This example also supports a probe where the policy is finetuned on **colorized
segmentation masks** instead of raw RGB. Each MuJoCo instance gets a deterministic
RGB triple (MD5 hash of its name → HSV hue), so the SigLIP encoder still sees
"image-like" uint8 input but with all texture/lighting stripped.

All four steps run inside podman. Steps 1 and 2 use the `libero` runtime image
(MuJoCo); steps 3 and 4 use the `openpi_server` image (JAX/training).

### 1. Build a seg-encoded LeRobot dataset

The `convert` service needs the LIBERO submodule:
```bash
git submodule update --init third_party/libero
```

You need the raw LIBERO `.hdf5` demos (downloadable via
`third_party/libero/benchmark_scripts/download_libero_datasets.py`) under
`$HOME/datasets/libero` (override with `LIBERO_HDF5_DIR`). The compose file
mounts that directory at `/libero_hdf5` and the LeRobot cache at
`~/.cache/huggingface`.

```bash
export CONVERT_ARGS="--hdf5-dir /libero_hdf5 --repo-id local/libero_seg --resize-size 224"
podman compose -f scripts/podman/train-compose.yml run --rm convert
```

The script replays each demo through the sim with `camera_segmentations=instance`,
applies the same colorize + 180° flip + nearest-neighbor resize that
`main.py --use-segmentation` uses at eval, and writes 224×224 RGB frames. Output
lands at `~/.cache/huggingface/lerobot/local/libero_seg`.

### 2. Compute normalization statistics

The training pipeline requires per-key mean/std stats for state and action
normalization. They are computed once from the converted dataset and saved to
`~/.cache/openpi/local/libero_seg/`.

```bash
export OPENPI_DATA_HOME="$HOME/.cache/openpi"
export TRAIN_SCRIPT=scripts/compute_norm_stats.py
export TRAIN_ARGS="pi05_libero --data.repo-id=local/libero_seg"
podman compose -f scripts/podman/train-compose.yml run --rm train
```

### 3. Finetune

`pi05_libero` loads `pi05_base` weights from GCS and continues training on the
segmentation dataset — this is a standard finetuning run. The compose file sets
`shm_size: 2g` for NCCL multi-GPU communication.

```bash
export OPENPI_DATA_HOME="$HOME/.cache/openpi"
export TRAIN_ARGS="pi05_libero --data.repo-id=local/libero_seg --exp-name=pi05_libero_seg --overwrite"
podman compose -f scripts/podman/train-compose.yml run --rm train
```

Checkpoints are written to `./checkpoints/pi05_libero_seg/`.

### 4. Evaluate

Serve the trained checkpoint and run the eval client with `--use-segmentation`
so the rendered frames at eval match what training saw:

```bash
export SERVER_ARGS="policy:checkpoint --policy.config pi05_libero --policy.dir ./checkpoints/pi05_libero_seg/<step>"
export CLIENT_ARGS="--use-segmentation --seg-type instance"
podman compose -f scripts/podman/libero-compose.yml up
```

Pass `--neutralize-robot` to the converter *and* eval (consistently) to suppress
the robot's own pixels with a fixed gray.

## Results

If you want to reproduce the following numbers, you can evaluate the checkpoint at `gs://openpi-assets/checkpoints/pi05_libero/`. This
checkpoint was trained in openpi with the `pi05_libero` config.

| Model | Libero Spatial | Libero Object | Libero Goal | Libero 10 | Average |
|-------|---------------|---------------|-------------|-----------|---------|
| π0.5 @ 30k (finetuned) | 98.8 | 98.2 | 98.0 | 92.4 | 96.85
