"""Compare JAX and PyTorch pi05 model outputs on synthetic inputs.

Loads both models from local checkpoints, runs sample_actions with identical
noise and three input regimes (all-ones, all-zeros, seeded-random), and prints
absolute and relative differences between the action chunks.

Usage (inside podman via train-compose.yml `compare` service):
    COMPARE_ARGS="--config_name pi05_libero" \
        podman compose -f scripts/podman/train-compose.yml run --rm compare

Direct (with uv):
    uv run scripts/compare_jax_pytorch.py \
        --jax_params_dir ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero/params \
        --pytorch_weight_path ~/saves/openpi/pi05_libero_pytorch/model.safetensors
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import torch
import tyro

from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.training import config as _config


def _build_obs_np(
    *,
    batch_size: int,
    action_dim: int,
    max_token_len: int,
    img_np: np.ndarray,  # [B, H, W, C] float32 in [-1, 1]
    state_np: np.ndarray,  # [B, action_dim] float32
    tokenized_prompt: np.ndarray,  # [B, max_token_len] int32
    tokenized_prompt_mask: np.ndarray,  # [B, max_token_len] bool
) -> tuple[_model.Observation, _model.Observation]:
    """Return (jax_obs, torch_obs) from numpy arrays.

    JAX expects HWC images; PyTorch expects CHW images (float32, not uint8,
    to skip the from_dict permutation path).
    """
    image_keys = list(_model.IMAGE_KEYS)

    # JAX observation — HWC, jnp arrays
    jax_obs = _model.Observation(
        images={k: jnp.asarray(img_np) for k in image_keys},
        image_masks={k: jnp.ones(batch_size, dtype=jnp.bool_) for k in image_keys},
        state=jnp.asarray(state_np),
        tokenized_prompt=jnp.asarray(tokenized_prompt),
        tokenized_prompt_mask=jnp.asarray(tokenized_prompt_mask, dtype=jnp.bool_),
    )

    # PyTorch observation — CHW, torch tensors on CPU (moved to device inside sample_actions)
    img_chw = torch.as_tensor(img_np.transpose(0, 3, 1, 2))  # [B, C, H, W]
    torch_obs = _model.Observation(
        images={k: img_chw.clone() for k in image_keys},
        image_masks={k: torch.ones(batch_size, dtype=torch.bool) for k in image_keys},
        state=torch.as_tensor(state_np),
        tokenized_prompt=torch.as_tensor(tokenized_prompt).long(),
        tokenized_prompt_mask=torch.as_tensor(tokenized_prompt_mask),
    )

    return jax_obs, torch_obs


def _diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    abs_diff = np.abs(a - b)
    rel_diff = abs_diff / (np.abs(a) + 1e-8)
    return {
        "abs_max": float(abs_diff.max()),
        "abs_mean": float(abs_diff.mean()),
        "abs_p50": float(np.percentile(abs_diff, 50)),
        "abs_p95": float(np.percentile(abs_diff, 95)),
        "abs_p99": float(np.percentile(abs_diff, 99)),
        "rel_max": float(rel_diff.max()),
        "rel_mean": float(rel_diff.mean()),
        "rel_p50": float(np.percentile(rel_diff, 50)),
        "rel_p95": float(np.percentile(rel_diff, 95)),
        "rel_p99": float(np.percentile(rel_diff, 99)),
    }


def _print_case(
    case_name: str,
    jax_actions: np.ndarray,
    torch_actions: np.ndarray,
) -> None:
    s = _diff_stats(jax_actions, torch_actions)
    print(f"\n{'='*60}")
    print(f"  case = {case_name}")
    print(f"{'='*60}")
    print(f"  abs  max={s['abs_max']:.4e}  mean={s['abs_mean']:.4e}  "
          f"p50={s['abs_p50']:.4e}  p95={s['abs_p95']:.4e}  p99={s['abs_p99']:.4e}")
    print(f"  rel  max={s['rel_max']:.4e}  mean={s['rel_mean']:.4e}  "
          f"p50={s['rel_p50']:.4e}  p95={s['rel_p95']:.4e}  p99={s['rel_p99']:.4e}")
    sample_jax = jax_actions[0].flat[:4]
    sample_torch = torch_actions[0].flat[:4]
    print(f"  jax[0][:4]   = {sample_jax}")
    print(f"  torch[0][:4] = {sample_torch}")


def _run_loss_parity(
    jax_model,
    torch_model,
    jax_obs: _model.Observation,
    torch_obs: _model.Observation,
    noise_np: np.ndarray,
    actions_np: np.ndarray,
    time_np: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-step losses [B, ah] from both models with identical inputs.

    Both sides skip augmentation so only model arithmetic is compared.
    Returns (jax_loss_np, torch_loss_np) each shape [B, action_horizon].
    """
    # ── JAX: inline Pi0.compute_loss with injected noise/time/no aug ─────────
    jax_obs_pre = _model.preprocess_observation(None, jax_obs, train=False)
    noise_j = jnp.asarray(noise_np)
    actions_j = jnp.asarray(actions_np)
    time_j = jnp.asarray(time_np)

    t_exp = time_j[:, None, None]
    x_t_j = t_exp * noise_j + (1 - t_exp) * actions_j
    u_t_j = noise_j - actions_j

    pfx_tok, pfx_mask, pfx_ar = jax_model.embed_prefix(jax_obs_pre)
    sfx_tok, sfx_mask, sfx_ar, adarms = jax_model.embed_suffix(jax_obs_pre, x_t_j, time_j)

    in_mask = jnp.concatenate([pfx_mask, sfx_mask], axis=1)
    ar_mask = jnp.concatenate([pfx_ar, sfx_ar], axis=0)
    attn = make_attn_mask(in_mask, ar_mask)
    positions = jnp.cumsum(in_mask, axis=1) - 1

    (_, sfx_out), _ = jax_model.PaliGemma.llm(
        [pfx_tok, sfx_tok], mask=attn, positions=positions, adarms_cond=[None, adarms]
    )
    v_t_j = jax_model.action_out_proj(sfx_out[:, -jax_model.action_horizon :])
    jax_loss = jnp.mean(jnp.square(v_t_j - u_t_j), axis=-1)  # [B, ah]
    jax_loss_np = np.asarray(jax_loss, dtype=np.float32)

    # ── PyTorch: forward with noise/time injected; patch preprocess to train=False ──
    _orig_preprocess = torch_model._preprocess_observation
    torch_model._preprocess_observation = lambda obs, train=False: _orig_preprocess(obs, train=False)

    torch_obs_dev = jax.tree.map(
        lambda x: x.to(device) if isinstance(x, torch.Tensor) else x, torch_obs
    )
    t_actions = torch.as_tensor(actions_np, device=device)
    t_noise = torch.as_tensor(noise_np, device=device)
    t_time = torch.as_tensor(time_np, device=device)

    torch_model.eval()
    with torch.no_grad():
        torch_loss_out = torch_model(torch_obs_dev, t_actions, noise=t_noise, time=t_time)
        # forward returns per-element MSE [B, ah, ad]; reduce to [B, ah]
        torch_loss = torch_loss_out.mean(dim=-1).float()
    torch_loss_np = torch_loss.cpu().numpy()

    torch_model._preprocess_observation = _orig_preprocess

    return jax_loss_np, torch_loss_np


def main(
    config_name: str = "pi05_libero",
    jax_params_dir: str = "/openpi_assets/openpi-assets/checkpoints/pi05_libero/params",
    pytorch_weight_path: str = "/checkpoints/pi05_libero_pytorch/model.safetensors",
    batch_size: int = 1,
    num_steps: int = 10,
    seed: int = 0,
    device: str = "cuda",
) -> None:
    train_config = _config.get_config(config_name)
    model_config = train_config.model
    action_dim: int = model_config.action_dim
    action_horizon: int = model_config.action_horizon
    max_token_len: int = model_config.max_token_len
    B = batch_size

    print(f"Config: {config_name}  action_dim={action_dim}  "
          f"action_horizon={action_horizon}  max_token_len={max_token_len}")

    # ── Fixed inputs across all 3 cases ──────────────────────────────────────
    token_ids = np.zeros((B, max_token_len), dtype=np.int32)
    token_mask = np.ones((B, max_token_len), dtype=bool)

    # Fixed noise shared across all cases (the only RNG source in sample_actions).
    noise_np = np.random.default_rng(seed).standard_normal(
        (B, action_horizon, action_dim)
    ).astype(np.float32)

    # ── Load JAX model ────────────────────────────────────────────────────────
    print("\nLoading JAX model...")
    jax_params = _model.restore_params(jax_params_dir, dtype=jnp.bfloat16)
    jax_model = model_config.load(jax_params)
    jax_noise = jnp.asarray(noise_np)
    print("JAX model loaded.")

    # ── Load PyTorch model ────────────────────────────────────────────────────
    print("Loading PyTorch model...")
    # Disable torch.compile to avoid compilation overhead in a one-shot script.
    no_compile_model_config = dataclasses.replace(model_config, pytorch_compile_mode=None)
    no_compile_train_config = dataclasses.replace(train_config, model=no_compile_model_config)
    torch_model = no_compile_model_config.load_pytorch(no_compile_train_config, pytorch_weight_path)
    torch_model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    torch_model = torch_model.to(device).eval()
    torch_noise = torch.as_tensor(noise_np, device=device)
    print("PyTorch model loaded.")

    # ── Helper: run both models on a given obs ────────────────────────────────
    def run_both(jax_obs: _model.Observation, torch_obs: _model.Observation) -> tuple[np.ndarray, np.ndarray]:
        jax_out = jax_model.sample_actions(
            jax.random.key(seed), jax_obs, num_steps=num_steps, noise=jax_noise
        )
        jax_np = np.asarray(jax_out, dtype=np.float32)

        torch_obs_dev = jax.tree.map(
            lambda x: x.to(device) if isinstance(x, torch.Tensor) else x,
            torch_obs,
        )
        torch_out = torch_model.sample_actions(device, torch_obs_dev, noise=torch_noise, num_steps=num_steps)
        torch_np = torch_out.detach().cpu().numpy().astype(np.float32)

        return jax_np, torch_np

    # ── Case 1: all ones ──────────────────────────────────────────────────────
    img_ones = np.ones((B, 224, 224, 3), dtype=np.float32)
    state_ones = np.ones((B, action_dim), dtype=np.float32)
    jax_obs, torch_obs = _build_obs_np(
        batch_size=B, action_dim=action_dim, max_token_len=max_token_len,
        img_np=img_ones, state_np=state_ones,
        tokenized_prompt=token_ids, tokenized_prompt_mask=token_mask,
    )
    jax_act, torch_act = run_both(jax_obs, torch_obs)
    _print_case("ones", jax_act, torch_act)

    # ── Case 2: all zeros ─────────────────────────────────────────────────────
    img_zeros = np.zeros((B, 224, 224, 3), dtype=np.float32)
    state_zeros = np.zeros((B, action_dim), dtype=np.float32)
    jax_obs, torch_obs = _build_obs_np(
        batch_size=B, action_dim=action_dim, max_token_len=max_token_len,
        img_np=img_zeros, state_np=state_zeros,
        tokenized_prompt=token_ids, tokenized_prompt_mask=token_mask,
    )
    jax_act, torch_act = run_both(jax_obs, torch_obs)
    _print_case("zeros", jax_act, torch_act)

    # ── Case 3: seeded random ─────────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    img_rand = rng.uniform(-1.0, 1.0, (B, 224, 224, 3)).astype(np.float32)
    state_rand = rng.standard_normal((B, action_dim)).astype(np.float32)
    jax_obs_rand, torch_obs_rand = _build_obs_np(
        batch_size=B, action_dim=action_dim, max_token_len=max_token_len,
        img_np=img_rand, state_np=state_rand,
        tokenized_prompt=token_ids, tokenized_prompt_mask=token_mask,
    )
    jax_act, torch_act = run_both(jax_obs_rand, torch_obs_rand)
    _print_case("random", jax_act, torch_act)

    # ── Case 4: loss parity (same obs/actions/noise/time → compare losses) ───
    # Reuse the same rng (already advanced past img_rand and state_rand).
    actions_np = rng.standard_normal((B, action_horizon, action_dim)).astype(np.float32)
    time_np = (rng.beta(1.5, 1.0, B) * 0.999 + 0.001).astype(np.float32)
    jax_loss_np, torch_loss_np = _run_loss_parity(
        jax_model, torch_model,
        jax_obs_rand, torch_obs_rand,
        noise_np, actions_np, time_np,
        device=device,
    )
    _print_case("loss [B,ah]", jax_loss_np, torch_loss_np)

    print()


if __name__ == "__main__":
    tyro.cli(main)
