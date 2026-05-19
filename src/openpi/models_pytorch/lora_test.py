"""Unit tests for the PyTorch LoRA implementation."""

import torch
import torch.nn.functional as F
from torch import nn

from openpi.models_pytorch.lora import LoRALinear, LoraConfig, apply_lora, freeze_non_lora_params


# ---------------------------------------------------------------------------
# Minimal stub model mirroring the PI0Pytorch sub-module structure.
# ---------------------------------------------------------------------------


class _Attn(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)  # SigLIP naming


class _MLP(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)
        self.fc1 = nn.Linear(d, d * 2, bias=False)  # SigLIP naming
        self.fc2 = nn.Linear(d * 2, d, bias=False)


class _TransformerLayer(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.self_attn = _Attn(d)
        self.mlp = _MLP(d)


class _TowerEncoder(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TransformerLayer(d) for _ in range(n_layers)])


class _VisionTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = nn.Module()
        self.vision_model.encoder = _TowerEncoder()


class _MultiModalProj(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.linear = nn.Linear(d, d, bias=False)


class _LM(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TransformerLayer(d) for _ in range(n_layers)])


class _PaliGemma(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = _VisionTower()
        self.multi_modal_projector = _MultiModalProj()
        self.language_model = _LM()


class _GemmaExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _LM()


class _PGWithExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.paligemma = _PaliGemma()
        self.gemma_expert = _GemmaExpert()


class _ToyModel(nn.Module):
    """Structural stub matching PI0Pytorch sub-module paths expected by apply_lora."""

    def __init__(self) -> None:
        super().__init__()
        self.paligemma_with_expert = _PGWithExpert()


# ---------------------------------------------------------------------------
# LoRALinear tests
# ---------------------------------------------------------------------------


def test_lora_linear_zero_delta_at_init():
    """lora_B is zero-init so the adapter adds nothing at construction time."""
    base = nn.Linear(8, 16, bias=False)
    lora_layer = LoRALinear(base, rank=4, alpha=4.0)
    x = torch.randn(2, 8)
    assert torch.allclose(lora_layer(x), base(x)), "LoRALinear must match base at init (lora_B=0)"


def test_lora_linear_output_shape():
    base = nn.Linear(8, 16, bias=False)
    lora_layer = LoRALinear(base, rank=4, alpha=4.0)
    x = torch.randn(3, 5, 8)
    assert lora_layer(x).shape == (3, 5, 16)


def test_lora_linear_learns_delta():
    """After lora_B is modified the output diverges from the frozen base."""
    base = nn.Linear(8, 16, bias=False)
    lora_layer = LoRALinear(base, rank=4, alpha=4.0)
    nn.init.ones_(lora_layer.lora_B)
    x = torch.ones(1, 8)
    assert not torch.allclose(lora_layer(x), base(x))


def test_lora_linear_with_bias():
    base = nn.Linear(8, 16, bias=True)
    lora_layer = LoRALinear(base, rank=4, alpha=4.0)
    x = torch.randn(2, 8)
    assert lora_layer(x).shape == (2, 16)


def test_lora_linear_weight_bias_proxy():
    """Code that inspects .weight / .bias directly (e.g. dtype checks) must still work."""
    base = nn.Linear(8, 16, bias=True)
    lora_layer = LoRALinear(base, rank=4, alpha=4.0)
    assert lora_layer.weight is base.weight
    assert lora_layer.bias is base.bias

    base_no_bias = nn.Linear(8, 16, bias=False)
    assert LoRALinear(base_no_bias, rank=4, alpha=4.0).bias is None


# ---------------------------------------------------------------------------
# apply_lora tests
# ---------------------------------------------------------------------------


def test_apply_lora_vision_wraps_target_modules():
    model = _ToyModel()
    cfg = LoraConfig(enabled=True, rank=4, alpha=4.0, components=("vision",), target_modules=("q_proj", "v_proj"))
    apply_lora(model, cfg)

    encoder = model.paligemma_with_expert.paligemma.vision_tower.vision_model.encoder
    for layer in encoder.layers:
        assert isinstance(layer.self_attn.q_proj, LoRALinear), "q_proj should be wrapped"
        assert isinstance(layer.self_attn.v_proj, LoRALinear), "v_proj should be wrapped"
        assert isinstance(layer.self_attn.k_proj, nn.Linear), "k_proj should not be wrapped"
        assert isinstance(layer.self_attn.o_proj, nn.Linear), "o_proj should not be wrapped"


def test_apply_lora_does_not_touch_other_components():
    model = _ToyModel()
    cfg = LoraConfig(enabled=True, rank=4, alpha=4.0, components=("vision",), target_modules=("q_proj", "v_proj"))
    apply_lora(model, cfg)

    # Language and action layers must be untouched.
    for layer in model.paligemma_with_expert.paligemma.language_model.layers:
        assert isinstance(layer.self_attn.q_proj, nn.Linear)
    for layer in model.paligemma_with_expert.gemma_expert.model.layers:
        assert isinstance(layer.self_attn.q_proj, nn.Linear)


def test_apply_lora_projector_component():
    model = _ToyModel()
    cfg = LoraConfig(enabled=True, rank=4, alpha=4.0, components=("projector",))
    apply_lora(model, cfg)
    proj = model.paligemma_with_expert.paligemma.multi_modal_projector
    assert isinstance(proj.linear, LoRALinear)


def test_apply_lora_unknown_target_silently_skipped():
    """Non-existent target names should not raise, just be skipped."""
    model = _ToyModel()
    cfg = LoraConfig(enabled=True, rank=4, alpha=4.0, components=("vision",), target_modules=("nonexistent_proj",))
    apply_lora(model, cfg)  # must not raise


def test_apply_lora_invalid_component_raises():
    model = _ToyModel()
    cfg = LoraConfig(enabled=True, rank=4, alpha=4.0, components=("foo",))
    try:
        apply_lora(model, cfg)
        assert False, "Expected ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# freeze_non_lora_params tests
# ---------------------------------------------------------------------------


def test_freeze_leaves_only_lora_trainable():
    model = _ToyModel()
    cfg = LoraConfig(enabled=True, rank=4, alpha=4.0, components=("vision",), target_modules=("q_proj", "v_proj"))
    apply_lora(model, cfg)
    freeze_non_lora_params(model)

    for name, p in model.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            assert p.requires_grad, f"{name} should be trainable"
        else:
            assert not p.requires_grad, f"{name} should be frozen"


def test_optimizer_state_only_for_adapters():
    """AdamW moments must be allocated only for adapter params after one backward step."""
    model = _ToyModel()
    cfg = LoraConfig(enabled=True, rank=4, alpha=4.0, components=("vision",), target_modules=("q_proj", "v_proj"))
    apply_lora(model, cfg)
    freeze_non_lora_params(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=1e-3)

    # Before step: no optimizer state.
    assert len(optim.state) == 0

    # Simulate a backward step.
    x = torch.randn(1, 16)
    # Use a simple regression target through the first wrapped layer.
    layer = model.paligemma_with_expert.paligemma.vision_tower.vision_model.encoder.layers[0]
    out = layer.self_attn.q_proj(x).sum()
    out.backward()
    optim.step()
    optim.zero_grad(set_to_none=True)

    # AdamW state must not contain any frozen parameter (lazy state creation only fires on grad params).
    frozen = [p for p in model.parameters() if not p.requires_grad]
    for p in frozen:
        assert p not in optim.state, "Frozen param must not receive optimizer state"
    # At least the two adapter params that received gradients (lora_A and lora_B of q_proj) must have state.
    assert len(optim.state) >= 2


# ---------------------------------------------------------------------------
# SDPA vs eager attention test
# ---------------------------------------------------------------------------


def _eager_attention(q, k, v, mask, scale):
    """Reference eager attention matching the old gemma_pytorch implementation."""
    # No GQA in this test (kv_heads == q_heads).
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    if mask is not None:
        attn = attn + mask
    attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(attn, v)


def test_sdpa_matches_eager_attention():
    """F.scaled_dot_product_attention must be numerically close to the eager reference."""
    torch.manual_seed(0)
    B, H, S, D = 2, 4, 16, 32
    scale = D**-0.5

    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    # Additive causal-like mask: upper triangle → large negative
    mask = torch.zeros(B, 1, S, S)
    mask[:, :, :, S // 2 :] = -1e9

    eager_out = _eager_attention(q, k, v, mask, scale)
    sdpa_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, scale=scale)

    # Allow 1e-3 absolute tolerance for bfloat16-like precision differences.
    assert torch.allclose(eager_out, sdpa_out, atol=1e-3), f"max diff: {(eager_out - sdpa_out).abs().max().item()}"
