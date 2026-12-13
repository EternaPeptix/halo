"""The L2-clip kernel's CPU and compile-time fallback: unsupported inputs run eager bit for bit."""

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2L2Clip,
    Inkling2LogScaledL2Clip,
    Inkling2ScaledL2Clip,
)
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopL2Clip,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopScaledL2Clip,
)

from halo.kernels import l2_clip
from halo.models.families.inkling2 import apply_inkling2_patches

_BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_scale", [False, True])
def test_cpu_inputs_run_eager_bit_for_bit(dtype, has_scale, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("CPU call reached CUDA kernel")

    monkeypatch.setattr(l2_clip._L2Clip, "apply", fail)
    x = (torch.randn(2, 5, 4, 16) * 3.0).to(dtype).requires_grad_(True)
    scale = (torch.rand(4, 16) + 0.25).to(dtype).requires_grad_(True) if has_scale else None
    grad = torch.randn(2, 5, 4, 16).to(dtype)

    out = l2_clip.l2_clip(x, 2.0, scale)
    out.backward(grad)
    got_dx = x.grad.clone()
    got_ds = scale.grad.clone() if has_scale else None

    x.grad = None
    if has_scale:
        scale.grad = None
    xs = x.float() * scale.float() if has_scale else x.float()
    ref = (xs * (2.0 / (torch.linalg.vector_norm(xs, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(dtype)
    ref.backward(grad)

    vtype = _BITS[dtype]
    assert torch.equal(out.detach().view(vtype), ref.detach().view(vtype))
    assert torch.equal(got_dx.view(vtype), x.grad.view(vtype))
    if has_scale:
        assert torch.equal(got_ds.view(vtype), scale.grad.view(vtype))


def test_supports_refuses_cpu_meta_and_bad_args():
    cpu = torch.zeros(1, 2, 4, 16)
    scale = torch.ones(4, 16)
    assert not l2_clip.supports_l2_clip(cpu, 2.0, scale)
    assert not l2_clip.supports_l2_clip(cpu.to("meta"), 2.0, scale.to("meta"))
    assert not l2_clip.supports_l2_clip(cpu, 0.0)
    assert not l2_clip.supports_l2_clip(cpu, float("nan"))


def test_inkling2_l2_clip_patches_route_all_six_classes(monkeypatch):
    apply_inkling2_patches()
    seen = []
    orig = l2_clip.l2_clip

    def spy(x, threshold, scale=None):
        seen.append((tuple(x.shape), threshold, scale is not None))
        return orig(x, threshold, scale)

    monkeypatch.setattr(l2_clip, "l2_clip", spy)
    x = torch.randn(1, 5, 4, 16)
    pos = torch.arange(5)[None, :]

    for cfg_cls, classes in (
        (Inkling2TextConfig, (Inkling2L2Clip, Inkling2ScaledL2Clip, Inkling2LogScaledL2Clip)),
        (Inkling2LoopTextConfig, (Inkling2LoopL2Clip, Inkling2LoopScaledL2Clip, Inkling2LoopLogScaledL2Clip)),
    ):
        cfg = cfg_cls(
            hidden_size=64, num_attention_heads=4, num_key_value_heads=4, head_dim=16, max_position_embeddings=32
        )
        c0, c1, c2 = classes
        c0(2.0)(x)
        c1(4, 16, 2.0)(x)
        c2(cfg, 4, 16, 2.0)(x, pos)
    assert len(seen) == 6
    assert all(s[0] == (1, 5, 4, 16) and s[1] == 2.0 for s in seen)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_pos_scale_cpu_fallback_and_cached_log_scale(dtype, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("CPU call reached _PosScale CUDA kernel")

    monkeypatch.setattr(l2_clip._PosScale, "apply", fail)
    apply_inkling2_patches()
    cfg = Inkling2TextConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=4, head_dim=16, max_position_embeddings=32
    )
    mod = Inkling2LogScaledL2Clip(cfg, 4, 16, 2.0).to(dtype)
    x0 = (torch.randn(2, 7, 4, 16) * 3.0).to(dtype)
    g0 = torch.randn_like(x0)
    pos = torch.arange(7)[None, :]

    xg = x0.clone().requires_grad_(True)
    yg = mod(xg, pos)
    yg.backward(g0)
    assert hasattr(pos, "_inkling2_log_scale")

    xr = x0.clone().requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    yr = mod.log_scale(l2_clip.l2_clip(xr, mod.l2_clip.threshold, mod.scale), pos)
    yr.backward(g0)
    vtype = _BITS[dtype]
    assert torch.equal(yg.detach().view(vtype), yr.detach().view(vtype))
    assert torch.equal(xg.grad.view(vtype), xr.grad.view(vtype))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
