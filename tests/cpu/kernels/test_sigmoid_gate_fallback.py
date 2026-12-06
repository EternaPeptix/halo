"""CPU and fallback checks for ``halo/kernels/sigmoid_gate.py`` and Inkling 2's gated output projection patch."""

from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import sigmoid_gate
from halo.models.families import inkling2 as family


def test_supports_refuses_cpu_meta_and_unsupported_inputs():
    x = torch.zeros(1, 4, 16)
    gate = torch.zeros(1, 4, 16)
    assert not sigmoid_gate.supports_sigmoid_gate(x, gate)
    assert not sigmoid_gate.supports_sigmoid_gate(x.to("meta"), gate.to("meta"))
    assert not sigmoid_gate.supports_sigmoid_gate(x.half(), gate.half())


def test_cpu_fallback_matches_eager_and_skips_triton(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("CPU path reached _SigmoidGate")

    monkeypatch.setattr(sigmoid_gate, "_SigmoidGate", SimpleNamespace(apply=fail))
    x = torch.randn(2, 7, 19, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(2, 7, 19, dtype=torch.bfloat16, requires_grad=True)
    got = sigmoid_gate.sigmoid_gate(x, gate)
    want = (x.float() * torch.sigmoid(gate.float())).to(x.dtype)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    got.float().sum().backward()
    assert x.grad is not None and gate.grad is not None


@pytest.mark.parametrize(
    "cls",
    [inkling2_modeling.Inkling2GatedOutputProjection, inkling2_loop_modeling.Inkling2LoopGatedOutputProjection],
)
def test_patched_gated_output_projection_matches_upstream_on_cpu(cls):
    cfg = SimpleNamespace(hidden_size=32)
    module = cls(cfg, num_heads=4, head_dim=8).to(torch.bfloat16)
    attn = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    hidden = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    upstream_fn = cls.forward
    want = upstream_fn(module, attn, hidden)
    family.apply_inkling2_patches()
    assert cls.forward is family._gated_output_projection_forward
    got = module(attn, hidden)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
