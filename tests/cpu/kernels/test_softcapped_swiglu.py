#!/usr/bin/env python
"""The fused softcapped SwiGLU's host side: which module it latches for, the module's own forward everywhere the
kernel does not run, and what its constructor refuses. The kernel itself is `tests/gpu/kernels/test_softcapped_swiglu.py`."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2 import modeling_inkling2
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.kernels import softcapped_swiglu
from halo.kernels.softcapped_swiglu import SoftcappedSwiGLU, resolve_softcapped_swiglu, softcapped_swiglu_reference
from tests.common.fake_cuda import CudaLike
from tests.common.parallelism import single_process_ep_config

GATE_CAP, UP_CAP = 4.0, 25.0


def _module(gate_cap: float = GATE_CAP, up_cap: float = UP_CAP) -> nn.Module:
    return modeling_inkling2.Inkling2SoftcappedSwiGLU(
        SimpleNamespace(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap)
    )


def _halves(dtype: torch.dtype, rows: int = 5, width: int = 24):
    generator = torch.Generator().manual_seed(rows)
    return tuple((torch.randn(rows, width, generator=generator) * 8).to(dtype).requires_grad_() for _ in range(2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_off_cuda_the_combine_is_the_modules_forward_with_the_modules_gradient(dtype):
    module = _module()
    combine = resolve_softcapped_swiglu(module)
    assert (combine.gate_cap, combine.up_cap) == (GATE_CAP, UP_CAP)
    (gate, up), (ref_gate, ref_up) = _halves(dtype), _halves(dtype)
    out, expected = combine(gate, up), module(ref_gate, ref_up)
    assert torch.equal(out, expected)
    grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(dtype)
    out.backward(grad)
    expected.backward(grad)
    assert torch.equal(gate.grad, ref_gate.grad) and torch.equal(up.grad, ref_up.grad)
    packed = torch.cat([gate.detach(), up.detach()], dim=-1)
    assert torch.equal(combine.packed(packed), module(*packed.chunk(2, dim=-1)))


def test_the_kernel_is_taken_only_for_cuda_tensors_of_one_supported_dtype_and_shape(monkeypatch):
    """A fake CUDA device stands in: the gate must refuse every other case before any launch."""
    monkeypatch.setattr(softcapped_swiglu, "fused_glu_enabled", lambda: True)
    half = torch.zeros(4, 8, dtype=torch.bfloat16)
    assert not softcapped_swiglu._is_fusable(half)  # CPU
    for odd in (
        torch.zeros(4, 8, dtype=torch.float64),
        torch.zeros(0, 8, dtype=torch.bfloat16),
    ):
        assert not softcapped_swiglu._is_fusable(odd.as_subclass(CudaLike))
    assert softcapped_swiglu._is_fusable(half.as_subclass(CudaLike))
    assert not softcapped_swiglu._is_fusable(half.as_subclass(CudaLike), half.float().as_subclass(CudaLike))
    assert not softcapped_swiglu._is_fusable(
        half.as_subclass(CudaLike), torch.zeros(4, 7, dtype=torch.bfloat16).as_subclass(CudaLike)
    )
    monkeypatch.setattr(softcapped_swiglu, "fused_glu_enabled", lambda: False)
    assert not softcapped_swiglu._is_fusable(half.as_subclass(CudaLike))


@pytest.mark.parametrize("name", ["gate_cap", "up_cap"])
@pytest.mark.parametrize("bad", [0.0, -4.0, math.inf, math.nan])
def test_the_constructor_refuses_a_cap_the_kernel_cannot_divide_by(name, bad):
    caps = {"gate_cap": GATE_CAP, "up_cap": UP_CAP, name: bad}
    with pytest.raises(ValueError, match=name):
        SoftcappedSwiGLU(**caps, eager=_module().forward)


def test_the_constructor_refuses_a_combine_with_no_eager_fallback():
    with pytest.raises(ValueError, match="eager"):
        SoftcappedSwiGLU(GATE_CAP, UP_CAP, None)


class _ShiftedForward(modeling_inkling2.Inkling2SoftcappedSwiGLU):
    def forward(self, gate, up):
        return super().forward(gate, up) * 1.5


class _SameForward(modeling_inkling2.Inkling2SoftcappedSwiGLU):
    """A subclass that overrides nothing, whose results are the upstream's: still not the class the kernel mirrors."""


class _LookAlike(nn.Module):
    """The upstream's attributes and arithmetic under another class."""

    def __init__(self):
        super().__init__()
        self.gate_softcap = SimpleNamespace(softcap=GATE_CAP)
        self.up_softcap = SimpleNamespace(softcap=UP_CAP)

    def forward(self, gate, up):
        return softcapped_swiglu_reference(gate, up, GATE_CAP, UP_CAP)


def test_a_module_the_kernel_does_not_mirror_keeps_its_own_forward():
    assert (
        resolve_softcapped_swiglu(_ShiftedForward(SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))) is None
    )
    assert resolve_softcapped_swiglu(nn.SiLU()) is None
    assert resolve_softcapped_swiglu(_module(0.0, 25.0)) is None
    assert resolve_softcapped_swiglu(_module(True, 25.0)) is None
    assert resolve_softcapped_swiglu(_module("4", 25.0)) is None


def test_the_latch_takes_the_upstream_class_and_nothing_else():
    assert isinstance(resolve_softcapped_swiglu(_module()), SoftcappedSwiGLU)
    assert isinstance(resolve_softcapped_swiglu(_module(4, 25)), SoftcappedSwiGLU)  # a config may hold ints
    config = SimpleNamespace(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP)
    assert resolve_softcapped_swiglu(_SameForward(config)) is None
    assert resolve_softcapped_swiglu(_LookAlike()) is None
    patched = _module()
    patched.forward = lambda gate, up: gate  # an instance attribute shadows the class's forward
    assert resolve_softcapped_swiglu(patched) is None
    softcap_patched = _module()
    softcap_patched.up_softcap.forward = lambda x: x
    assert resolve_softcapped_swiglu(softcap_patched) is None


@pytest.mark.parametrize("name", ["gate_softcap", "up_softcap"])
def test_the_latch_refuses_caps_that_are_not_plain_python_numbers(name):
    for bad in (torch.tensor(4.0), torch.tensor(4.0, dtype=torch.float64), True, "4", None):
        module = _module()
        getattr(module, name).softcap = bad
        assert resolve_softcapped_swiglu(module) is None, (name, bad)


@pytest.mark.parametrize("bad", [0.0, -4.0, math.inf, -math.inf, math.nan, 1e-39, 1e39])
def test_the_latch_refuses_caps_that_are_not_positive_finite_normal_fp32(bad):
    assert resolve_softcapped_swiglu(_module(bad, UP_CAP)) is None
    assert resolve_softcapped_swiglu(_module(GATE_CAP, bad)) is None


def test_the_latch_probe_runs_on_the_cpu_under_a_meta_default_device():
    with torch.device("meta"):
        assert isinstance(resolve_softcapped_swiglu(_module()), SoftcappedSwiGLU)


def test_the_reciprocals_are_taken_in_double_precision_and_rounded_to_fp32():
    combine = SoftcappedSwiGLU(1e-3, 25.0, _module().forward)
    assert combine.gate_inv == 1000.0  # not fp32(1) / fp32(1e-3) = 999.99994
    assert combine.up_inv == torch.tensor(1.0 / 25.0, dtype=torch.float32).item()


def test_both_backwards_are_once_differentiable():
    """``once_differentiable`` wraps the function, which a ``create_graph=True`` call then refuses (the GPU test runs it)."""
    for function in (softcapped_swiglu._FusedSwiGLU, softcapped_swiglu._FusedPackedSwiGLU):
        assert hasattr(function.backward, "__wrapped__"), function


def test_a_zero_dimensional_tensor_is_not_fusable(monkeypatch):
    monkeypatch.setattr(softcapped_swiglu, "fused_glu_enabled", lambda: True)
    scalar = torch.zeros((), dtype=torch.bfloat16).as_subclass(CudaLike)
    assert not softcapped_swiglu._is_fusable(scalar)  # no IndexError on shape[-1]


def test_the_reference_the_probe_checks_against_is_the_modules_arithmetic():
    gate, up = _halves(torch.bfloat16)
    assert torch.equal(softcapped_swiglu_reference(gate, up, GATE_CAP, UP_CAP), _module()(gate, up))


def test_the_inkling2_layer_latches_the_fused_combine_and_reads_a_packed_projection_through_it():
    block = Inkling2SparseMoeBlock(
        Inkling2TextConfig(
            hidden_size=16,
            moe_intermediate_size=12,
            n_routed_experts=4,
            num_experts_per_tok=2,
            route_scale=2.5,
            mlp_gate_softcap=GATE_CAP,
            mlp_up_softcap=UP_CAP,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
        )
    )
    layer = EPInkling2MoELayer(block, single_process_ep_config(4))
    assert isinstance(layer._fused_glu_mul, SoftcappedSwiGLU)
    assert (layer._fused_glu_mul.gate_cap, layer._fused_glu_mul.up_cap) == (GATE_CAP, UP_CAP)
    gate_up = torch.randn(7, 24, generator=torch.Generator().manual_seed(2)) * 5
    assert torch.equal(layer._glu_combine_packed(gate_up), block.experts.act_fn(*gate_up.chunk(2, dim=-1)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
