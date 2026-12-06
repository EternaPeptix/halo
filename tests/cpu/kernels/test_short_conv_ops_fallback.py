"""CPU and fallback checks for ``halo/kernels/short_conv_ops.py``."""

import math
from types import SimpleNamespace

import pytest
import torch

from halo.kernels import short_conv_ops


def test_supports_refuses_cpu_meta_and_bad_shapes():
    x = torch.zeros(1, 8, 32)
    sw = torch.zeros(4, 32)
    dw = torch.zeros(1, 8, 16)
    assert not short_conv_ops.supports_dynamic_short_conv(x, sw, dw, num_heads=4, kernel_size=4)
    assert not short_conv_ops.supports_dynamic_short_conv(
        x.to("meta"), sw.to("meta"), dw.to("meta"), num_heads=4, kernel_size=4
    )
    assert not short_conv_ops.supports_dynamic_short_conv(x.half(), sw.half(), dw.half(), num_heads=4, kernel_size=4)


def test_cpu_fallback_matches_eager_without_triton(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("CPU path reached Triton Function")

    monkeypatch.setattr(short_conv_ops, "_PostConvScale", SimpleNamespace(apply=fail))
    monkeypatch.setattr(short_conv_ops, "_DynamicShortConv", SimpleNamespace(apply=fail))

    conv = torch.randn(2, 5, 16, requires_grad=True)
    res = torch.randn(2, 5, 16, requires_grad=True)
    got_post = short_conv_ops.conv_residual_scale(conv, res, math.sqrt(5), torch.bfloat16)
    want_post = ((conv + res) / math.sqrt(5)).to(torch.bfloat16)
    assert torch.equal(got_post.view(torch.int16), want_post.view(torch.int16))
    got_post.float().sum().backward()
    assert conv.grad is not None and res.grad is not None

    x = torch.randn(1, 6, 16, dtype=torch.bfloat16, requires_grad=True)
    sw = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    dw = torch.randn(1, 6, 8, dtype=torch.bfloat16, requires_grad=True)
    pos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)
    got_dyn = short_conv_ops.dynamic_short_conv(x, sw, dw, num_heads=2, positions=pos)
    got_dyn.float().sum().backward()
    assert x.grad is not None and sw.grad is not None and dw.grad is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
