"""The logit-softcap kernel's CPU and compile-time fallback: unsupported inputs run eager bit for bit."""

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2Softcap
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcap

from halo.kernels import logit_softcap
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.head_transform import HeadTransform

_BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cpu_inputs_run_eager_bit_for_bit(dtype, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("CPU call reached CUDA kernel")

    monkeypatch.setattr(logit_softcap._LogitSoftcap, "apply", fail)
    x = (torch.randn(3, 17, 13) * 20.0).to(dtype).requires_grad_(True)
    grad = torch.randn(3, 17, 13).to(dtype)
    transform = HeadTransform(softcap=30.0)

    out = transform.scale_logits(x)
    out.backward(grad)
    got_dx = x.grad.clone()

    x.grad = None
    ref = torch.tanh(x / 30.0) * 30.0
    ref.backward(grad)
    vtype = _BITS[dtype]
    assert torch.equal(out.detach().view(vtype), ref.detach().view(vtype))
    assert torch.equal(got_dx.view(vtype), x.grad.view(vtype))


def test_supports_refuses_cpu_meta_and_invalid_caps():
    cpu = torch.zeros(2, 8)
    assert not logit_softcap.supports_logit_softcap(cpu, 30.0)
    assert not logit_softcap.supports_logit_softcap(cpu.to("meta"), 30.0)
    assert not logit_softcap.supports_logit_softcap(cpu, 0.0)
    assert not logit_softcap.supports_logit_softcap(cpu, float("nan"))
    assert not logit_softcap.supports_logit_softcap(cpu, float("inf"))


def test_inkling2_softcap_patch_runs_through_softcap_logits(monkeypatch):
    apply_inkling2_patches()
    seen = []
    orig = logit_softcap.softcap_logits

    def spy(x, cap):
        seen.append((tuple(x.shape), cap))
        return orig(x, cap)

    monkeypatch.setattr(logit_softcap, "softcap_logits", spy)
    x = torch.randn(1, 5, 19)
    for cls in (Inkling2Softcap, Inkling2LoopSoftcap):
        mod = cls(30.0)
        y = mod(x)
        assert torch.equal(y.view(torch.int32), (torch.tanh(x / 30.0) * 30.0).view(torch.int32))
    assert seen == [((1, 5, 19), 30.0), ((1, 5, 19), 30.0)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_softcap_logits_fp32_and_cross_entropy_cpu_fallback(dtype, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("CPU call reached CUDA kernel")

    monkeypatch.setattr(logit_softcap._LogitSoftcapFp32, "apply", fail)
    monkeypatch.setattr(logit_softcap._SoftcapCrossEntropy, "apply", fail)

    x = (torch.randn(2, 6, 17) * 25.0).to(dtype).requires_grad_(True)
    grad = torch.randn(2, 6, 17, dtype=torch.float32)
    got_fp32 = HeadTransform(softcap=30.0).scale_logits(x, logits_dtype=torch.float32)
    assert got_fp32.dtype == torch.float32
    got_fp32.backward(grad)
    got_dx = x.grad.clone()

    x.grad = None
    ref_fp32 = torch.tanh(x.float() / 30.0) * 30.0
    ref_fp32.backward(grad)
    vtype = _BITS[dtype]
    assert torch.equal(got_fp32.detach().view(torch.int32), ref_fp32.detach().view(torch.int32))
    assert torch.equal(got_dx.view(vtype), x.grad.view(vtype))

    logits2d = (torch.randn(8, 13) * 20.0).to(dtype)
    targets = torch.tensor([1, -100, 4, 2, -100, 0, 12, 7], dtype=torch.long)
    for num_items in (None, 6, torch.tensor(6.0)):
        x_ce = logits2d.clone().requires_grad_(True)
        loss_got, acc_got = logit_softcap.softcap_cross_entropy(
            x_ce, targets, 30.0, num_items_in_batch=num_items, return_token_accuracy=True
        )
        loss_got.backward()

        x_ref = logits2d.clone().requires_grad_(True)
        capped = torch.tanh(x_ref.float() / 30.0) * 30.0
        red = "mean" if num_items is None else "sum"
        loss_ref = torch.nn.functional.cross_entropy(capped, targets, ignore_index=-100, reduction=red)
        if num_items is not None:
            loss_ref = loss_ref / num_items
        loss_ref.backward()

        assert torch.equal(loss_got.detach().view(torch.int32), loss_ref.detach().view(torch.int32))
        assert torch.equal(x_ce.grad.view(vtype), x_ref.grad.view(vtype))
        assert acc_got is not None and 0.0 <= float(acc_got) <= 1.0

    # All-ignored targets never produce NaN token_accuracy.
    _, empty_acc = logit_softcap.softcap_cross_entropy(
        logits2d, torch.full((8,), -100, dtype=torch.long), 30.0, num_items_in_batch=4, return_token_accuracy=True
    )
    assert empty_acc is not None and float(empty_acc) == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
