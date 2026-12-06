"""The block attention residual's CPU path: its kernels take CUDA bf16 / fp32 states only, so every other call runs the
eager function, bit for bit, and ``supports`` says so."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels import block_residual
from halo.models.families import inkling2 as family

HIDDEN = 48


def _module(num_queries):
    module = Inkling2BlockAttentionResidual(
        SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager"), num_queries
    )
    torch.nn.init.normal_(module.query)
    return module


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", [0, 1, 8])
def test_cpu_inputs_run_the_eager_function_bit_for_bit(num_queries, blocks, monkeypatch):
    def fail(*args):
        raise AssertionError("a CPU call reached the kernels")

    monkeypatch.setattr(block_residual, "normalized_states", fail)
    monkeypatch.setattr(block_residual, "attend_single_query", fail)
    module = _module(num_queries)
    block_states = torch.randn(2, 5, blocks, HIDDEN).bfloat16().requires_grad_()
    partial = torch.randn(2, 5, HIDDEN, requires_grad=True)
    probe = torch.randn(num_queries, 2, 5, HIDDEN)
    results = []
    for forward in (family._block_attention_residual_forward, family._block_attention_residual_eager):
        block_states.grad = partial.grad = None
        out = torch.stack(forward(module, block_states, partial))
        (out * probe).sum().backward()
        results.append((out.detach(), block_states.grad.clone(), partial.grad.clone()))
    for got, want in zip(*results, strict=True):
        assert torch.equal(
            got.view(torch.int32 if got.dtype == torch.float32 else torch.int16),
            want.view(torch.int32 if want.dtype == torch.float32 else torch.int16),
        )


def test_supports_refuses_what_the_kernels_do_not_take():
    block_states, partial = torch.zeros(1, 2, 3, HIDDEN), torch.zeros(1, 2, HIDDEN)
    assert not block_residual.supports(block_states, partial)
    assert not block_residual.supports(block_states.bfloat16(), partial)
    meta_blocks, meta_partial = block_states.to("meta"), partial.to("meta")
    assert not block_residual.supports(meta_blocks, meta_partial)
    stacked = torch.zeros(1, 4, 2, HIDDEN, requires_grad=True)
    queries = torch.zeros(1, HIDDEN, requires_grad=True)
    assert not block_residual.supports_single_query_attend(stacked, queries)
    assert not block_residual.supports_single_query_attend(stacked.to("meta"), queries.to("meta"))
    out = block_residual.attend_single_query(stacked, queries)
    out.sum().backward()
    assert stacked.grad is not None and queries.grad is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
