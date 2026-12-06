#!/usr/bin/env python
"""Inkling 2's block attention residual with its norm's elementwise passes on Triton kernels against the eager function,
by bit pattern (outputs and every gradient) over the model's shapes, dtypes, gradient requests, autocast, and zero,
subnormal, huge, NaN and inf values; the size rule on both sides of its threshold, bitwise and in wall time; memory
without checkpointing; compile counts after the warm-up at every dtype pair; ``torch.compile``. All but the size rule
run with the threshold at zero, so small inputs reach the kernels."""

import itertools
import statistics
import time
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.kernels import block_residual as kernels
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD as upstream,
)
from halo.models.families.inkling2 import _block_attention_residual_eager as eager
from halo.models.families.inkling2 import _block_attention_residual_forward as fused
from halo.models.families.inkling2 import _message_attention_residual_forward as message_fused
from halo.models.families.inkling2 import _warm_block_residual_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN = 4608
MODEL_QUERIES = (1, 3)
MODEL_BLOCKS = tuple(range(1, 9))
DEFAULT_THRESHOLD = kernels.MIN_STACKED_ELEMENTS
DEFAULT_NO_GRAD_THRESHOLD = kernels.MIN_NO_GRAD_STACKED_ELEMENTS
DEFAULT_SINGLE_QUERY_STATES = kernels.MIN_SINGLE_QUERY_STATES
WALL_TOLERANCE = 1.05
_BITS = {torch.float32: torch.int32, torch.bfloat16: torch.int16}


def _module(num_queries, hidden=HIDDEN, train_query=False):
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    torch.nn.init.normal_(module.query, std=1.0, generator=torch.Generator(device=DEV).manual_seed(num_queries))
    return module.requires_grad_(train_query)


def _inputs(
    blocks,
    tokens,
    batch=1,
    hidden=HIDDEN,
    partial_dtype=torch.float32,
    scale=1.0,
    grads=(True, True),
    blocks_dtype=torch.bfloat16,
):
    generator = torch.Generator(device=DEV).manual_seed(blocks * 1000 + tokens)
    block_states = (torch.randn(batch, tokens, blocks, hidden, device=DEV, generator=generator) * scale).to(
        blocks_dtype
    )
    partial = (torch.randn(batch, tokens, hidden, device=DEV, generator=generator) * scale).to(partial_dtype)
    return block_states.requires_grad_(grads[0]), partial.requires_grad_(grads[1])


def _assert_subnormals(block_states, partial):
    """The inputs hold fp32-subnormal values, and (``squares``) values whose square is subnormal."""
    tiny = torch.finfo(torch.float32).tiny
    x = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    assert ((x.abs() < tiny) & (x != 0)).any(), "the inputs hold no subnormal value"


def _assert_subnormal_squares(block_states, partial):
    tiny = torch.finfo(torch.float32).tiny
    x = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    squares = x * x
    assert ((squares < tiny) & (squares != 0)).any(), "no square is subnormal"


def _run(forward, module, block_states, partial, probe, autocast):
    block_states.grad = partial.grad = module.query.grad = None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        outputs = forward(module, block_states, partial)
    leaves = [t for t in (block_states, partial, module.query) if t.requires_grad]
    if leaves:
        torch.autograd.backward(list(outputs), [p.to(o.dtype) for p, o in zip(probe, outputs, strict=True)])
    return list(outputs), [t.grad for t in (block_states, partial, module.query)]


def _same_bits(a, b, label):
    assert (a is None) == (b is None), f"{label}: one side has no value"
    if a is None:
        return
    assert a.dtype == b.dtype and a.shape == b.shape, (
        f"{label}: {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}"
    )
    bits = _BITS[a.dtype]
    differing = (a.contiguous().view(bits) != b.contiguous().view(bits)).sum().item()
    assert differing == 0, f"{label}: {differing} of {a.numel()} elements differ in bits"


def check_bitwise(
    num_queries,
    blocks,
    tokens,
    *,
    batch=1,
    hidden=HIDDEN,
    partial_dtype=torch.float32,
    grads=(True, True),
    train_query=False,
    autocast=False,
    scale=1.0,
    reference=eager,
    edit=None,
    eps=None,
    need_subnormal=False,
):
    module = _module(num_queries, hidden, train_query)
    if eps is not None:
        module.norm.eps = eps
    block_states, partial = _inputs(blocks, tokens, batch, hidden, partial_dtype, scale, grads)
    if edit is not None:
        with torch.no_grad():
            edit(block_states, partial)
    if need_subnormal:
        _assert_subnormals(block_states, partial)
    probe = torch.randn(num_queries, batch, tokens, hidden, device=DEV)
    label = f"{num_queries}q {blocks}b {batch}x{tokens} h{hidden} {partial_dtype} grads={grads} query={train_query} autocast={autocast} x{scale}"
    got, want = (
        _run(fused, module, block_states, partial, probe, autocast),
        _run(reference, module, block_states, partial, probe, autocast),
    )
    for index, (a, b) in enumerate(zip(got[0], want[0], strict=True)):
        _same_bits(a, b, f"{label}: output {index}")
    for name, a, b in zip(("blocks", "partial", "query"), got[1], want[1], strict=True):
        _same_bits(a, b, f"{label}: {name} gradient")


def check_every_model_shape():
    for num_queries in MODEL_QUERIES:
        for blocks in MODEL_BLOCKS:
            for autocast in (False, True):
                check_bitwise(num_queries, blocks, 130, autocast=autocast)
                check_bitwise(num_queries, blocks, 37, partial_dtype=torch.bfloat16, autocast=autocast)


def check_real_token_counts():
    for tokens in (1024, 4096, 8192):
        for num_queries, blocks in ((3, 8), (1, 8), (3, 4), (1, 1)):
            for autocast in (False, True):
                check_bitwise(num_queries, blocks, tokens, autocast=autocast)
    check_bitwise(3, 8, 32768)
    check_bitwise(1, 3, 32768, partial_dtype=torch.bfloat16, autocast=True)


def check_row_tails_batches_and_widths():
    for tokens in (1, 2, 255, 1025):
        check_bitwise(3, 8, tokens)
    check_bitwise(3, 5, 300, batch=2)
    check_bitwise(1, 6, 129, batch=3, partial_dtype=torch.bfloat16)
    for hidden in (7, 300, 1024, 1100):
        for num_queries in (1, 3):
            check_bitwise(num_queries, 5, 19, hidden=hidden)


def check_grad_requests():
    for grads in ((True, False), (False, True), (False, False)):
        check_bitwise(3, 4, 300, grads=grads)
    check_bitwise(3, 8, 300, train_query=True)
    check_bitwise(1, 2, 300, grads=(False, False), train_query=True)
    check_bitwise(1, 8, 4100, train_query=True, autocast=True)


def check_no_grad_forward():
    module = _module(3)
    block_states, partial = _inputs(8, 1030, grads=(False, False))
    real_apply = kernels._NormalizedStates.apply

    def forbid_apply(*args):
        raise AssertionError("no_grad fast path entered _NormalizedStates.apply")

    kernels._NormalizedStates.apply = forbid_apply
    try:
        for autocast in (False, True):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                got, want = fused(module, block_states, partial), eager(module, block_states, partial)
            for index, (a, b) in enumerate(zip(got, want, strict=True)):
                _same_bits(a, b, f"no_grad output {index} autocast={autocast}")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                got_ng = fused(module, block_states, partial)
                want_ng = eager(module, block_states, partial)
            for index, (a, b) in enumerate(zip(got_ng, want_ng, strict=True)):
                _same_bits(a, b, f"requires_grad=False output {index} autocast={autocast}")
    finally:
        kernels._NormalizedStates.apply = real_apply


def check_message_residual_bitwise():
    cfg = Inkling2LoopTextConfig(
        hidden_size=2304,
        intermediate_size=4608,
        num_attention_heads=18,
        num_key_value_heads=6,
        num_hidden_layers=18,
        loop_layer_index_start=6,
        loop_layer_index_end=12,
        _attn_implementation="eager",
    )
    module = Inkling2LoopMessageAttentionResidual(cfg).to(DEV)
    torch.nn.init.normal_(module.query, std=1.0, generator=torch.Generator(device=DEV).manual_seed(7))
    for blocks in (1, 4, 8):
        for autocast in (False, True):
            block_states, partial = _inputs(blocks, 512, hidden=2304)
            probe = torch.randn(1, 512, 4, 2304, device=DEV)

            def run_msg(use_fused: bool):
                block_states.grad = partial.grad = module.query.grad = None
                saved = kernels.MIN_STACKED_ELEMENTS
                kernels.MIN_STACKED_ELEMENTS = 0 if use_fused else 1 << 60
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                        out = message_fused(module, block_states, partial, 0)
                    (out * probe.to(out.dtype)).sum().backward()
                finally:
                    kernels.MIN_STACKED_ELEMENTS = saved
                return out.detach(), block_states.grad.clone(), partial.grad.clone(), module.query.grad.clone()

            got = run_msg(True)
            want = run_msg(False)
            for label, a, b in zip(("out", "blocks", "partial", "query"), got, want, strict=True):
                _same_bits(a, b, f"message_residual {blocks}b autocast={autocast} {label}")


def check_subnormals():
    """Subnormal bf16 and fp32 states, and states whose squares are subnormal (with a zero ``eps``, so the square
    reaches the result), by bits: a kernel that flushes either to zero changes them."""

    def subnormal_entries(block_states, partial):
        block_states[0, 1, 2, 17] = 1e-39
        block_states[0, 1, 2, 18] = -3e-40
        block_states[0, 6, :, 100:300] = 5e-39
        partial[0, 4, 9] = 1e-39
        partial[0, 5] = -7e-40
        partial[0, 5, :50] = 2e-45

    def square_subnormal(block_states, partial):
        block_states[0, 2, 1, :] = 3e-20
        partial[0, 3, :] = -2e-20

    for partial_dtype in (torch.float32, torch.bfloat16):
        check_bitwise(3, 4, 8, scale=1e-39, partial_dtype=partial_dtype, need_subnormal=True)
        check_bitwise(1, 4, 8, edit=subnormal_entries, partial_dtype=partial_dtype, need_subnormal=True)
        check_bitwise(3, 4, 8, edit=subnormal_entries, partial_dtype=partial_dtype, autocast=True)
        for scale in (3e-20, 1e-20):
            for eps in (0.0, 1e-40):
                check_bitwise(3, 4, 8, scale=scale, eps=eps, partial_dtype=partial_dtype)
        check_bitwise(3, 4, 8, edit=square_subnormal, eps=0.0, partial_dtype=partial_dtype)
    module_inputs = _inputs(4, 8, scale=1e-20)
    _assert_subnormal_squares(*module_inputs)
    check_bitwise(3, 4, 8, scale=1e-20, eps=0.0, need_subnormal=False)


def check_special_values():
    def zero_states(block_states, partial):
        block_states[:, :, 2] = 0
        block_states[:, 3] = 0
        partial[:, 5] = 0

    def with_special(value):
        def edit(block_states, partial):
            block_states[0, 1, 2, 17] = value
            partial[0, 4, 9] = value

        return edit

    check_bitwise(3, 4, 8, scale=0.0)
    check_bitwise(1, 4, 8, scale=0.0)
    check_bitwise(3, 4, 8, edit=zero_states)
    check_bitwise(1, 4, 8, edit=zero_states)
    for scale in (1e-30, 1e-23, 1e-3, 1e12, 1e18, 1e30):
        check_bitwise(3, 4, 8, scale=scale)
        check_bitwise(1, 4, 8, scale=scale, partial_dtype=torch.bfloat16)
    check_subnormals()
    for value in (float("nan"), float("inf"), float("-inf")):
        check_bitwise(3, 4, 8, edit=with_special(value))
        check_bitwise(1, 4, 8, edit=with_special(value))
        check_bitwise(1, 4, 8, edit=with_special(value), partial_dtype=torch.bfloat16, autocast=True)


def check_single_query_attend():
    """Single-query attend matches eager bit-for-bit at both model widths (2304, 4608), with query gradients,
    non-zero NaN payloads, and refuses unsupported shapes (single token row, single state, multi-query, autocast)."""
    nan_bits = torch.tensor([0x7FC01234, 0xFFC00001], dtype=torch.uint32, device=DEV).view(torch.float32)

    def with_nan_payloads(block_states, partial):
        block_states[0, 0, 0, 7] = nan_bits[0].to(block_states.dtype)
        partial[0, 1, 11] = nan_bits[1].to(partial.dtype)

    for hidden in (2304, HIDDEN):
        for train_query in (False, True):
            for grads in ((True, True), (True, False), (False, True)):
                check_bitwise(1, 4, 8, hidden=hidden, grads=grads, train_query=train_query)
            check_bitwise(1, 4, 8, hidden=hidden, train_query=train_query, edit=with_nan_payloads)

    assert not kernels.supports_single_query_attend(
        torch.empty(1, 1, 2, HIDDEN, device=DEV), torch.empty(1, HIDDEN, device=DEV)
    )
    assert not kernels.supports_single_query_attend(
        torch.empty(1, 4, 1, HIDDEN, device=DEV), torch.empty(1, HIDDEN, device=DEV)
    )
    assert not kernels.supports_single_query_attend(
        torch.empty(1, 4, 2, HIDDEN, device=DEV), torch.empty(3, HIDDEN, device=DEV)
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert not kernels.supports_single_query_attend(
            torch.empty(1, 4, 2, HIDDEN, device=DEV), torch.empty(1, HIDDEN, device=DEV)
        )
    with _real_threshold():
        assert not kernels.supports_single_query_attend(
            torch.empty(1, 1024, 3, HIDDEN, device=DEV), torch.empty(1, HIDDEN, device=DEV)
        )
        assert kernels.supports_single_query_attend(
            torch.empty(1, 1024, 4, HIDDEN, device=DEV), torch.empty(1, HIDDEN, device=DEV)
        )


def check_matches_upstream_in_value():
    """The upstream attention path is another call shape, so only its values (not its bits) are compared."""
    for num_queries in MODEL_QUERIES:
        module = _module(num_queries)
        block_states, partial = _inputs(8, 300)
        probe = torch.randn(num_queries, 1, 300, HIDDEN, device=DEV)
        got, want = (
            _run(fused, module, block_states, partial, probe, False),
            _run(upstream, module, block_states, partial, probe, False),
        )
        torch.testing.assert_close(got[0][0], want[0][0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got[1][1], want[1][1], rtol=1e-4, atol=1e-4)


def check_control_sees_a_different_summation_order():
    """Negative control: upstream's attention path runs the matmuls as other cuBLAS calls, and the bit comparison
    must say so."""
    module = _module(3)
    block_states, partial = _inputs(8, 300)
    probe = torch.randn(3, 1, 300, HIDDEN, device=DEV)
    got, want = (
        _run(fused, module, block_states, partial, probe, False),
        _run(upstream, module, block_states, partial, probe, False),
    )
    try:
        _same_bits(got[0][0], want[0][0], "control")
    except AssertionError:
        return
    raise AssertionError("the bit comparison passed two different summation orders")


class _Shell(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(4, 8, dtype=torch.bfloat16)
        config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
        self.blocks = nn.ModuleList([Inkling2BlockAttentionResidual(config, num_queries=q) for q in MODEL_QUERIES])

    def get_input_embeddings(self):
        return self.embed


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(
        len(fn.device_caches[device][0])
        for fn in (
            kernels._states_kernel,
            kernels._scale_kernel,
            kernels._backward_kernel,
            kernels._attend_k1_bwd_kernel,
        )
    )


def check_no_compile_after_the_warm_up():
    """After the warm-up, every dtype pair of states, under and without autocast, with each combination of inputs
    asking for a gradient, launches without a compile; the embeddings' dtype (here fp32, as with fp32 master weights)
    changes nothing."""
    shell = _Shell().to(DEV)
    shell.embed.to(torch.float32)
    for fn in (kernels._states_kernel, kernels._scale_kernel, kernels._backward_kernel, kernels._attend_k1_bwd_kernel):
        fn.device_caches.clear()
    assert _compiled_binaries() == 0
    _warm_block_residual_kernels(shell)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for blocks_dtype, partial_dtype in itertools.product((torch.bfloat16, torch.float32), repeat=2):
        for blocks in (1, 5, 8):
            for tokens in (1, 130, 1025):
                for module in shell.blocks:
                    for grads in ((True, True), (True, False), (False, True), (False, False)):
                        for autocast in (False, True):
                            block_states, partial = _inputs(
                                blocks, tokens, partial_dtype=partial_dtype, blocks_dtype=blocks_dtype, grads=grads
                            )
                            probe = torch.randn(module.query.numel() // HIDDEN, 1, tokens, HIDDEN, device=DEV)
                            _run(fused, module, block_states, partial, probe, autocast)
                            assert _compiled_binaries() == warm, (
                                f"{_compiled_binaries() - warm} binaries compiled after the warm-up at "
                                f"{blocks_dtype} / {partial_dtype} grads={grads} autocast={autocast}"
                            )


@contextmanager
def _real_threshold():
    forced_elements = kernels.MIN_STACKED_ELEMENTS
    forced_no_grad_elements = kernels.MIN_NO_GRAD_STACKED_ELEMENTS
    forced_states = kernels.MIN_SINGLE_QUERY_STATES
    kernels.MIN_STACKED_ELEMENTS = DEFAULT_THRESHOLD
    kernels.MIN_NO_GRAD_STACKED_ELEMENTS = DEFAULT_NO_GRAD_THRESHOLD
    kernels.MIN_SINGLE_QUERY_STATES = DEFAULT_SINGLE_QUERY_STATES
    try:
        yield
    finally:
        kernels.MIN_STACKED_ELEMENTS = forced_elements
        kernels.MIN_NO_GRAD_STACKED_ELEMENTS = forced_no_grad_elements
        kernels.MIN_SINGLE_QUERY_STATES = forced_states


def _tokens_for(blocks, stacked_elements, hidden=HIDDEN):
    return stacked_elements // (hidden * (blocks + 1))


def check_size_rule_bits():
    """On both sides of the grad and no-grad thresholds the function's outputs and gradients are the eager function's,
    by bits, with and without gradients, and the kernels run exactly from each threshold up."""
    with _real_threshold():
        assert DEFAULT_THRESHOLD == 6144 * HIDDEN
        assert DEFAULT_NO_GRAD_THRESHOLD == 4096 * HIDDEN
        for blocks in (1, 3, 8):
            for recording, threshold in ((True, DEFAULT_THRESHOLD), (False, DEFAULT_NO_GRAD_THRESHOLD)):
                at = _tokens_for(blocks, threshold) + 1  # the first token count at or above it
                for tokens in (at - 2, at - 1, at, at + 1, 2 * at):
                    block_states, partial = _inputs(blocks, tokens)
                    expected = tokens * (blocks + 1) * HIDDEN >= threshold
                    with torch.set_grad_enabled(recording):
                        assert kernels.supports(block_states, partial) == expected, f"{blocks}b {tokens}: dispatch"
                    if recording:
                        check_bitwise(3, blocks, tokens)
                        check_bitwise(1, blocks, tokens, batch=2, autocast=True)
                    else:
                        check_no_grad_bitwise(blocks, tokens)
            at_ng = _tokens_for(blocks, DEFAULT_NO_GRAD_THRESHOLD) + 1
            for tokens in (at_ng - 1, at_ng):
                bs_ng, p_ng = _inputs(blocks, tokens, grads=(False, False))
                expected = tokens * (blocks + 1) * HIDDEN >= DEFAULT_NO_GRAD_THRESHOLD
                assert kernels.supports(bs_ng, p_ng) == expected, f"nograd_leaves {blocks}b {tokens}: dispatch"


def check_no_grad_bitwise(blocks, tokens):
    module = _module(3)
    block_states, partial = _inputs(blocks, tokens, grads=(False, False))
    with torch.no_grad():
        got, want = fused(module, block_states, partial), eager(module, block_states, partial)
    for index, (a, b) in enumerate(zip(got, want, strict=True)):
        _same_bits(a, b, f"no_grad {blocks}b {tokens} output {index}")


def _median_walls(call_a, call_b, rounds=40, calls=20):
    """Median seconds per call of two callables, warm, measured alternately round by round so drift on a shared
    machine hits both."""
    for _ in range(10):
        call_a()
        call_b()
    torch.cuda.synchronize()
    times = ([], [])
    for _ in range(rounds):
        for call, bucket in ((call_a, times[0]), (call_b, times[1])):
            start = time.perf_counter()
            for _ in range(calls):
                call()
            torch.cuda.synchronize()
            bucket.append((time.perf_counter() - start) / calls)
    return statistics.median(times[0]), statistics.median(times[1])


def check_size_rule_wall_time():
    """Just above the threshold, the function takes no more wall time than the eager function (median of 40 alternating rounds of 20
    warm calls, 5% tolerance), forward under ``no_grad`` and forward with backward."""
    with _real_threshold():
        for num_queries, blocks in ((1, 1), (3, 1), (1, 3), (3, 3), (1, 7), (3, 7)):
            module = _module(num_queries)
            probe = None

            def forward_only(forward):
                def call():
                    with torch.no_grad():
                        forward(module, block_states, partial)

                return call

            def forward_backward(forward):
                return lambda: _run(forward, module, block_states, partial, probe, False)

            for name, make, threshold in (
                ("forward", forward_only, DEFAULT_NO_GRAD_THRESHOLD),
                ("forward+backward", forward_backward, DEFAULT_THRESHOLD),
            ):
                tokens = _tokens_for(blocks, threshold) + 1
                block_states, partial = _inputs(blocks, tokens)
                probe = torch.randn(num_queries, 1, tokens, HIDDEN, device=DEV)
                with torch.set_grad_enabled(make is forward_backward):
                    assert kernels.supports(block_states, partial)
                eager_wall, fused_wall = _median_walls(make(eager), make(fused))
                log(
                    f"  wall {name} {num_queries}q {blocks}b {tokens} tokens: fused {fused_wall * 1e6:.0f} us, "
                    f"eager {eager_wall * 1e6:.0f} us, ratio {fused_wall / eager_wall:.3f}"
                )
                assert fused_wall <= WALL_TOLERANCE * eager_wall, (
                    f"{name} {num_queries}q {blocks}b {tokens} tokens: {fused_wall * 1e6:.0f} us against eager's "
                    f"{eager_wall * 1e6:.0f} us"
                )


def _held_and_peak(forward, layers):
    """Bytes still allocated after the forward of a stack of layers (no checkpointing: every layer's autograd state
    lives until the backward) and the peak over forward and backward, above what the inputs hold."""
    modules, inputs = layers
    for block_states, partial in inputs:
        block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    loss = 0
    for module, (block_states, partial) in zip(modules, inputs, strict=True):
        outputs = forward(module, block_states, partial)
        loss = loss + torch.stack(outputs).float().sum()
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base
    loss.backward()
    torch.cuda.synchronize()
    return held, torch.cuda.max_memory_allocated() - base


def check_memory_without_checkpointing():
    """A stack of layers, no checkpointing: the fused function holds no more after the forward, and peaks no higher,
    than the eager function."""
    layer_count, blocks, tokens = 13, 5, 2048
    modules = [_module(3 if i % 6 == 5 else 1) for i in range(layer_count)]
    inputs = [_inputs(blocks, tokens) for _ in range(layer_count)]
    # One run of each to settle the allocator and the compiled kernels, then the measured pair.
    _held_and_peak(eager, (modules, inputs))
    _held_and_peak(fused, (modules, inputs))
    eager_held, eager_peak = _held_and_peak(eager, (modules, inputs))
    fused_held, fused_peak = _held_and_peak(fused, (modules, inputs))
    gib = 2**30
    log(
        f"  memory {layer_count} layers {blocks}b {tokens} tokens: held fused {fused_held / gib:.3f} GiB, eager "
        f"{eager_held / gib:.3f} GiB; peak fused {fused_peak / gib:.3f} GiB, eager {eager_peak / gib:.3f} GiB"
    )
    assert fused_held <= eager_held, f"held after the forward: fused {fused_held} bytes, eager {eager_held}"
    assert fused_peak <= eager_peak, f"peak: fused {fused_peak} bytes, eager {eager_peak}"


def check_torch_compile_runs_the_eager_function():
    """Under ``torch.compile`` the function takes the eager path and does not raise: the kernels' entry is patched to
    raise (and does, called outside the compile), the compiled wrapper runs, and it returns the compiled eager
    function's bits (values, if two compiled graphs of the same function differ in bits)."""
    module = _module(3)
    module_one = _module(1)
    block_states, partial = _inputs(5, 300)
    probe = torch.randn(3, 1, 300, HIDDEN, device=DEV)
    assert kernels.supports(block_states, partial)
    calls = []
    real_norm = kernels.normalized_states
    real_attend = kernels.attend_single_query

    def refuse(*args):
        calls.append(args)
        raise AssertionError("the fused entry was called")

    kernels.normalized_states = refuse
    kernels.attend_single_query = refuse
    try:
        try:
            fused(module, block_states, partial)
        except AssertionError:
            pass
        else:
            raise AssertionError("the patched entry is not on the fused path outside the compile")
        try:
            with torch.no_grad():
                eager(module_one, block_states, partial)
                fused(module_one, block_states, partial)
        except AssertionError:
            pass
        else:
            raise AssertionError("attend_single_query is not on the nq=1 fused path outside the compile")
        calls.clear()

        def wrapper(forward, target_module=module):
            def call(block_states, partial):
                return torch.stack(forward(target_module, block_states, partial))

            return torch.compile(call)

        got = wrapper(fused)(block_states, partial)
        (got * probe).sum().backward()
        want = wrapper(eager)(block_states, partial)
        got_one = wrapper(fused, module_one)(block_states, partial)
        got_one.sum().backward()
    finally:
        kernels.normalized_states = real_norm
        kernels.attend_single_query = real_attend
    assert not calls, "the fused entry was called under torch.compile"
    assert block_states.grad is not None and partial.grad is not None
    if not torch.equal(got, want):
        log("  note: two compiled graphs of the eager function differ in bits; comparing values")
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)


@gpu_test_main(exact_world_size=1, prefix="block_residual_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    kernels.MIN_STACKED_ELEMENTS = 0
    kernels.MIN_NO_GRAD_STACKED_ELEMENTS = 0
    kernels.MIN_SINGLE_QUERY_STATES = 0
    for name, fn in (
        ("every_model_shape", check_every_model_shape),
        ("real_token_counts", check_real_token_counts),
        ("row_tails_batches_and_widths", check_row_tails_batches_and_widths),
        ("grad_requests", check_grad_requests),
        ("no_grad_forward", check_no_grad_forward),
        ("message_residual_bitwise", check_message_residual_bitwise),
        ("special_values", check_special_values),
        ("single_query_attend", check_single_query_attend),
        ("matches_upstream_in_value", check_matches_upstream_in_value),
        ("control_sees_a_different_summation_order", check_control_sees_a_different_summation_order),
        ("no_compile_after_the_warm_up", check_no_compile_after_the_warm_up),
        ("size_rule_bits", check_size_rule_bits),
        ("size_rule_wall_time", check_size_rule_wall_time),
        ("memory_without_checkpointing", check_memory_without_checkpointing),
        ("torch_compile_runs_the_eager_function", check_torch_compile_runs_the_eager_function),
    ):
        record_check(checks, name, fn)
    return {"checks": checks}


if __name__ == "__main__":
    run()
