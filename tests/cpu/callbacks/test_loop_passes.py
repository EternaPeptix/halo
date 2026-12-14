#!/usr/bin/env python
""":class:`LoopPassCallback` on the tiny looped Inkling 2: the schedule grammar and its refusals, the draws as a function
of ``(seed, step)`` alone, the layer calls each drawn count makes, the configured count restored at every step's end, the
gradient count and log keys, the stop flags and the cross-rank check."""

from __future__ import annotations

import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from transformers import TrainerControl

import halo.callbacks.loop_passes as loop_passes
from halo.callbacks.loop_passes import (
    MESSAGE_GRAD_LOG_KEY,
    PASSES_LOG_KEY,
    LoopPassCallback,
    PassSchedule,
    apply_loop_passes,
    parse_pass_schedule,
    reject_unfit_pass_schedule,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import (
    TINY_INKLING2_LOOP_TEXT,
    excite_messages,
    tiny_inkling2_config,
    tiny_inkling2_loop_config,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
DEPTH = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
SEED = 42


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _tiny(*, composite: bool = False):
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    return tiny_family_model(family).train()


def _text_config(model):
    return model.config.get_text_config()


def _input_ids() -> torch.Tensor:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    return torch.randint(0, vocab, (1, 24), generator=torch.Generator().manual_seed(1))


class _Run:
    """The events a trainer fires for one optimizer step, in its order, on a model that takes real gradients."""

    def __init__(self, model, callback):
        self.model, self.callback = model, callback
        self.args = SimpleNamespace(seed=SEED)
        self.state = SimpleNamespace(global_step=0)
        self.control = TrainerControl()
        self.layer_calls = 0
        for name, module in model.named_modules():
            if re.search(r"layers\.\d+\.mlp$", name):
                module.register_forward_hook(self._count)
        callback.on_train_begin(self.args, self.state, self.control, model=model)

    def _count(self, *_):
        self.layer_calls += 1

    def step(self) -> tuple[int, dict]:
        """``(decoder-layer calls, the logs of this step)``."""
        self.layer_calls = 0
        self.model.zero_grad(set_to_none=True)
        self.callback.on_step_begin(self.args, self.state, self.control, model=self.model)
        ids = _input_ids()
        self.model(input_ids=ids, labels=ids).loss.backward()
        self.callback.on_pre_optimizer_step(self.args, self.state, self.control, model=self.model)
        self.state.global_step += 1
        self.callback.on_step_end(self.args, self.state, self.control, model=self.model)
        logs = {"loss": 1.0}
        self.callback.on_log(self.args, self.state, self.control, logs=logs)
        return self.layer_calls, logs


def _callback(model, spec: str, stop_after_step: int | None = None) -> LoopPassCallback:
    return LoopPassCallback.for_model(parse_pass_schedule(spec), model, stop_after_step)


def test_the_grammar_reads_weights_and_cycled_counts():
    assert parse_pass_schedule("weights:1,2,6") == PassSchedule("weights", (1.0, 2.0, 6.0))
    assert parse_pass_schedule(" seq: 1, 2,3 ") == PassSchedule("seq", (1, 2, 3))
    assert parse_pass_schedule("weights:1").max_passes == 1
    assert parse_pass_schedule("weights:1,0,0").max_passes == 1
    assert parse_pass_schedule("seq:1,3,2").max_passes == 3


@pytest.mark.parametrize(
    "spec",
    ["", "1,2,3", "weights", "weights:", "mix:1,2", "weights:1,,2", "weights:a,b", "weights:-1,2", "weights:0,0",
     "weights:nan", "weights:inf,1", "seq:0,1", "seq:1.5", "seq:1,x"],
)  # fmt: skip
def test_the_grammar_refuses_a_malformed_schedule(spec):
    with pytest.raises(ValueError, match="loop_pass_schedule"):
        parse_pass_schedule(spec)


def test_a_schedule_is_refused_on_a_model_that_loops_nothing_or_above_its_maximum():
    looped, plain = tiny_inkling2_loop_config(), tiny_inkling2_config()
    reject_unfit_pass_schedule(parse_pass_schedule(f"weights:{','.join('1' * PASSES)}"), looped)
    reject_unfit_pass_schedule(parse_pass_schedule("seq:1"), looped)
    with pytest.raises(ValueError, match="loops nothing"):
        reject_unfit_pass_schedule(parse_pass_schedule("weights:1"), plain)
    with pytest.raises(ValueError, match=f"draws up to {PASSES + 1} passes"):
        reject_unfit_pass_schedule(parse_pass_schedule(f"seq:1,{PASSES + 1}"), looped)
    with pytest.raises(ValueError, match="draws up to"):
        reject_unfit_pass_schedule(parse_pass_schedule(f"weights:{','.join('1' * (PASSES + 1))}"), looped)
    # A zero weight above the maximum draws nothing, so it does not exceed it.
    reject_unfit_pass_schedule(parse_pass_schedule(f"weights:1,1,1,{'0'}"), looped)


def test_the_callback_refuses_a_schedule_the_live_model_cannot_run():
    model = _tiny()
    apply_loop_passes(model, 2)
    callback = _callback(model, "weights:1,2,6")
    assert callback.configured_passes == 2
    with pytest.raises(ValueError, match="draws up to 3 passes"):
        callback.on_train_begin(
            SimpleNamespace(seed=SEED), SimpleNamespace(global_step=0), TrainerControl(), model=model
        )
    with pytest.raises(ValueError, match="loops"):
        LoopPassCallback.for_model(parse_pass_schedule("seq:1"), torch.nn.Linear(2, 2))


def test_a_draw_is_a_function_of_seed_and_step_alone():
    first = parse_pass_schedule("weights:1,2,6")
    draws = [first.passes_at(SEED, step) for step in range(200)]
    assert draws == [parse_pass_schedule("weights:1,2,6").passes_at(SEED, step) for step in range(200)]
    assert draws[57] == first.passes_at(SEED, 57), "a draw must not depend on the draws before it"
    assert draws != [first.passes_at(SEED + 1, step) for step in range(200)]
    assert set(draws) == {1, 2, 3}


def test_the_draws_follow_the_weights_within_two_percent():
    counts = Counter(parse_pass_schedule("weights:1,2,6").passes_at(SEED, step) for step in range(9000))
    for passes, share in ((1, 1 / 9), (2, 2 / 9), (3, 6 / 9)):
        assert abs(counts[passes] / 9000 - share) < 0.02, (passes, counts)
    assert set(Counter(parse_pass_schedule("weights:1").passes_at(SEED, step) for step in range(500))) == {1}
    assert {parse_pass_schedule("weights:0,1").passes_at(SEED, step) for step in range(500)} == {2}


def test_a_cycled_schedule_indexes_by_step():
    schedule = parse_pass_schedule("seq:1,2,3,3,1,2,3,3")
    assert [schedule.passes_at(SEED, step) for step in range(10)] == [1, 2, 3, 3, 1, 2, 3, 3, 1, 2]


@pytest.mark.parametrize("composite", [False, True])
def test_each_step_runs_the_layer_calls_of_its_drawn_count(composite):
    """8 layers, 4 of them looped: 8 + 4 (T - 1) calls. A callback that sets nothing leaves every step at 3 passes."""
    model = _tiny(composite=composite)
    run = _Run(model, _callback(model, "seq:1,2,3,3,1"))
    calls = [run.step()[0] for _ in range(5)]
    assert calls == [DEPTH + (END - START) * (passes - 1) for passes in (1, 2, 3, 3, 1)]


def test_a_logged_step_carries_its_passes_and_the_message_gradient_count():
    model = _tiny()
    excite_messages(model)
    run = _Run(model, _callback(model, "seq:1,2,3,3,1,2,3,3"))
    logged = [run.step()[1] for _ in range(8)]
    assert [log[PASSES_LOG_KEY] for log in logged] == [1, 2, 3, 3, 1, 2, 3, 3]
    gradients = [log[MESSAGE_GRAD_LOG_KEY] for log in logged]
    assert all(
        (count == 0) == (passes == 1) for count, passes in zip(gradients, [1, 2, 3, 3, 1, 2, 3, 3], strict=True)
    )
    assert gradients[1] > 0


def test_the_closing_log_carries_neither_key():
    model = _tiny()
    run = _Run(model, _callback(model, "seq:2"))
    run.step()
    summary = {"train_runtime": 1.0}
    run.callback.on_log(run.args, run.state, run.control, logs=summary)
    assert summary == {"train_runtime": 1.0}


@pytest.mark.parametrize("composite", [False, True])
def test_the_configured_count_is_back_before_any_save(composite, tmp_path):
    """A save after a one-pass step must not write 1 as the model's passes."""
    model = _tiny(composite=composite)
    run = _Run(model, _callback(model, "seq:1,2"))
    for expected in (1, 2):
        run.callback.on_step_begin(run.args, run.state, run.control, model=model)
        assert _text_config(model).loop_num_passes == expected
        run.state.global_step += 1
        run.callback.on_step_end(run.args, run.state, run.control, model=model)
        assert _text_config(model).loop_num_passes == PASSES
        model.config.save_pretrained(tmp_path / str(expected))
        saved = json.loads((tmp_path / str(expected) / "config.json").read_text())
        assert (saved.get("text_config") or saved)["loop_num_passes"] == PASSES


def test_the_run_stops_and_saves_at_the_named_step():
    model = _tiny()
    run = _Run(model, _callback(model, "weights:1,2,6", stop_after_step=3))
    flags = []
    for _ in range(3):
        run.step()
        flags.append((run.control.should_save, run.control.should_training_stop))
    assert flags == [(False, False), (False, False), (True, True)]


def test_no_stop_is_set_without_a_named_step():
    model = _tiny()
    run = _Run(model, _callback(model, "weights:1,2,6"))
    for _ in range(3):
        run.step()
    assert not run.control.should_save and not run.control.should_training_stop


def test_ranks_that_drew_different_counts_raise(monkeypatch):
    model = _tiny()
    run = _Run(model, _callback(model, "seq:2"))
    # What the all-reduce would return when a peer drew 1 where this rank drew 2: max 2, max of the negations -1.
    monkeypatch.setattr(loop_passes, "rank_max", lambda values: [2, -1])
    with pytest.raises(RuntimeError, match="different pass counts at step 0"):
        run.callback.on_step_begin(run.args, run.state, run.control, model=model)


def test_a_resume_draws_the_step_it_resumes_at():
    model = _tiny()
    run = _Run(model, _callback(model, "seq:1,2,3"))
    run.state.global_step = 4
    assert run.step()[1][PASSES_LOG_KEY] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
