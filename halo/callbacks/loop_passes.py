"""The pass count of a looped model, drawn once per optimizer step from ``(seed, global_step)`` and set on the text
config for that step's forwards, plus the count of message tensors that took a gradient. The configured count is
restored at every step's end, so a save never records a drawn one."""

import math
import random
from dataclasses import dataclass
from typing import Literal, get_args

import torch
from torch.distributed.tensor import DTensor
from transformers import TrainerCallback

from halo.models.introspection.config_access import text_config
from halo.models.introspection.loops import is_looped
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import rank_max

ScheduleKind = Literal["weights", "seq"]

PASSES_LOG_KEY = "loop/passes"
MESSAGE_GRAD_LOG_KEY = "loop/message_grad_tensors"

_MESSAGE_GATE_SUFFIX = "_message_gate"
_MESSAGE_INPUT_ATTR = "message_input"
_GRAMMAR = "'weights:w1,w2,...' (relative weights of 1, 2, ... passes) or 'seq:p1,p2,...' (pass counts cycled by step)"


@dataclass(frozen=True)
class PassSchedule:
    kind: ScheduleKind
    values: tuple[float, ...]

    @property
    def max_passes(self) -> int:
        """The highest pass count the schedule can draw."""
        if self.kind == "seq":
            return int(max(self.values))
        return max(index for index, weight in enumerate(self.values, start=1) if weight > 0)

    def passes_at(self, seed: int, step: int) -> int:
        """The pass count of optimizer step ``step`` (the trainer's ``global_step`` before the step runs): a function of
        ``(seed, step)`` alone, so every rank and every resume draws the same."""
        if self.kind == "seq":
            return int(self.values[step % len(self.values)])
        point = random.Random(f"{seed}:{step}").random() * sum(self.values)
        total = 0.0
        for passes, weight in enumerate(self.values, start=1):
            total += weight
            if weight > 0 and point < total:
                return passes
        return self.max_passes


def parse_pass_schedule(spec: str) -> PassSchedule:
    """``spec`` as a schedule; raises ``ValueError`` on a grammar miss, a weight that is negative, non-finite or all zero,
    or a pass count that is not an integer of at least 1."""
    kind, separator, body = spec.strip().partition(":")
    if not separator or kind not in get_args(ScheduleKind):
        raise ValueError(f"loop_pass_schedule must be {_GRAMMAR}, got {spec!r}.")
    items = [item.strip() for item in body.split(",")]
    try:
        values = tuple(float(item) if kind == "weights" else int(item) for item in items)
    except ValueError:
        raise ValueError(f"loop_pass_schedule {spec!r} has an entry that is not a number: use {_GRAMMAR}.") from None
    if kind == "weights":
        if not all(math.isfinite(value) and value >= 0 for value in values) or sum(values) <= 0:
            raise ValueError(f"loop_pass_schedule {spec!r}: weights must be finite, not negative, and not all zero.")
    elif min(values) < 1:
        raise ValueError(f"loop_pass_schedule {spec!r}: a pass count is at least 1.")
    return PassSchedule(kind, values)


def reject_unfit_pass_schedule(schedule: PassSchedule, config) -> None:
    """Refuse a schedule on a model that loops nothing, or one that draws more passes than ``loop_num_passes``, which the
    checkpoint's config sets as its maximum."""
    if not is_looped(config):
        raise ValueError(
            "loop_pass_schedule sets the passes of a looped model, and this checkpoint's config loops nothing "
            "(loop_num_passes is 1 or its span is empty). Remove loop_pass_schedule, or load a looped checkpoint."
        )
    configured = text_config(config).loop_num_passes
    if schedule.max_passes > configured:
        raise ValueError(
            f"loop_pass_schedule draws up to {schedule.max_passes} passes, and the checkpoint's loop_num_passes is "
            f"{configured}. Lower the schedule, or convert the checkpoint with more passes."
        )


def resolve_loop_text_configs(model: torch.nn.Module) -> list:
    """The text config objects the model's modules read ``loop_num_passes`` from, each once; empty for a model whose
    class does not loop."""
    found = {}
    for module in base_transformers_model(model).modules():
        config = getattr(module, "config", None)
        if config is None:
            continue
        text = text_config(config)
        if "loop_num_passes" in vars(text):
            found[id(text)] = text
    return list(found.values())


def apply_loop_passes(model: torch.nn.Module, passes: int) -> None:
    """Set ``loop_num_passes`` on every text config the model's forward reads it from."""
    for config in resolve_loop_text_configs(model):
        config.loop_num_passes = passes


def _message_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """The trainable tensors of the message gates and the message read, in module order (the same on every rank)."""
    return [
        param
        for name, param in base_transformers_model(model).named_parameters()
        if param.requires_grad
        and any(part.endswith(_MESSAGE_GATE_SUFFIX) or part == _MESSAGE_INPUT_ATTR for part in name.split("."))
    ]


def _holds_gradient(param: torch.nn.Parameter) -> torch.Tensor:
    grad = param.grad
    if grad is None:
        return torch.zeros((), dtype=torch.bool, device=param.device)
    local = grad.to_local() if isinstance(grad, DTensor) else grad
    if local.numel() == 0:
        return torch.zeros((), dtype=torch.bool, device=local.device)
    return (local != 0).any()


def count_message_gradients(model: torch.nn.Module) -> int:
    """COLLECTIVE: how many message tensors hold a nonzero gradient on some rank (a sharded tensor's local piece can
    be zero on one rank and not on another)."""
    params = _message_parameters(model)
    if not params:
        return 0
    flags = [_holds_gradient(param) for param in params]
    held = torch.stack([flag.to(flags[0].device) for flag in flags]).to(torch.int64).tolist()
    return sum(rank_max(held))


class LoopPassCallback(TrainerCallback):
    """Draws a step's pass count at ``on_step_begin``, counts the message tensors that took a gradient at
    ``on_pre_optimizer_step``, restores the configured count at ``on_step_end`` and reports both through ``on_log``.
    ``stop_after_step`` saves and ends the run at that step."""

    def __init__(self, schedule: PassSchedule, configured_passes: int, stop_after_step: int | None = None):
        self.schedule = schedule
        self.configured_passes = configured_passes
        self.stop_after_step = stop_after_step
        self._passes = configured_passes
        self._message_gradients = 0
        self._pending: dict[str, int] = {}

    @classmethod
    def for_model(cls, schedule: PassSchedule, model: torch.nn.Module, stop_after_step: int | None = None):
        """The callback with ``model``'s own ``loop_num_passes`` as the count every step ends on."""
        configs = resolve_loop_text_configs(model)
        if not configs:
            raise ValueError(
                "loop_pass_schedule needs a model whose class loops; this model's config has no loop_num_passes."
            )
        return cls(schedule, configs[0].loop_num_passes, stop_after_step)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        reject_unfit_pass_schedule(self.schedule, base_transformers_model(model).config)
        apply_loop_passes(model, self.configured_passes)

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        """COLLECTIVE: one all-reduce that raises on every rank when the ranks drew different counts."""
        passes = self.schedule.passes_at(args.seed, state.global_step)
        high, negated_low = rank_max([passes, -passes])
        if high != -negated_low:
            raise RuntimeError(
                f"The ranks drew different pass counts at step {state.global_step} (this rank {passes}, across ranks "
                f"{-negated_low} to {high}): loop_pass_schedule and seed must match on every rank."
            )
        self._passes = passes
        apply_loop_passes(model, passes)

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        self._message_gradients = count_message_gradients(model)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        apply_loop_passes(model, self.configured_passes)
        self._pending = {PASSES_LOG_KEY: self._passes, MESSAGE_GRAD_LOG_KEY: self._message_gradients}
        if self.stop_after_step is not None and state.global_step == self.stop_after_step:
            control.should_save = True
            control.should_training_stop = True

    def on_train_end(self, args, state, control, model=None, **kwargs):
        apply_loop_passes(model, self.configured_passes)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and self._pending:
            logs.update(self._pending)
            self._pending = {}
