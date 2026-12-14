"""Self-contained adapter exposing all 5 Cobalt v49 environments without external dependencies."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from halo.environments.tasks.cobalt_v49.envs_v49_causal_minimal_counterfactual import (
    CAUSAL_MINIMAL_COUNTERFACTUAL_V49_TOOLS,
    CausalMinimalCounterfactualV49Env,
    causal_minimal_counterfactual_v49_lab_reference_policy,
)
from halo.environments.tasks.cobalt_v49.envs_v49_composed_contract_variation import (
    COMPOSED_CONTRACT_VARIATION_V49_TOOLS,
    ComposedContractVariationV49Env,
    composed_contract_variation_v49_lab_reference_policy,
)
from halo.environments.tasks.cobalt_v49.envs_v49_invariant_metamorphic_dsl import (
    INVARIANT_METAMORPHIC_DSL_V49_TOOLS,
    InvariantMetamorphicDslV49Env,
    invariant_metamorphic_dsl_v49_lab_reference_policy,
)
from halo.environments.tasks.cobalt_v49.envs_v49_logic_composed_holdout import (
    LOGIC_COMPOSED_HOLDOUT_V49_TOOLS,
    LogicInvariantComposedHoldoutV49Env,
    logic_invariant_composed_holdout_v49_reference_policy,
)
from halo.environments.tasks.cobalt_v49.envs_v49_logic_contract_witness import (
    LOGIC_CONTRACT_WITNESS_V49_TOOLS,
    LogicContractWitnessV49Env,
    logic_contract_witness_v49_lab_reference_policy,
)

V49_TRAIN_ENV_NAMES: tuple[str, ...] = (
    "logic_contract_witness_v49_lab",
    "composed_contract_variation_v49_lab",
    "invariant_metamorphic_dsl_v49_lab",
    "causal_minimal_counterfactual_v49_lab",
)

V49_HOLDOUT_ENV_NAMES: tuple[str, ...] = ("logic_invariant_composed_holdout_v49",)

V49_ENV_NAMES: tuple[str, ...] = V49_TRAIN_ENV_NAMES + V49_HOLDOUT_ENV_NAMES

_INFRA_REASON_PREFIXES: tuple[str, ...] = (
    "infra_missing_toolchain:",
    "infra_error:",
    "inference_error:",
)

_ENV_SPECS: dict[str, tuple[type[Any], Sequence[dict[str, Any]], str, Callable[[], Any]]] = {
    "logic_contract_witness_v49_lab": (
        LogicContractWitnessV49Env,
        LOGIC_CONTRACT_WITNESS_V49_TOOLS,
        "submit_logic_verdict",
        logic_contract_witness_v49_lab_reference_policy,
    ),
    "composed_contract_variation_v49_lab": (
        ComposedContractVariationV49Env,
        COMPOSED_CONTRACT_VARIATION_V49_TOOLS,
        "submit_composition_audit",
        composed_contract_variation_v49_lab_reference_policy,
    ),
    "invariant_metamorphic_dsl_v49_lab": (
        InvariantMetamorphicDslV49Env,
        INVARIANT_METAMORPHIC_DSL_V49_TOOLS,
        "submit_invariant_dsl",
        invariant_metamorphic_dsl_v49_lab_reference_policy,
    ),
    "causal_minimal_counterfactual_v49_lab": (
        CausalMinimalCounterfactualV49Env,
        CAUSAL_MINIMAL_COUNTERFACTUAL_V49_TOOLS,
        "submit_causal_ablation",
        causal_minimal_counterfactual_v49_lab_reference_policy,
    ),
    "logic_invariant_composed_holdout_v49": (
        LogicInvariantComposedHoldoutV49Env,
        LOGIC_COMPOSED_HOLDOUT_V49_TOOLS,
        "submit_holdout_investigation",
        logic_invariant_composed_holdout_v49_reference_policy,
    ),
}


def classify_episode_outcome(
    info: Mapping[str, Any] | None,
    *,
    passed: bool | None = None,
    reward: float | None = None,
) -> dict[str, Any]:
    """Canonically classify an episode outcome matching Halo/Cobalt binary RLVR rules."""
    d = dict(info) if isinstance(info, Mapping) else {}
    raw_oc = str(d.get("outcome_class") or "").strip()
    reason = str(d.get("reason") or "")

    if raw_oc == "evaluator_exception" or reason.startswith("evaluator_exception:"):
        return {
            "outcome_class": "evaluator_exception",
            "infra_error": True,
            "infra_timeout": False,
            "exclude_from_rl": True,
        }

    infra_to = bool(d.get("infra_timeout"))
    if (
        raw_oc == "infra_failure"
        or bool(d.get("infra_error"))
        or infra_to
        or reason.startswith(_INFRA_REASON_PREFIXES)
    ):
        return {
            "outcome_class": "infra_failure",
            "infra_error": True,
            "infra_timeout": infra_to,
            "exclude_from_rl": True,
        }

    explicit_passed = passed if passed is not None else d.get("passed")
    if explicit_passed is False:
        return {
            "outcome_class": "task_failure",
            "infra_error": False,
            "infra_timeout": False,
            "exclude_from_rl": False,
        }
    eff_passed = bool(explicit_passed) if explicit_passed is not None else False
    if reward is not None:
        try:
            eff_reward = float(reward)
        except (TypeError, ValueError):
            eff_reward = 0.0
    else:
        raw_rew = d.get("reward", 0.0)
        try:
            eff_reward = float(raw_rew if raw_rew is not None else 0.0)
        except (TypeError, ValueError):
            eff_reward = 0.0

    if eff_passed or (explicit_passed is None and eff_reward > 0.0):
        return {
            "outcome_class": "task_success",
            "infra_error": False,
            "infra_timeout": False,
            "exclude_from_rl": False,
        }

    return {
        "outcome_class": "task_failure",
        "infra_error": False,
        "infra_timeout": False,
        "exclude_from_rl": False,
    }


def _enum_contains(val: Any, enum_vals: Sequence[Any]) -> bool:
    val_is_bool = isinstance(val, bool)
    return any(isinstance(ev, bool) == val_is_bool and val == ev for ev in enum_vals)


def _matches_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return val is None
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return True


def _validate_json_schema_value(val: Any, schema: Mapping[str, Any], path: str) -> str | None:
    raw_type = schema.get("type")
    if raw_type is not None:
        if isinstance(raw_type, str):
            allowed_types: tuple[str, ...] = (raw_type,)
        elif isinstance(raw_type, (list, tuple)):
            allowed_types = tuple(str(t) for t in raw_type)
        else:
            allowed_types = ()
        if allowed_types and not any(_matches_json_type(val, t) for t in allowed_types):
            return f"parameter '{path}' expected type {raw_type!r}, got {type(val).__name__}"

    if "enum" in schema and isinstance(schema["enum"], (list, tuple)) and not _enum_contains(val, schema["enum"]):
        return f"parameter '{path}' value {val!r} not in enum {list(schema['enum'])!r}"

    if isinstance(val, list) and isinstance(schema.get("items"), Mapping):
        item_schema = schema["items"]
        for idx, elem in enumerate(val):
            err = _validate_json_schema_value(elem, item_schema, f"{path}[{idx}]")
            if err is not None:
                return err

    if isinstance(val, dict):
        sub_props = schema.get("properties")
        if isinstance(sub_props, Mapping):
            for sub_k, sub_v in val.items():
                if sub_k in sub_props and isinstance(sub_props[sub_k], Mapping):
                    err = _validate_json_schema_value(sub_v, sub_props[sub_k], f"{path}.{sub_k}")
                    if err is not None:
                        return err
    return None


class V49EnvAdapter:
    """OpenAI-tool-compatible multi-turn wrapper matching Cobalt's ``AgentEnvAdapter`` contract."""

    def __init__(
        self,
        env_name: str,
        seed_or_task_id: int | str,
        *,
        env_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if env_name not in _ENV_SPECS:
            raise ValueError(f"Unknown v49 environment {env_name!r}; valid={tuple(sorted(_ENV_SPECS))}")
        self.env_name = env_name
        self.seed_or_task_id = seed_or_task_id
        self.env_kwargs: dict[str, Any] = dict(env_kwargs or {})

        seed = int(seed_or_task_id)
        env_cls, tools_spec, terminal_tool, _pol_fn = _ENV_SPECS[env_name]
        accepted = set(inspect.signature(env_cls.__init__).parameters) - {"self", "seed"}
        fwd_kw = {k: v for k, v in self.env_kwargs.items() if k in accepted}
        self._env = env_cls(seed, **fwd_kw)
        self.tools = [dict(t) for t in tools_spec]
        self.terminal_tool = terminal_tool
        self.task_id = f"agent_{env_name}_{seed:05d}"
        self.family = f"agent_{env_name}"
        self.max_turns = int(getattr(self._env, "max_turns", 18) or 18)

        self.step_count: int = 0
        self._invalid_tool_steps: int = 0
        self._done: bool = False
        self._terminal_result: dict[str, Any] | None = None

    def tools_spec(self) -> list[dict[str, Any]]:
        """Return a shallow copy of the declared OpenAI function-calling tool schemas."""
        return [dict(t) for t in self.tools]

    def reset(self) -> str:
        """Reset episode counters and return the initial environment prompt."""
        self.step_count = 0
        self._invalid_tool_steps = 0
        self._done = False
        self._terminal_result = None
        return str(self._env.reset())

    def close(self) -> None:
        """Close the underlying environment instance."""
        close_fn = getattr(self._env, "close", None)
        if callable(close_fn):
            close_fn()

    def _stamp_terminal_info(self, info_out: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(info_out)
        classified = classify_episode_outcome(out)
        out["outcome_class"] = classified["outcome_class"]
        out["infra_error"] = classified["infra_error"]
        out["infra_timeout"] = classified["infra_timeout"]
        if classified["exclude_from_rl"]:
            out["reward"] = 0.0
            out["passed"] = False
        else:
            out["passed"] = bool(out.get("passed"))
            out["reward"] = 1.0 if out["passed"] else 0.0
        out["turns"] = max(int(out.get("turns", 0) or 0), self.step_count)
        if "queries" not in out:
            out["queries"] = int(getattr(self._env, "queries", 0) or 0)
        return out

    def _validate_tool_call(self, name: Any, args: Any) -> tuple[str | None, dict[str, Any] | None, str | None]:
        spec_by_name: dict[str, Mapping[str, Any]] = {}
        for t in self.tools_spec():
            if isinstance(t, Mapping) and isinstance(t.get("function"), Mapping):
                fn = t["function"]
                if isinstance(fn.get("name"), str):
                    spec_by_name[fn["name"]] = fn

        if not isinstance(name, str) or name not in spec_by_name:
            return None, None, f"unknown tool {name!r}; declared={sorted(spec_by_name.keys())}"

        if isinstance(args, Mapping):
            parsed_args = dict(args)
        elif isinstance(args, str):
            try:
                decoded = json.loads(args)
            except ValueError as exc:
                return name, None, f"arguments JSON decode failed: {exc}"
            if not isinstance(decoded, dict):
                return name, None, f"arguments JSON must decode to object, got {type(decoded).__name__}"
            parsed_args = decoded
        else:
            return name, None, f"arguments must be a dict or JSON object string, got {type(args).__name__}"

        params = spec_by_name[name].get("parameters")
        if isinstance(params, Mapping):
            required = params.get("required") or []
            props = params.get("properties") or {}
            if isinstance(required, (list, tuple)):
                for req_k in required:
                    if req_k not in parsed_args:
                        return name, None, f"missing required parameter {req_k!r}"
            if isinstance(props, Mapping):
                for k, v in parsed_args.items():
                    if k in props and isinstance(props[k], Mapping):
                        err = _validate_json_schema_value(v, props[k], str(k))
                        if err is not None:
                            return name, None, err

        return name, parsed_args, None

    def step_action(self, action: Mapping[str, Any]) -> tuple[str, bool, dict[str, Any]]:
        """Execute a raw action mapping against the underlying environment."""
        if self._done and self._terminal_result is not None:
            return json.dumps(self._terminal_result, sort_keys=True), True, dict(self._terminal_result)

        self.step_count += 1
        if self._invalid_tool_steps > 0 and self.step_count > self.max_turns:
            term_info = self._stamp_terminal_info(
                {
                    "reward": 0.0,
                    "passed": False,
                    "reason": "max_steps_exceeded",
                    "outcome_class": "task_failure",
                    "infra_error": False,
                    "infra_timeout": False,
                    "turns": self.step_count,
                    "queries": int(getattr(self._env, "queries", 0) or 0),
                }
            )
            self._done = True
            self._terminal_result = dict(term_info)
            return json.dumps(term_info, sort_keys=True), True, term_info

        action_dict = dict(action) if isinstance(action, Mapping) else {"op": "__invalid__"}
        try:
            obs, done, info = self._env.step(action_dict)
        except Exception as exc:
            exc_type = type(exc).__name__
            term_info = self._stamp_terminal_info(
                {
                    "passed": False,
                    "reward": 0.0,
                    "reason": f"evaluator_exception:{exc_type}",
                    "outcome_class": "evaluator_exception",
                    "infra_error": True,
                    "infra_timeout": False,
                    "exception_type": exc_type,
                    "exception_msg": str(exc)[:300],
                    "turns": self.step_count,
                    "queries": int(getattr(self._env, "queries", 0) or 0),
                }
            )
            self._done = True
            self._terminal_result = dict(term_info)
            return json.dumps(term_info, sort_keys=True), True, term_info

        res_obj = getattr(self._env, "result", None)
        info_dict = dict(info) if isinstance(info, Mapping) else {}
        if isinstance(res_obj, Mapping):
            info_out = {**info_dict, **dict(res_obj)} if bool(done) else dict(res_obj)
        else:
            info_out = info_dict

        if bool(done):
            info_out = self._stamp_terminal_info(info_out)
            self._done = True
            self._terminal_result = dict(info_out)
        return str(obs), bool(done), info_out

    def step_tool_call(self, name: Any, args: Any) -> tuple[str, bool, dict[str, Any]]:
        """Validate and execute one OpenAI-style tool invocation."""
        if self._done and self._terminal_result is not None:
            return json.dumps(self._terminal_result, sort_keys=True), True, dict(self._terminal_result)

        clean_name, clean_args, err_detail = self._validate_tool_call(name, args)
        if err_detail is not None or clean_name is None or clean_args is None:
            self.step_count += 1
            self._invalid_tool_steps += 1
            tool_label = name if isinstance(name, str) else repr(name)
            payload: dict[str, Any] = {
                "ok": False,
                "error": "invalid_tool_args",
                "tool": tool_label,
                "detail": err_detail or "invalid tool call",
            }
            if self.step_count >= self.max_turns:
                payload["reason"] = "max_steps_exceeded"
                term_info = self._stamp_terminal_info(
                    {
                        "reward": 0.0,
                        "passed": False,
                        "reason": "max_steps_exceeded",
                        "outcome_class": "task_failure",
                        "infra_error": False,
                        "infra_timeout": False,
                        "turns": self.step_count,
                        "queries": int(getattr(self._env, "queries", 0) or 0),
                    }
                )
                self._done = True
                self._terminal_result = dict(term_info)
                return json.dumps(payload, sort_keys=True), True, term_info
            return (
                json.dumps(payload, sort_keys=True),
                False,
                {
                    "turns": self.step_count,
                    "queries": int(getattr(self._env, "queries", 0) or 0),
                    "invalid_tool_args": True,
                },
            )

        return self.step_action({"op": str(clean_name), **dict(clean_args)})

    step_tool = step_tool_call

    def get_result(self) -> dict[str, Any]:
        """Return canonicalized terminal outcome metadata."""
        if self._terminal_result is not None:
            return dict(self._terminal_result)
        res = getattr(self._env, "result", None)
        if not isinstance(res, Mapping):
            return self._stamp_terminal_info(
                {
                    "reward": 0.0,
                    "reason": "incomplete",
                    "passed": False,
                    "turns": max(self.step_count, int(getattr(self._env, "turns", 0) or 0)),
                    "queries": int(getattr(self._env, "queries", 0) or 0),
                    "infra_timeout": False,
                }
            )
        out = dict(res)
        out["reward"] = float(out.get("reward", 0.0))
        out["reason"] = str(out.get("reason") or ("ok" if out.get("reward") == 1.0 else "failed"))
        out["turns"] = max(self.step_count, int(out.get("turns", getattr(self._env, "turns", 0)) or 0))
        out["queries"] = int(out.get("queries", getattr(self._env, "queries", 0) or 0))
        out["infra_timeout"] = bool(out.get("infra_timeout", False))
        return self._stamp_terminal_info(out)


AgentEnvAdapter = V49EnvAdapter

__all__ = [
    "V49_ENV_NAMES",
    "V49_HOLDOUT_ENV_NAMES",
    "V49_TRAIN_ENV_NAMES",
    "AgentEnvAdapter",
    "V49EnvAdapter",
    "causal_minimal_counterfactual_v49_lab_reference_policy",
    "classify_episode_outcome",
    "composed_contract_variation_v49_lab_reference_policy",
    "invariant_metamorphic_dsl_v49_lab_reference_policy",
    "logic_contract_witness_v49_lab_reference_policy",
    "logic_invariant_composed_holdout_v49_reference_policy",
]
