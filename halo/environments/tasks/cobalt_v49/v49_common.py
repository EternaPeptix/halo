"""Shared hardened sandbox, strict JSON helpers, and restricted invariant DSL for v49 environments.

All v49 Logic-Bug & Invariant-Discovery environments share:
  - Strict JSON validation (rejecting non-finite floats, >128-bit ints, bool-as-int confusion,
    lone surrogates, deep nesting, and resource bombs).
  - Canonical JSON equality (`True != 1`).
  - Hardened Python 3.13 subprocess sandbox prelude (read-only workspace protection,
    `_ALLOW_ROOTS` confinement, `dir_fd` blocking, and `sys.addaudithook`).
  - Pure-Python side-effect-free restricted JSON-AST expression evaluator (`eval_dsl_expr`)
    for grading actor-proposed invariants and metamorphic relations without host `eval`/`exec`.
  - Zero bare host `open`/`exec`/`eval`/`compile`/`__import__` calls.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from halo.environments.tasks.cobalt_v49.v40_common import (
    V40_DEFAULT_PY_TIMEOUT_S,
    V40_MAX_TOOL_CHARS,
    run_bounded_python_subprocess,
    truncate_tool_output,
)

V49_MAX_JSON_BYTES: int = 32768
V49_MAX_JSON_NODES: int = 4096
V49_MAX_JSON_DEPTH: int = 24
V49_MAX_INT_BITS: int = 128
V49_MAX_CODE_CHARS: int = 16000
V49_MAX_DSL_NODES: int = 180
V49_MAX_DSL_DEPTH: int = 14
V49_MAX_DSL_STEPS: int = 4000


def v49_seed_rng(seed: int, salt: str) -> random.Random:
    """Deterministic SHA-256 seeded RNG isolated from global random state."""
    digest = hashlib.sha256(f"v49:{salt}:{int(seed)}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


def is_strict_int(value: Any, low: int | None = None, high: int | None = None) -> bool:
    """True iff value is an exact int (never bool) within optional [low, high]."""
    if type(value) is not int:
        return False
    if low is not None and value < low:
        return False
    return not (high is not None and value > high)


def has_lone_surrogate(text: Any) -> bool:
    """Reject UTF-16 lone surrogates in strings."""
    if not isinstance(text, str):
        return False
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def canonical_json(value: Any) -> str:
    """Canonical strict JSON serialization preserving bool vs int distinction."""
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def json_same(left: Any, right: Any) -> bool:
    """Strict structural JSON equality where True != 1 and False != 0."""
    try:
        check_strict_json(left)
        check_strict_json(right)
        return canonical_json(left) == canonical_json(right)
    except (TypeError, ValueError, RecursionError):
        return False


def check_strict_json(
    value: Any,
    *,
    max_bytes: int = V49_MAX_JSON_BYTES,
    max_nodes: int = V49_MAX_JSON_NODES,
    max_depth: int = V49_MAX_JSON_DEPTH,
    max_int_bits: int = V49_MAX_INT_BITS,
) -> None:
    """Raise ValueError on non-JSON, non-finite, lone-surrogate, or oversized payloads."""
    nodes = 0
    str_chars = 0

    def visit(item: Any, depth: int) -> None:
        nonlocal nodes, str_chars
        nodes += 1
        if depth > max_depth or nodes > max_nodes:
            raise ValueError("json_depth_or_node_limit_exceeded")
        if item is None or type(item) is bool:
            return
        if type(item) is int:
            if item.bit_length() > max_int_bits:
                raise ValueError("json_integer_too_large")
            return
        if type(item) is float:
            if not math.isfinite(item):
                raise ValueError("json_non_finite_float")
            return
        if type(item) is str:
            if has_lone_surrogate(item):
                raise ValueError("json_lone_surrogate")
            str_chars += len(item)
            if str_chars > max_bytes:
                raise ValueError("json_aggregate_string_limit_exceeded")
            return
        if type(item) is list:
            for child in item:
                visit(child, depth + 1)
            return
        if type(item) is dict:
            for k, child in item.items():
                if type(k) is not str:
                    raise ValueError("json_non_string_key")
                visit(k, depth + 1)
                visit(child, depth + 1)
            return
        raise ValueError("value_is_not_strict_json")

    visit(value, 0)
    encoded = canonical_json(value).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError("json_byte_limit_exceeded")


def at_json_path(obj: Any, path: Any) -> Any:
    """Resolve a strict JSON path (list of str keys and non-bool int indices)."""
    if type(path) is not list or len(path) > 24:
        raise ValueError("invalid_json_path")
    cur = obj
    for key in path:
        if (
            type(cur) is dict
            and type(key) is str
            and key in cur
            or type(cur) is list
            and type(key) is int
            and 0 <= key < len(cur)
        ):
            cur = cur[key]
        else:
            raise ValueError("json_path_not_found")
    return cur


def first_json_difference(
    observed: Any,
    expected: Any,
    prefix: list[str | int] | None = None,
) -> dict[str, Any]:
    """Locate the first deterministic JSON path where observed != expected."""
    cur_prefix: list[str | int] = [] if prefix is None else list(prefix)
    if json_same(observed, expected):
        raise ValueError("no_semantic_difference")
    if type(observed) is dict and type(expected) is dict and observed.keys() == expected.keys():
        for k in sorted(expected.keys()):
            if not json_same(observed[k], expected[k]):
                return first_json_difference(observed[k], expected[k], cur_prefix + [k])
    if type(observed) is list and type(expected) is list and len(observed) == len(expected):
        for idx, (lhs, rhs) in enumerate(zip(observed, expected, strict=False)):
            if not json_same(lhs, rhs):
                return first_json_difference(lhs, rhs, cur_prefix + [idx])
    return {
        "path": cur_prefix,
        "observed": copy.deepcopy(observed),
        "expected": copy.deepcopy(expected),
    }


def make_v49_sandbox_prelude(protected_files: Sequence[str] = ()) -> str:
    """Hardened Python 3.13 audit-hook sandbox prelude for v49 `run_python` tool calls."""
    prot_literal = repr(tuple(str(p) for p in protected_files))
    return (
        "def _v49_sbx():\n"
        "    import os as _v49_o, sys as _v49_s\n"
        "    _ws = _v49_o.path.realpath(_v49_o.getcwd())\n"
        "    _allow_r = [_ws]\n"
        "    for _c in (_v49_s.prefix, _v49_s.base_prefix, _v49_s.exec_prefix, *_v49_s.path):\n"
        "        if _c and isinstance(_c, str):\n"
        "            _rp = _v49_o.path.realpath(_c)\n"
        "            if (\n"
        "                _rp and _rp != '/' and not _ws.startswith(_rp + _v49_o.sep)\n"
        "                and 'posttrain_data_pipeline' not in _rp\n"
        "                and 'posttrain_pipe' not in _rp\n"
        "                and 'ernie55-engram' not in _rp\n"
        "                and 'logic_bug_rl' not in _rp\n"
        "                and not _v49_o.path.exists(_v49_o.path.join(_rp, 'posttrain_pipe'))\n"
        "            ):\n"
        "                _allow_r.append(_rp)\n"
        "    _allow_r = tuple(dict.fromkeys(_allow_r))\n"
        "    _sep = _v49_o.sep\n"
        "    _in = lambda _p, _r: _p == _r or _p.startswith(_r + _sep)\n"
        "    _clean_p = []\n"
        "    for _pe in list(_v49_s.path):\n"
        "        if not _pe:\n"
        "            _clean_p.append(_ws)\n"
        "            continue\n"
        "        _rp = _v49_o.path.realpath(_pe)\n"
        "        if any(_in(_rp, _r) for _r in _allow_r):\n"
        "            _clean_p.append(_rp)\n"
        "    _v49_s.path[:] = _clean_p\n"
        "    _v49_o.environ.clear()\n"
        "    _v49_o.environ.update({\n"
        "        'PATH': '/usr/bin:/bin', 'HOME': _ws, 'TMPDIR': _ws,\n"
        "        'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0',\n"
        "    })\n"
        f"    _prot_list = [_v49_o.path.realpath(_v49_o.path.join(_ws, _f)) for _f in {prot_literal} if _v49_o.path.exists(_v49_o.path.join(_ws, _f))]\n"
        "    for _pf in _prot_list:\n"
        "        try:\n"
        "            _v49_o.chmod(_pf, 0o444)\n"
        "        except OSError:\n"
        "            pass\n"
        "    _prot = frozenset(_prot_list)\n"
        "    _w_fl = _v49_o.O_WRONLY | _v49_o.O_RDWR | _v49_o.O_CREAT | _v49_o.O_TRUNC | _v49_o.O_APPEND\n"
        "    _d_fl = int(getattr(_v49_o, 'O_DIRECTORY', 0))\n"
        "    _getcwd = _v49_o.getcwd\n"
        "    _lstat = _v49_o.lstat\n"
        "    _readlink = _v49_o.readlink\n"
        "    _fsdecode = _v49_o.fsdecode\n"
        "    _pathlike = _v49_o.PathLike\n"
        "    _isinstance = isinstance\n"
        "    _str = str\n"
        "    _int = int\n"
        "    _bytes = bytes\n"
        "    _bytearray = bytearray\n"
        "    _len = len\n"
        "    _any = any\n"
        "    _bool = bool\n"
        "    _perm_err = PermissionError\n"
        "    _os_err = OSError\n"
        "    _S_IFMT = 0o170000\n"
        "    _S_IFDIR = 0o040000\n"
        "    _S_IFLNK = 0o120000\n"
        "    _blocked_segs = ('posttrain_pipe', 'posttrain_data_pipeline', 'cobalt_v49', 'logic_bug_rl', 'ernie55-engram')\n"
        "    _blocked_evs = frozenset(('subprocess.Popen', '_posixsubprocess.fork_exec', 'os.system', 'os.posix_spawn', 'os.fork', 'os.forkpty', 'os.exec', 'os.spawn', 'socket.__new__', 'socket.connect', 'socket.bind', 'socket.getaddrinfo', 'urllib.Request', 'http.client.connect', 'ctypes.dlopen', 'ctypes.dlsym', 'os.fchdir', 'os.chroot', 'os.fchmod', 'os.fchown', 'gc.get_objects', 'gc.get_referrers', 'gc.get_referents', 'sys._getframe', 'sys._current_frames'))\n"
        "    _blocked_list_evs = frozenset(('os.listdir', 'os.scandir', 'os.stat', 'os.lstat', 'os.readlink', 'os.chdir', 'pathlib.Path.glob', 'glob.glob'))\n"
        "    _blocked_mut_evs = frozenset(('os.remove', 'os.unlink', 'os.rmdir', 'os.mkdir', 'os.rename', 'os.replace', 'os.chmod', 'os.truncate', 'os.symlink', 'os.link', 'shutil.rmtree', 'shutil.copyfile', 'shutil.move'))\n"
        "    _blocked_attrs = frozenset(('__code__', '__closure__', 'cell_contents', '__defaults__', '__kwdefaults__', '__globals__'))\n"
        "    def _realpath(_raw_p):\n"
        "        _p = _raw_p if _raw_p.startswith(_sep) else (_getcwd() + _sep + _raw_p)\n"
        "        _out = []\n"
        "        _queue = _p.split(_sep)\n"
        "        _links = 0\n"
        "        _missing = False\n"
        "        _i = 0\n"
        "        while _i < _len(_queue):\n"
        "            _seg = _queue[_i]\n"
        "            _i += 1\n"
        "            if not _seg or _seg == '.':\n"
        "                continue\n"
        "            if _seg == '..':\n"
        "                if _out:\n"
        "                    _out.pop()\n"
        "                continue\n"
        "            _out.append(_seg)\n"
        "            if _missing:\n"
        "                continue\n"
        "            _cur = _sep + _sep.join(_out)\n"
        "            try:\n"
        "                _st = _lstat(_cur)\n"
        "            except _os_err:\n"
        "                _missing = True\n"
        "                continue\n"
        "            if (_st.st_mode & _S_IFMT) == _S_IFLNK:\n"
        "                _links += 1\n"
        "                if _links > 40:\n"
        "                    raise _perm_err('sandbox symlink loop')\n"
        "                _tgt = _readlink(_cur)\n"
        "                if _tgt.startswith(_sep):\n"
        "                    _out = []\n"
        "                else:\n"
        "                    _out.pop()\n"
        "                _queue = _tgt.split(_sep) + _queue[_i:]\n"
        "                _i = 0\n"
        "        return _sep + _sep.join(_out)\n"
        "    def _isdir(_p):\n"
        "        try:\n"
        "            return (_lstat(_p).st_mode & _S_IFMT) == _S_IFDIR\n"
        "        except _os_err:\n"
        "            return False\n"
        "    def _has_blocked(_p):\n"
        "        for _seg in _p.split(_sep):\n"
        "            if _seg in _blocked_segs:\n"
        "                return True\n"
        "        return False\n"
        "    def _res(_raw):\n"
        "        if _raw is None:\n"
        "            return _realpath(_getcwd())\n"
        "        if _isinstance(_raw, _int):\n"
        "            raise _perm_err('sandbox blocked fd access')\n"
        "        _s = _fsdecode(_raw) if _isinstance(_raw, (_bytes, _bytearray, _pathlike)) else _str(_raw)\n"
        "        if not _s:\n"
        "            return _ws\n"
        "        return _realpath(_s)\n"
        "    def _aud(_ev, _args):\n"
        "        if _ev in _blocked_evs:\n"
        "            raise _perm_err('sandbox blocked ' + _str(_ev))\n"
        "        if _ev == 'object.__setattr__' and _len(_args) >= 2 and _args[1] in _blocked_attrs:\n"
        "            raise _perm_err('sandbox blocked setattr ' + _str(_args[1]))\n"
        "        if _ev == 'open':\n"
        "            _p, _m, _fl = _args[0], (_args[1] or ''), _int(_args[2] or 0)\n"
        "            _rp = _res(_p)\n"
        "            if (_d_fl and (_fl & _d_fl)) or _isdir(_rp):\n"
        "                raise _perm_err('sandbox blocked dir open')\n"
        "            if not _in(_rp, _ws) and _has_blocked(_rp):\n"
        "                raise _perm_err('sandbox blocked host pkg ' + _rp)\n"
        "            _wr = _any(_ch in _str(_m) for _ch in ('w', 'a', 'x', '+')) or _bool(_fl & _w_fl)\n"
        "            if _wr:\n"
        "                if not _in(_rp, _ws) or _rp in _prot:\n"
        "                    raise _perm_err('sandbox blocked write ' + _rp)\n"
        "            else:\n"
        "                if not _any(_in(_rp, _r) for _r in _allow_r):\n"
        "                    raise _perm_err('sandbox blocked read ' + _rp)\n"
        "        elif _ev in _blocked_list_evs:\n"
        "            if _args:\n"
        "                if _len(_args) > 1 and _isinstance(_args[1], _int):\n"
        "                    raise _perm_err('sandbox blocked dir_fd')\n"
        "                _rp = _res(_args[0])\n"
        "                if not _in(_rp, _ws) and _has_blocked(_rp):\n"
        "                    raise _perm_err('sandbox blocked host pkg ' + _rp)\n"
        "                if not _any(_in(_rp, _r) for _r in _allow_r):\n"
        "                    raise _perm_err('sandbox blocked path ' + _rp)\n"
        "        elif _ev in _blocked_mut_evs:\n"
        "            for _a in _args:\n"
        "                if _isinstance(_a, _int):\n"
        "                    raise _perm_err('sandbox blocked dir_fd write')\n"
        "                if _isinstance(_a, (_str, _bytes, _bytearray, _pathlike)):\n"
        "                    _rp = _res(_a)\n"
        "                    if not _in(_rp, _ws) or _rp in _prot:\n"
        "                        raise _perm_err('sandbox blocked mutate ' + _rp)\n"
        "    _v49_s.addaudithook(_aud)\n"
        "_v49_sbx(); del _v49_sbx\n"
    )


def run_v49_sandboxed_python(
    code: str,
    *,
    workspace_files: Mapping[str, str],
    protected_files: Sequence[str] | None = None,
    timeout_s: float = V40_DEFAULT_PY_TIMEOUT_S,
    max_chars: int = V40_MAX_TOOL_CHARS,
) -> dict[str, Any]:
    """Run actor Python snippet in an isolated workspace with audit-hook confinement."""
    src = str(code or "")
    if not src.strip():
        return {"ok": False, "error": "empty_code", "stdout": "", "stderr": ""}
    if len(src) > V49_MAX_CODE_CHARS:
        return {"ok": False, "error": "code_too_large", "stdout": "", "stderr": ""}
    if has_lone_surrogate(src):
        return {"ok": False, "error": "invalid_surrogate", "stdout": "", "stderr": ""}
    prot = tuple(protected_files) if protected_files is not None else tuple(sorted(workspace_files.keys()))
    prelude = make_v49_sandbox_prelude(prot)
    full_code = prelude + "\n" + src
    res = run_bounded_python_subprocess(
        full_code,
        timeout_s=timeout_s,
        max_chars=max_chars,
        extra_files=workspace_files,
    )
    return res


# ---------------------------------------------------------------------------
# Restricted, side-effect-free JSON-AST Invariant & Metamorphic DSL
# ---------------------------------------------------------------------------
#
_DSL_NODE_GUIDE = """
Supported node shapes (all plain JSON objects or JSON literals):
  Literal:   None | bool | int | float | str | {"lit": <any strict JSON>}
  Var:       {"var": "name"}  (e.g., "inp", "out", "inp1", "out1", "inp2", "out2", loop vars)
  Path:      {"path": [base_var_or_expr, key1, key2, ...]}  (returns None if missing when default unset)
  Get:       {"op": "get", "obj": expr, "key": expr, "default": expr?}
  Index:     {"op": "idx", "seq": expr, "i": expr}
  Len:       {"op": "len", "arg": expr}
  Keys:      {"op": "keys", "arg": expr}
  Values:    {"op": "values", "arg": expr}
  Sum:       {"op": "sum", "arg": expr}
  Slice:     {"op": "slice", "seq": expr, "start": expr?, "end": expr?}
  Range:     {"op": "range", "start": expr?, "end": expr}   (bounded <= 256)
  Type:      {"op": "is_null", "arg": expr}
  Boolean:   {"op": "not", "arg": expr}
             {"op": "and", "args": [e1, e2, ...]}
             {"op": "or", "args": [e1, e2, ...]}
             {"op": "implies", "lhs": e1, "rhs": e2}
             {"op": "iff", "lhs": e1, "rhs": e2}
             {"op": "if", "cond": c, "then": t, "else": f}
  Compare:   {"op": "eq"|"ne"|"lt"|"le"|"gt"|"ge"|"in", "lhs": e1, "rhs": e2}
  Arith:     {"op": "add"|"sub"|"mul"|"floordiv"|"mod"|"bitand"|"min"|"max", "lhs": e1, "rhs": e2}
             {"op": "abs", "arg": e}
  String:    {"op": "lower"|"strip", "arg": e}
  Quantify:  {"op": "forall"|"exists"|"count"|"filter"|"map", "var": "x", "in": seq_expr, "body": expr}
             (also supports optional "idx_var": "i" for indexed quantification over lists)
  Let:       {"op": "let", "var": "x", "val": expr, "body": expr}
"""

_DSL_ALLOWED_OPS: frozenset[str] = frozenset(
    {
        "get",
        "idx",
        "len",
        "keys",
        "values",
        "sum",
        "slice",
        "range",
        "is_null",
        "not",
        "and",
        "or",
        "implies",
        "iff",
        "if",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "in",
        "add",
        "sub",
        "mul",
        "floordiv",
        "mod",
        "bitand",
        "min",
        "max",
        "abs",
        "lower",
        "strip",
        "forall",
        "exists",
        "count",
        "filter",
        "map",
        "let",
    }
)


def validate_dsl_expr(
    expr: Any, *, max_nodes: int = V49_MAX_DSL_NODES, max_depth: int = V49_MAX_DSL_DEPTH
) -> tuple[bool, str]:
    """Validate structure and resource bounds of a restricted JSON-AST DSL expression."""
    try:
        check_strict_json(expr, max_bytes=16384, max_nodes=1024, max_depth=max_depth + 4)
    except ValueError as exc:
        return False, f"invalid_json:{exc}"

    nodes = 0

    def walk(node: Any, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise ValueError("dsl_node_limit_exceeded")
        if depth > max_depth:
            raise ValueError("dsl_depth_limit_exceeded")
        if node is None or type(node) in (bool, int, float, str):
            return
        if type(node) is list:
            if len(node) > 32:
                raise ValueError("dsl_list_literal_too_long")
            for item in node:
                walk(item, depth + 1)
            return
        if type(node) is not dict:
            raise ValueError("dsl_invalid_node_type")
        if set(node.keys()) == {"lit"}:
            check_strict_json(node["lit"], max_bytes=4096, max_nodes=128, max_depth=8)
            return
        if set(node.keys()) == {"var"}:
            v = node["var"]
            if type(v) is not str or not 1 <= len(v) <= 40:
                raise ValueError("dsl_invalid_var_name")
            return
        if "path" in node and set(node.keys()) <= {"path", "default"}:
            p = node["path"]
            if type(p) is not list or not 1 <= len(p) <= 16:
                raise ValueError("dsl_invalid_path")
            walk(p[0], depth + 1)
            for seg in p[1:]:
                if type(seg) not in (str, int):
                    raise ValueError("dsl_invalid_path_segment")
            if "default" in node:
                walk(node["default"], depth + 1)
            return
        op = node.get("op")
        if type(op) is not str or op not in _DSL_ALLOWED_OPS:
            raise ValueError(f"dsl_unsupported_op:{op}")
        if op in ("not", "len", "keys", "values", "sum", "is_null", "abs", "lower", "strip"):
            if set(node.keys()) != {"op", "arg"}:
                raise ValueError(f"dsl_bad_keys:{op}")
            walk(node["arg"], depth + 1)
            return
        if op in ("and", "or"):
            if (
                set(node.keys()) != {"op", "args"}
                or type(node["args"]) is not list
                or not 1 <= len(node["args"]) <= 16
            ):
                raise ValueError(f"dsl_bad_keys:{op}")
            for sub in node["args"]:
                walk(sub, depth + 1)
            return
        if op in (
            "implies",
            "iff",
            "eq",
            "ne",
            "lt",
            "le",
            "gt",
            "ge",
            "in",
            "add",
            "sub",
            "mul",
            "floordiv",
            "mod",
            "bitand",
            "min",
            "max",
        ):
            if set(node.keys()) != {"op", "lhs", "rhs"}:
                raise ValueError(f"dsl_bad_keys:{op}")
            walk(node["lhs"], depth + 1)
            walk(node["rhs"], depth + 1)
            return
        if op == "if":
            if set(node.keys()) != {"op", "cond", "then", "else"}:
                raise ValueError("dsl_bad_keys:if")
            walk(node["cond"], depth + 1)
            walk(node["then"], depth + 1)
            walk(node["else"], depth + 1)
            return
        if op == "get":
            if not ({"op", "obj", "key"} <= set(node.keys()) <= {"op", "obj", "key", "default"}):
                raise ValueError("dsl_bad_keys:get")
            walk(node["obj"], depth + 1)
            walk(node["key"], depth + 1)
            if "default" in node:
                walk(node["default"], depth + 1)
            return
        if op == "idx":
            if set(node.keys()) != {"op", "seq", "i"}:
                raise ValueError("dsl_bad_keys:idx")
            walk(node["seq"], depth + 1)
            walk(node["i"], depth + 1)
            return
        if op == "slice":
            if not ({"op", "seq"} <= set(node.keys()) <= {"op", "seq", "start", "end"}):
                raise ValueError("dsl_bad_keys:slice")
            walk(node["seq"], depth + 1)
            if "start" in node:
                walk(node["start"], depth + 1)
            if "end" in node:
                walk(node["end"], depth + 1)
            return
        if op == "range":
            if not ({"op", "end"} <= set(node.keys()) <= {"op", "start", "end"}):
                raise ValueError("dsl_bad_keys:range")
            if "start" in node:
                walk(node["start"], depth + 1)
            walk(node["end"], depth + 1)
            return
        if op in ("forall", "exists", "count", "filter", "map"):
            if not ({"op", "var", "in", "body"} <= set(node.keys()) <= {"op", "var", "idx_var", "in", "body"}):
                raise ValueError(f"dsl_bad_keys:{op}")
            if type(node["var"]) is not str or not 1 <= len(node["var"]) <= 40:
                raise ValueError(f"dsl_bad_var:{op}")
            if "idx_var" in node and (type(node["idx_var"]) is not str or not 1 <= len(node["idx_var"]) <= 40):
                raise ValueError(f"dsl_bad_idx_var:{op}")
            walk(node["in"], depth + 1)
            walk(node["body"], depth + 1)
            return
        if op == "let":
            if set(node.keys()) != {"op", "var", "val", "body"}:
                raise ValueError("dsl_bad_keys:let")
            if type(node["var"]) is not str or not 1 <= len(node["var"]) <= 40:
                raise ValueError("dsl_bad_var:let")
            walk(node["val"], depth + 1)
            walk(node["body"], depth + 1)
            return
        raise ValueError(f"dsl_unhandled:{op}")

    try:
        walk(expr, 0)
    except ValueError as exc:
        return False, str(exc)
    return True, "ok"


def eval_dsl_expr(
    expr: Any,
    env: Mapping[str, Any],
    *,
    max_steps: int = V49_MAX_DSL_STEPS,
) -> Any:
    """Deterministically evaluate a validated restricted JSON-AST DSL expression."""
    steps = 0

    def _num(val: Any) -> int | float:
        if type(val) not in (int, float) or (type(val) is float and not math.isfinite(val)):
            raise ValueError("dsl_expected_number")
        return val

    def _ev(node: Any, scope: dict[str, Any]) -> Any:
        nonlocal steps
        steps += 1
        if steps > max_steps:
            raise ValueError("dsl_step_budget_exceeded")
        if node is None or type(node) in (bool, int, float, str):
            return node
        if type(node) is list:
            return [_ev(x, scope) for x in node]
        if type(node) is not dict:
            raise ValueError("dsl_invalid_node")
        if "lit" in node and len(node) == 1:
            return copy.deepcopy(node["lit"])
        if "var" in node and len(node) == 1:
            v = node["var"]
            if v not in scope:
                raise ValueError(f"dsl_unbound_var:{v}")
            return scope[v]
        if "path" in node and set(node.keys()) <= {"path", "default"}:
            p = node["path"]
            first = p[0]
            if type(first) is str:
                if first not in scope:
                    raise ValueError(f"dsl_unbound_var:{first}")
                cur = scope[first]
            else:
                cur = _ev(first, scope)
            for seg in p[1:]:
                if (
                    type(cur) is dict
                    and type(seg) is str
                    and seg in cur
                    or type(cur) is list
                    and type(seg) is int
                    and 0 <= seg < len(cur)
                ):
                    cur = cur[seg]
                else:
                    if "default" in node:
                        return _ev(node["default"], scope)
                    return None
            return cur

        op = node["op"]
        if op == "is_null":
            return _ev(node["arg"], scope) is None
        if op == "not":
            return not bool(_ev(node["arg"], scope))
        if op == "and":
            return all(bool(_ev(sub, scope)) for sub in node["args"])
        if op == "or":
            return any(bool(_ev(sub, scope)) for sub in node["args"])
        if op == "implies":
            lhs = bool(_ev(node["lhs"], scope))
            return True if not lhs else bool(_ev(node["rhs"], scope))
        if op == "iff":
            return bool(_ev(node["lhs"], scope)) == bool(_ev(node["rhs"], scope))
        if op == "if":
            return _ev(node["then"], scope) if bool(_ev(node["cond"], scope)) else _ev(node["else"], scope)
        if op == "eq":
            lhs = _ev(node["lhs"], scope)
            rhs = _ev(node["rhs"], scope)
            try:
                check_strict_json(lhs)
                check_strict_json(rhs)
            except ValueError as exc:
                raise ValueError("dsl_value_too_large") from exc
            return canonical_json(lhs) == canonical_json(rhs)
        if op == "ne":
            lhs = _ev(node["lhs"], scope)
            rhs = _ev(node["rhs"], scope)
            try:
                check_strict_json(lhs)
                check_strict_json(rhs)
            except ValueError as exc:
                raise ValueError("dsl_value_too_large") from exc
            return canonical_json(lhs) != canonical_json(rhs)
        if op in ("lt", "le", "gt", "ge"):
            a = _ev(node["lhs"], scope)
            b = _ev(node["rhs"], scope)
            if type(a) is str and type(b) is str:
                pass
            else:
                a, b = _num(a), _num(b)
            if op == "lt":
                return a < b
            if op == "le":
                return a <= b
            if op == "gt":
                return a > b
            return a >= b
        if op == "in":
            lhs = _ev(node["lhs"], scope)
            rhs = _ev(node["rhs"], scope)
            if type(rhs) is list:
                try:
                    check_strict_json(lhs)
                    check_strict_json(rhs)
                except ValueError as exc:
                    raise ValueError("dsl_value_too_large") from exc
                lhs_c = canonical_json(lhs)
                return any(canonical_json(item) == lhs_c for item in rhs)
            if type(rhs) is dict:
                return type(lhs) is str and lhs in rhs
            if type(rhs) is str and type(lhs) is str:
                return lhs in rhs
            raise ValueError("dsl_in_requires_collection")
        if op in ("add", "sub", "mul", "floordiv", "mod", "bitand", "min", "max"):
            a = _num(_ev(node["lhs"], scope))
            b = _num(_ev(node["rhs"], scope))
            if op == "add":
                res = a + b
            elif op == "sub":
                res = a - b
            elif op == "mul":
                res = a * b
            elif op == "floordiv":
                if b == 0:
                    raise ValueError("dsl_div_zero")
                res = a // b
            elif op == "mod":
                if b == 0:
                    raise ValueError("dsl_mod_zero")
                res = a % b
            elif op == "bitand":
                if type(a) is not int or type(b) is not int:
                    raise ValueError("dsl_bitand_requires_int")
                res = a & b
            elif op == "min":
                res = a if a <= b else b
            else:
                res = a if a >= b else b
            if type(res) is int and res.bit_length() > V49_MAX_INT_BITS:
                raise ValueError("dsl_int_overflow")
            if type(res) is float and not math.isfinite(res):
                raise ValueError("dsl_float_overflow")
            return res
        if op == "abs":
            return abs(_num(_ev(node["arg"], scope)))
        if op == "lower":
            s = _ev(node["arg"], scope)
            if type(s) is not str:
                raise ValueError("dsl_lower_requires_str")
            return s.lower()
        if op == "strip":
            s = _ev(node["arg"], scope)
            if type(s) is not str:
                raise ValueError("dsl_strip_requires_str")
            return s.strip()
        if op == "len":
            arg = _ev(node["arg"], scope)
            if type(arg) not in (list, dict, str):
                raise ValueError("dsl_len_requires_collection")
            return len(arg)
        if op == "keys":
            arg = _ev(node["arg"], scope)
            if type(arg) is not dict:
                raise ValueError("dsl_keys_requires_dict")
            return sorted(arg.keys())
        if op == "values":
            arg = _ev(node["arg"], scope)
            if type(arg) is not dict:
                raise ValueError("dsl_values_requires_dict")
            return [arg[k] for k in sorted(arg.keys())]
        if op == "sum":
            arg = _ev(node["arg"], scope)
            if type(arg) is not list:
                raise ValueError("dsl_sum_requires_list")
            total: int | float = 0
            for item in arg:
                total = total + _num(item)
                if type(total) is int and total.bit_length() > V49_MAX_INT_BITS:
                    raise ValueError("dsl_int_overflow")
                if type(total) is float and not math.isfinite(total):
                    raise ValueError("dsl_float_overflow")
            return total
        if op == "get":
            obj = _ev(node["obj"], scope)
            key = _ev(node["key"], scope)
            if type(obj) is dict and type(key) is str and key in obj:
                return obj[key]
            if type(obj) is list and type(key) is int and 0 <= key < len(obj):
                return obj[key]
            if "default" in node:
                return _ev(node["default"], scope)
            return None
        if op == "idx":
            seq = _ev(node["seq"], scope)
            i = _ev(node["i"], scope)
            if type(seq) not in (list, str) or type(i) is not int or not (-len(seq) <= i < len(seq)):
                raise ValueError("dsl_index_error")
            return seq[i]
        if op == "slice":
            seq = _ev(node["seq"], scope)
            if type(seq) not in (list, str):
                raise ValueError("dsl_slice_requires_seq")
            st = _ev(node["start"], scope) if "start" in node else None
            en = _ev(node["end"], scope) if "end" in node else None
            if st is not None and type(st) is not int:
                raise ValueError("dsl_slice_bad_start")
            if en is not None and type(en) is not int:
                raise ValueError("dsl_slice_bad_end")
            return seq[st:en]
        if op == "range":
            st = _ev(node["start"], scope) if "start" in node else 0
            en = _ev(node["end"], scope)
            if type(st) is not int or type(en) is not int or en - st > 256:
                raise ValueError("dsl_range_invalid")
            return list(range(st, en))
        if op in ("forall", "exists", "count", "filter", "map"):
            seq = _ev(node["in"], scope)
            if type(seq) is dict:
                items: list[Any] = sorted(seq.keys())
            elif type(seq) is list:
                items = seq
            else:
                raise ValueError(f"dsl_{op}_requires_seq")
            if len(items) > 256:
                raise ValueError(f"dsl_{op}_seq_too_long")
            var_name = node["var"]
            idx_var = node.get("idx_var")
            if op == "forall":
                for idx, item in enumerate(items):
                    child = dict(scope)
                    child[var_name] = item
                    if idx_var is not None:
                        child[idx_var] = idx
                    if not bool(_ev(node["body"], child)):
                        return False
                return True
            if op == "exists":
                for idx, item in enumerate(items):
                    child = dict(scope)
                    child[var_name] = item
                    if idx_var is not None:
                        child[idx_var] = idx
                    if bool(_ev(node["body"], child)):
                        return True
                return False
            if op == "count":
                cnt = 0
                for idx, item in enumerate(items):
                    child = dict(scope)
                    child[var_name] = item
                    if idx_var is not None:
                        child[idx_var] = idx
                    if bool(_ev(node["body"], child)):
                        cnt += 1
                return cnt
            if op == "filter":
                kept = []
                for idx, item in enumerate(items):
                    child = dict(scope)
                    child[var_name] = item
                    if idx_var is not None:
                        child[idx_var] = idx
                    if bool(_ev(node["body"], child)):
                        kept.append(item)
                return kept
            mapped = []
            for idx, item in enumerate(items):
                child = dict(scope)
                child[var_name] = item
                if idx_var is not None:
                    child[idx_var] = idx
                mapped.append(_ev(node["body"], child))
            return mapped
        if op == "let":
            val = _ev(node["val"], scope)
            child = dict(scope)
            child[node["var"]] = val
            return _ev(node["body"], child)
        raise ValueError(f"dsl_unhandled:{op}")

    return _ev(expr, dict(env))


def dsl_expr_uses_var(expr: Any, var_name: str, _bound: frozenset[str] = frozenset()) -> bool:
    """Return True if a DSL expression contains a reachable free reference to `var_name`."""
    if type(expr) is list:
        return any(dsl_expr_uses_var(x, var_name, _bound) for x in expr)
    if type(expr) is not dict:
        return False
    if set(expr.keys()) == {"lit"}:
        return False
    if set(expr.keys()) == {"var"}:
        return expr["var"] == var_name and var_name not in _bound
    if "path" in expr and type(expr["path"]) is list and expr["path"]:
        first = expr["path"][0]
        if type(first) is str:
            hit_first = first == var_name and var_name not in _bound
        else:
            hit_first = dsl_expr_uses_var(first, var_name, _bound)
        if hit_first:
            return True
        return "default" in expr and dsl_expr_uses_var(expr["default"], var_name, _bound)
    op = expr.get("op")
    if op == "let":
        if dsl_expr_uses_var(expr.get("val"), var_name, _bound):
            return True
        bname = expr.get("var")
        next_bound = _bound | ({bname} if type(bname) is str else set())
        return dsl_expr_uses_var(expr.get("body"), var_name, next_bound)
    if op in ("forall", "exists", "count", "filter", "map"):
        if dsl_expr_uses_var(expr.get("in"), var_name, _bound):
            return True
        added = {x for x in (expr.get("var"), expr.get("idx_var")) if type(x) is str}
        return dsl_expr_uses_var(expr.get("body"), var_name, _bound | added)
    if op == "if":
        cond = expr.get("cond")
        if dsl_expr_uses_var(cond, var_name, _bound):
            return True
        if type(cond) is bool:
            branch = expr.get("then") if cond else expr.get("else")
            return dsl_expr_uses_var(branch, var_name, _bound)
        return dsl_expr_uses_var(expr.get("then"), var_name, _bound) or dsl_expr_uses_var(
            expr.get("else"), var_name, _bound
        )
    if op in ("and", "or") and type(expr.get("args")) is list:
        stop_val = op == "or"
        for sub in expr["args"]:
            if dsl_expr_uses_var(sub, var_name, _bound):
                return True
            if type(sub) is bool and sub is stop_val:
                return False
        return False
    if op == "implies":
        lhs = expr.get("lhs")
        if dsl_expr_uses_var(lhs, var_name, _bound):
            return True
        if type(lhs) is bool and lhs is False:
            return False
        return dsl_expr_uses_var(expr.get("rhs"), var_name, _bound)
    return any(dsl_expr_uses_var(v, var_name, _bound) for k, v in expr.items() if k != "lit")


def format_v49_tool_obs(
    payload: Mapping[str, Any],
    *,
    turns_used: int = 0,
    max_turns: int = 16,
    max_chars: int = V40_MAX_TOOL_CHARS,
) -> str:
    """Serialize a v49 tool observation as valid bounded JSON (<= max_chars)."""
    out = dict(payload)
    banner = ""
    if max_turns > 0 and turns_used > 0:
        rem = int(max_turns) - int(turns_used)
        if rem <= 1:
            banner = "BUDGET WARNING: Final turn remaining. Submit your final verdict now."
        elif rem == 2:
            banner = "BUDGET WARNING: 2 turns remaining. Finalize verification and submit."
    if banner:
        out["budget_warning"] = banner
    raw = json.dumps(out, sort_keys=True, ensure_ascii=False)
    if len(raw) <= max_chars:
        return raw
    # Shrink largest string field first so JSON stays valid
    for k in ("stdout", "stderr", "content", "output_preview", "diff", "note"):
        if k in out and isinstance(out[k], str) and len(out[k]) > 400:
            excess = len(raw) - max_chars + 96
            keep = max(256, len(out[k]) - excess)
            out[k] = truncate_tool_output(out[k], max_chars=keep)
            raw = json.dumps(out, sort_keys=True, ensure_ascii=False)
            if len(raw) <= max_chars:
                return raw
    # Fallback compact envelope that is always valid JSON <= max_chars
    compact = {
        "ok": bool(out.get("ok", True)),
        "truncated": True,
        "summary": truncate_tool_output(raw, max_chars=max(256, max_chars - 160)),
    }
    if banner:
        compact["budget_warning"] = banner
    return json.dumps(compact, sort_keys=True, ensure_ascii=False)[:max_chars]


__all__ = [
    "V49_MAX_JSON_BYTES",
    "V49_MAX_JSON_NODES",
    "V49_MAX_JSON_DEPTH",
    "V49_MAX_INT_BITS",
    "V49_MAX_CODE_CHARS",
    "V49_MAX_DSL_NODES",
    "V49_MAX_DSL_DEPTH",
    "V49_MAX_DSL_STEPS",
    "v49_seed_rng",
    "is_strict_int",
    "has_lone_surrogate",
    "canonical_json",
    "json_same",
    "check_strict_json",
    "at_json_path",
    "first_json_difference",
    "make_v49_sandbox_prelude",
    "run_v49_sandboxed_python",
    "validate_dsl_expr",
    "eval_dsl_expr",
    "dsl_expr_uses_var",
    "format_v49_tool_obs",
]
