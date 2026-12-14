#!/usr/bin/env bash
# Run ladder for Inkling-2-Small converted to a looped model (layers 12-35, up to 3 passes), one rented 8x B300 node.
# Run it ON the node (Ubuntu, Docker, 8 GPUs). Stage the code first, from the Mac:
#   rsync -a --delete --exclude .git --exclude /runs/ --exclude /tokens/ <worktree>/ <node>:/data/loop-small/
# The runs and the token folder live inside /data/loop-small: without the two excludes --delete removes them. The script
# refuses to start when RUNS_DIR or TOKENS_DIR sits where that command (even with the excludes) would remove it, and
# precheck prints the exact command. Everything the project writes lives under RUNS_DIR (/data/loop-small/runs),
# except the converted model and the token folder. A failed step is re-run by starting its phase again: every training
# or scoring command moves its previous log to <name>.prev and starts an empty one.
# PHASES (run in the order listed; each refuses to start without its predecessor's marker in RUNS_DIR/markers unless FORCE=1):
#   precheck  S0: all 8 GPUs idle, free disk, no Inkling-2-Next sidecar, the container imports halo from WORK_ROOT
#   convert   S1: converter on CPU; the output holds hard links to the source shards and a provenance file
#   tokenize  token folder from the intake; sets the main run's step count from the folder's token count
#   smoke     S1-S8 on the real model, default order S1 S2 S3 S4 S5 S7 S8 S6; SMOKE_STEPS="S3 S4" runs sub-steps alone
#               S2 tiny GPU rows   S3 identity (the converted model at 1, 2, 3 and 4 passes and again at 1: one sha everywhere)
#               S4 8 steps with the pass sequence 1,2,3,3,1,2,3,3   S5 resume to step 10
#               S7 scores base and the smoke's checkpoint-8 at 1 and 3 passes: adapters and message gates must come back
#               S8 the control arm's resume path: 3 steps at one pass, resume from checkpoint-2 to step 4
#               S6 checkpoint size, per-pass medians, projected loop-arm time; then removes the smoke's folders (after S7, S8)
#   probe     both arms to step PROBE_STEP with the main run's settings (loop_stop_after_step)
#   score     score the probe checkpoints, then the probe's stop rules through the report tool
#   main      both arms resumed to the last step, then the final scoring
#   report    the report tool on the final scores: verdict words (GO, SMALL, MIXED, NO EFFECT, WORSE, UNRESOLVED)
# Bars the script checks itself: S0, S1 hard links, S3 identity, S4 pass sequence / message-gradient counts / peak memory /
# step times, S5 resume lines and checkpoint tensors, S6 size and projected time, non-finite losses, checkpoint presence, spend.
# A person reads: the S2 test output, the S4 allocated-memory lines when the nvidia-smi bound is exceeded, the first differing
# layer if S3 fails at T>=2, the report's verdict words and the run-to-run rule.
# Spend = SPEND_PRIOR_USD + (time since the ladder's first phase started) x USD_PER_NODE_HOUR; the start time is written to
# RUNS_DIR/LADDER_START by the first phase and never reset. A phase does not start when spend plus its projected cost
# (PROJECTED_*_USD; main from the S6 projection) would reach SPEND_STOP_USD; report always runs. SPEND.md keeps a line per
# phase for reading. Every training or scoring container runs under a time limit (*_TIMEOUT_MIN) and is stopped on expiry.
# DRY_RUN=1 prints every command and touches nothing. The arms' training commands differ only in --loop_pass_schedule
# and --output_dir (cmd_train builds both). This script deletes only inside RUNS_DIR and stops only containers it labeled.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_TAG="loop-small-b300"

DATA_ROOT="${DATA_ROOT:-/data}"
WORK_ROOT="${WORK_ROOT:-${DATA_ROOT}/loop-small}"
RUNS_DIR="${RUNS_DIR:-${WORK_ROOT}/runs}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:blackwell-1.3.0}"
SOURCE_MODEL="${SOURCE_MODEL:-${DATA_ROOT}/hf_inkling2_iter6math}"
LOOP_MODEL="${LOOP_MODEL:-${DATA_ROOT}/hf_inkling2_iter6math_loop12_36}"
INTAKE_DIR="${INTAKE_DIR:-${DATA_ROOT}/intake/out}"
TOKENS_DIR="${TOKENS_DIR:-${WORK_ROOT}/tokens/marin}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${DATA_ROOT}/hf_cache}"
TMP_DIR="${TMP_DIR:-${DATA_ROOT}/tmp}"
CFG="${CFG:-examples/sft/inkling2/inkling2-small-loop12-36-ep8.yaml}"

PHASES="${PHASES:-precheck convert tokenize smoke probe score main report}"
SMOKE_STEPS="${SMOKE_STEPS:-S1 S2 S3 S4 S5 S7 S8 S6}"
DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"

SPAN_START="${SPAN_START:-12}"
SPAN_END="${SPAN_END:-36}"
LOOP_PASSES="${LOOP_PASSES:-3}"
GATE_RANK="${GATE_RANK:-64}"
SEED="${SEED:-20261206}"
LOOP_SCHEDULE="${LOOP_SCHEDULE:-weights:1,2,6}"
CONTROL_SCHEDULE="${CONTROL_SCHEDULE:-weights:1}"
SMOKE_SCHEDULE="${SMOKE_SCHEDULE:-seq:1,2,3,3,1,2,3,3}"
MAX_LENGTH="${MAX_LENGTH:-}"
TARGET_TOKENS="${TARGET_TOKENS:-49938432}"
MAIN_STEPS="${MAIN_STEPS:-}"
PROBE_STEP="${PROBE_STEP:-38}"
MAIN_SAVE_STEPS="${MAIN_SAVE_STEPS:-95}"
TOKENS_PER_FILE="${TOKENS_PER_FILE:-4000000}"
PROBE_VERDICT="${PROBE_VERDICT:-}"
CONTROL2_CHECKPOINT="${CONTROL2_CHECKPOINT:-}"
REPORT_EXTRA_SCORES="${REPORT_EXTRA_SCORES:-}"

USD_PER_NODE_HOUR="${USD_PER_NODE_HOUR:-8}"
PROJECTED_SMOKE_USD="${PROJECTED_SMOKE_USD:-12}"
PROJECTED_PROBE_USD="${PROJECTED_PROBE_USD:-8}"
PROJECTED_MAIN_USD="${PROJECTED_MAIN_USD:-45}"
PROJECTED_SCORE_USD="${PROJECTED_SCORE_USD:-3}"
SMOKE_TIMEOUT_MIN="${SMOKE_TIMEOUT_MIN:-45}"
PROBE_TIMEOUT_MIN="${PROBE_TIMEOUT_MIN:-60}"
MAIN_TIMEOUT_FACTOR="${MAIN_TIMEOUT_FACTOR:-1.5}"
MAIN_TIMEOUT_FLOOR_MIN="${MAIN_TIMEOUT_FLOOR_MIN:-60}"
SCORE_TIMEOUT_MIN="${SCORE_TIMEOUT_MIN:-30}"
SPEND_PRIOR_USD="${SPEND_PRIOR_USD:-0}"
SPEND_STOP_USD="${SPEND_STOP_USD:-150}"
SPEND_HARD_USD="${SPEND_HARD_USD:-200}"
CKPT_GB_ESTIMATE="${CKPT_GB_ESTIMATE:-40}"
DISK_MARGIN_GB="${DISK_MARGIN_GB:-50}"
S4_PEAK_MAX_GIB="${S4_PEAK_MAX_GIB:-240}"
S4_SLOW_FACTOR="${S4_SLOW_FACTOR:-1.5}"
MAX_LOOP_HOURS="${MAX_LOOP_HOURS:-3.5}"
GPU_SAMPLE_INTERVAL_S="${GPU_SAMPLE_INTERVAL_S:-5}"

STATE_DIR="${RUNS_DIR}/state"
MARKER_DIR="${RUNS_DIR}/markers"
LOG_DIR="${RUNS_DIR}/logs"
SMOKE_DIR="${RUNS_DIR}/smoke"
SCORE_DIR="${RUNS_DIR}/scores"
LOOP_OUT="${RUNS_DIR}/loop"
CONTROL_OUT="${RUNS_DIR}/control"
SPEND_FILE="${RUNS_DIR}/SPEND.md"
START_FILE="${RUNS_DIR}/LADDER_START"
SCORE_SCRATCH="${RUNS_DIR}/score_scratch"
HELDOUT="${INTAKE_DIR}/heldout.jsonl.zst"

RUN_ID="$(date -u +%Y%m%dT%H%M%S)-$$"
CURRENT_PHASE="startup"
DONE_IN_RUN=""
GPU_SAMPLER_PID=""

# Phases in ladder order, with the phase each one needs a marker from.
ALL_PHASES="precheck convert tokenize smoke probe score main report"
SMOKE_ALL="S1 S2 S3 S4 S5 S6 S7 S8"
SMOKE_DONE_IN_RUN=""
STAGE_CMD="rsync -a --delete --exclude .git --exclude /runs/ --exclude /tokens/ <worktree>/ <node>:${WORK_ROOT}/"

log() {
  printf '[%s] [%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "${LOG_TAG}" "$*"
}

is_dry_run() {
  [ "${DRY_RUN}" = "1" ]
}

dry_print() {
  local arg
  printf 'DRY:'
  for arg in "$@"; do
    case "${arg}" in
      *[!A-Za-z0-9_@%+=:,./^-]* | "") printf ' %q' "${arg}" ;;
      *) printf ' %s' "${arg}" ;;
    esac
  done
  printf '\n'
}

run_or_print() {
  if is_dry_run; then
    dry_print "$@"
  else
    "$@"
  fi
}

die() {
  log "ERROR: $*" >&2
  exit 1
}

on_error() {
  local rc=$?
  log "ERROR: phase ${CURRENT_PHASE} failed with status ${rc}: ${BASH_COMMAND} (in ${FUNCNAME[*]:1})" >&2
}
trap on_error ERR

# Stops only the containers this invocation labeled; a container started by anything else is never touched.
stop_own_containers() {
  if is_dry_run || ! command -v docker >/dev/null 2>&1; then return 0; fi
  local ids
  ids="$(docker ps -q --filter "label=loop-small-run=${RUN_ID}" 2>/dev/null || true)"
  if [ -n "${ids}" ]; then
    # shellcheck disable=SC2086
    docker stop ${ids} >/dev/null 2>&1 || true
  fi
}
trap stop_own_containers EXIT

# ---------------------------------------------------------------------------------------------------------------------
# One stdlib-only python program for every check that reads a log, a score file or a checkpoint. It runs on the host
# (python3) or, for `tensors`, in the image (safetensors, torch).
# ---------------------------------------------------------------------------------------------------------------------
read -r -d '' LOOP_TOOL_PY <<'PY' || true
import hashlib, json, math, os, re, statistics, sys

# transformers 5.24 prints floats of a step log as quoted strings ('loss': '2.346'), integers bare: both forms parse.
KV = re.compile(r"""["']?([A-Za-z_][\w/.\-]*)["']?\s*[:=]\s*["']?(nan|[-+]?inf|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)["']?""", re.I)


def fail(msg):
    print("FAIL: " + msg)
    sys.exit(1)


def parse_log(argv):
    log_path, tsv_path, opts = argv[0], argv[1], argv[2:]
    get = lambda k, d=None: opts[opts.index(k) + 1] if k in opts else d
    first_step, save_steps = int(get("--first-step", 1)), int(get("--save-steps", 0))
    rows = []
    # newline="\n": a step line follows the progress bar's carriage returns, which must not split it from its timestamp.
    for line in open(log_path, errors="replace", newline="\n"):
        head, _, rest = line.partition(" ")
        try:
            ts = float(head)
        except ValueError:
            continue
        if "loop/passes" not in rest:
            continue
        kv = {k: float(v) for k, v in KV.findall(rest)}
        rows.append((ts, kv))
    if not rows:
        fail(f"{log_path} has no logged step with loop/passes")
    prev = None
    logged = gaps = saves = 0
    with open(tsv_path, "w") as out:
        out.write("step\tpasses\tgrads\tloss\tpeak\tgap\tstep_time\tafter_save\n")
        for i, (ts, kv) in enumerate(rows):
            step = first_step + i
            gap = None if prev is None else ts - prev
            prev = ts
            # The gap before the log line of the step after a save contains the save, and so may the logged step time.
            after_save = int(save_steps > 0 and step > 1 and (step - 1) % save_steps == 0)
            logged += kv.get("step_time_seconds") is not None
            gaps += gap is not None
            saves += after_save
            fields = [kv.get("loop/passes"), kv.get("loop/message_grad_tensors"), kv.get("loss"), kv.get("peak_allocated_gb")]
            cells = ["" if f is None else repr(f) for f in fields]
            cells += ["" if gap is None else f"{gap:.3f}", "" if kv.get("step_time_seconds") is None else repr(kv["step_time_seconds"])]
            out.write(f"{step}\t" + "\t".join(cells) + f"\t{after_save}\n")
    source = "step_time_seconds (Halo's own log key)" if logged else "timestamp gaps between log lines (no step_time_seconds in the log)"
    print(f"{len(rows)} logged steps -> {tsv_path}; step times from {source}, {saves} step(s) after a save left out of the timings")


def read_tsv(path):
    rows = []
    for line in list(open(path))[1:]:
        c = line.rstrip("\n").split("\t")
        num = lambda s: None if s == "" else float(s)
        after_save = c[7] == "1"
        sec = None if after_save else (num(c[6]) if num(c[6]) is not None else num(c[5]))
        rows.append({"step": int(c[0]), "passes": int(num(c[1])), "grads": num(c[2]), "loss": num(c[3]), "peak": num(c[4]), "sec": sec})
    return rows


def step_medians(rows, first_step):
    by = {}
    for r in rows:
        if r["step"] >= first_step and r["sec"] is not None:
            by.setdefault(r["passes"], []).append(r["sec"])
    return {t: statistics.median(v) for t, v in by.items()}


def check_train(argv):
    tsv, opts = argv[0], argv[1:]
    get = lambda k, d=None: opts[opts.index(k) + 1] if k in opts else d
    rows = read_tsv(tsv)
    bad = []
    expect = get("--expect")
    if expect:
        want = [int(x) for x in expect.split(",")]
        got = [r["passes"] for r in rows]
        if got != want:
            bad.append(f"logged loop/passes {got} != expected {want}")
    if len(rows) < int(get("--min-records", 1)):
        bad.append(f"only {len(rows)} logged steps")
    for r in rows:
        if r["loss"] is None or not math.isfinite(r["loss"]):
            bad.append(f"step {r['step']}: loss {r['loss']} is not finite")
    if "--grads" in opts:
        for r in rows:
            if r["grads"] is None:
                bad.append(f"step {r['step']}: loop/message_grad_tensors not logged")
            elif r["passes"] == 1 and r["grads"] != 0:
                bad.append(f"step {r['step']}: T=1 but {r['grads']} message tensors have gradient")
            elif r["passes"] >= 2 and not r["grads"] > 0:
                bad.append(f"step {r['step']}: T={r['passes']} but no message tensor has gradient")
    max_gib = get("--max-peak-gib")
    if max_gib:
        peaks = [r["peak"] for r in rows if r["passes"] == 3 and r["peak"] is not None]
        if peaks:
            print(f"peak allocated at T=3 (rank 0's log): {max(peaks):.1f} GiB (limit {max_gib})")
            if max(peaks) > float(max_gib):
                bad.append(f"peak allocated at T=3 {max(peaks):.1f} GiB > {max_gib}")
        elif get("--sampler"):
            print("NOTE: peak_allocated_gb is not in the step log; the memory bar rests on the nvidia-smi sampler alone")
        else:
            bad.append("peak_allocated_gb is not in the log and no sampler file was given: no memory reading at T=3")
        if get("--sampler"):
            top, widths = 0.0, set()
            for line in open(get("--sampler")):
                cells = [c for c in line.strip().split(",")[1:] if c]
                widths.add(len(cells))
                top = max([top] + [float(c) for c in cells])
            print(f"nvidia-smi sampler maximum over all GPUs: {top / 1024:.1f} GiB (limit {max_gib})")
            if widths != {8}:
                bad.append(f"the sampler saw {sorted(widths)} GPU columns per line, expected 8")
            if top / 1024 > float(max_gib):
                bad.append(f"nvidia-smi maximum over all GPUs {top / 1024:.1f} GiB > {max_gib}; read Halo's allocated lines")
        else:
            bad.append("no sampler file to check all 8 GPUs against the limit")
    slow = get("--slow")
    if slow:
        med = step_medians(rows, 3)
        print("median seconds per step (steps >= 3, steps after a save left out): " + ", ".join(f"T={t} {m:.1f}" for t, m in sorted(med.items())))
        for r in rows:
            if r["step"] >= 3 and r["sec"] is not None and r["sec"] > float(slow) * med[r["passes"]]:
                bad.append(f"step {r['step']} (T={r['passes']}) took {r['sec']:.1f} s > {slow} x median {med[r['passes']]:.1f}")
        if 3 in med and any(t in med and med[t] >= med[3] for t in (1, 2)):
            bad.append("a T=1 or T=2 median is not below the T=3 median: a mid-run recompile or a wrong pass count")
    if bad:
        for b in bad:
            print("FAIL: " + b)
        sys.exit(1)
    print(f"ok: {len(rows)} logged steps")


def medians_for(tsv, weights):
    med = step_medians(read_tsv(tsv), 3)
    for t in range(1, len(weights) + 1):
        if weights[t - 1] > 0 and t not in med:
            higher = [h for h in sorted(med) if h > t]
            if not higher:
                fail(f"no timed step at T={t} (or above) in {tsv} outside warm-up and the steps after a save")
            print(f"NOTE: no clean timed step at T={t}; the T={higher[0]} median {med[higher[0]]:.1f} s is used as an upper bound")
            med[t] = med[higher[0]]
    return med


def project(argv):
    tsv, steps, spec, limit = argv[0], int(argv[1]), argv[2], float(argv[3])
    weights = [float(w) for w in spec.split(":", 1)[1].split(",")] if spec.startswith("weights:") else None
    if weights is None:
        fail("projection needs a weights: schedule")
    med = medians_for(tsv, weights)
    secs = steps * sum(w * med[t] for t, w in enumerate(weights, 1) if w > 0) / sum(weights)
    print("median seconds per step: " + ", ".join(f"T={t} {m:.1f}" for t, m in sorted(med.items())))
    print(f"projected_hours={secs / 3600:.3f}")
    if secs / 3600 > limit:
        fail(f"projected arm {secs / 3600:.2f} h > {limit} h")


def subset(argv):
    import pyarrow as pa
    src, dst, count = argv[0], argv[1], int(argv[2])
    lines, pending = [], b""
    with pa.CompressedInputStream(pa.OSFile(src), "zstd") as stream:
        while len(lines) < count:
            chunk = stream.read(1 << 20)
            if not chunk:
                break
            *whole, pending = (pending + chunk).split(b"\n")
            lines += [x for x in whole if x.strip()]
    if len(lines) < count and pending.strip():
        lines.append(pending)
    if len(lines) < count:
        fail(f"{src} holds {len(lines)} documents, fewer than {count}")
    with pa.CompressedOutputStream(dst, "zstd") as out:
        out.write(b"".join(x + b"\n" for x in lines[:count]))
    print(f"wrote {count} documents to {dst}")


def load_point(spec):
    path, ckpt, passes = spec.split("#")
    data = json.load(open(path))
    points = data if isinstance(data, list) else data.get("points", data.get("results"))
    if not isinstance(points, list):
        fail(f"{path}: scorer output layout not recognised (expected a list of points)")
    for p in points:
        name = str(p.get("checkpoint"))
        if int(p.get("passes")) == int(passes) and (name == ckpt or (ckpt != "base" and ckpt in name)):
            docs = p.get("documents", p.get("docs"))
            if not isinstance(docs, list):
                fail(f"{path}: point {name}@T{passes} has no document list")
            text = "\n".join(f"{d['id']}:{d['logprob_sha256']}" for d in sorted(docs, key=lambda d: str(d["id"])))
            return hashlib.sha256(text.encode()).hexdigest(), {str(d["id"]): d["logprob_sha256"] for d in docs}
    fail(f"{path}: no point with checkpoint {ckpt} at {passes} passes")


def same(argv):
    digests = [load_point(s) for s in argv]
    for s, (d, _) in zip(argv, digests):
        print(f"{d[:16]}  {s}")
    if len({d for d, _ in digests}) != 1:
        first = digests[0][1]
        for s, (_, docs) in zip(argv[1:], digests[1:]):
            diff = [i for i in first if docs.get(i) != first[i]]
            print(f"  {s}: {len(diff)} of {len(first)} documents differ")
        sys.exit(1)
    print("equal")


def identity(argv):
    a, b1, b2, b3, b4, c1 = [load_point(s) for s in argv]
    for s, (d, _) in zip(argv, (a, b1, b2, b3, b4, c1)):
        print(f"{d[:16]}  {s}")
    if a[0] != b1[0]:
        fail("STRUCTURAL ERROR: the converted model at T=1 differs from iter6math; stop")
    if b1[0] != c1[0]:
        fail("the converted model at T=1 differs between two processes: the forward is not repeatable")
    if b2[0] != b1[0] or b3[0] != b1[0] or b4[0] != b1[0]:
        fail("T>=2 differs from T=1 at identity: report the first differing layer (forward hooks on the looped layers, pass 2 vs pass 1) and wait for the owner")
    print("equal across all six points")


def restore(argv):
    s3_base, base1, ck1, ck3 = [load_point(s) for s in argv]
    if base1[0] != s3_base[0]:
        fail("S7 (a): base at 1 pass differs from S3's converted-model point at 1 pass: the model as built is not the same across scoring sessions")
    if ck1[0] == base1[0]:
        fail("S7 (b) FAILED, the adapter restore: checkpoint-8 at 1 pass equals base at 1 pass in every document, so the LoRA weights were not restored")
    if ck3[0] == ck1[0]:
        fail("S7 (c) FAILED, the message-module restore: checkpoint-8 at 3 passes equals its 1-pass point in every document, so the trained message gates were not restored (only nonzero gates make passes differ)")
    print(f"ok: base matches S3; adapters restored ({sum(ck1[1][i] != base1[1][i] for i in base1[1])} of {len(base1[1])} documents differ); message gates restored ({sum(ck3[1][i] != ck1[1][i] for i in ck1[1])} documents differ at 3 passes)")


def tensors(argv):
    import glob
    from safetensors import safe_open
    files = sorted(glob.glob(os.path.join(argv[0], "**", "*.safetensors"), recursive=True))
    if not files:
        fail(f"no safetensors under {argv[0]}")
    gates = nonzero = 0
    for f in files:
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                if "original_module" in k:
                    fail(f"{f}: frozen copy {k} is in the save")
                if "message_gate_proj" in k:
                    gates += 1
                    nonzero += int(bool(h.get_tensor(k).float().abs().max() > 0))
    if gates == 0:
        fail("no message_gate_proj tensor in the save")
    if nonzero == 0:
        fail(f"all {gates} message_gate_proj tensors are zero")
    print(f"ok: {gates} message_gate_proj tensors, {nonzero} nonzero, no original_module copies")


def steps(argv):
    folder, row_length, rows_per_step = argv[0], int(argv[1]), int(argv[2])
    report = json.load(open(os.path.join(folder, "writer_report.json")))
    if report.get("layout") != "[separator, t1..tn]":
        fail(f"{folder} was written with document layout {report.get('layout')!r}, not '[separator, t1..tn]': write a new folder")
    windows = sum(f["tokens"] // row_length for f in report["files"])
    print(report["tokens"], report["max_length"], windows // rows_per_step)


{"parse": parse_log, "check": check_train, "project": project, "subset": subset, "same": same, "identity": identity, "restore": restore, "tensors": tensors, "steps": steps}[sys.argv[1]](sys.argv[2:])
PY

loop_tool() {
  python3 -c "${LOOP_TOOL_PY}" "$@"
}

read -r -d '' STAMP_PY <<'PY' || true
import sys, time
for line in sys.stdin:
    sys.stdout.write("%.3f %s" % (time.time(), line))
    sys.stdout.flush()
PY

# ---------------------------------------------------------------------------------------------------------------------
# Containers and logging
# ---------------------------------------------------------------------------------------------------------------------

# run_container ROLE GPUS [DOCKER_ARG...] -- CMD...: GPUS is `all`, `none` or a docker device spec such as '"device=0,1"'.
# With CONTAINER_LIMIT_MIN set the container runs under that time limit; on expiry it is stopped by its name and the
# function returns 124 after a line naming the limit.
run_container() {
  local role="$1" gpus="$2"
  shift 2
  local extra=() gpu_args=() limit=() name="loop-small-${role}-$$" rc=0
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    extra+=("$1")
    shift
  done
  shift
  case "${gpus}" in
    none) ;;
    *) gpu_args=(--gpus "${gpus}") ;;
  esac
  if [ -n "${CONTAINER_LIMIT_MIN:-}" ]; then
    if is_dry_run; then
      dry_print time_limit "${role}" "${CONTAINER_LIMIT_MIN}" min
    else
      limit=(timeout -k 30 "$(awk -v m="${CONTAINER_LIMIT_MIN}" 'BEGIN {printf "%d", m * 60 + 0.5}')s")
    fi
  fi
  run_or_print ${limit[@]+"${limit[@]}"} docker run --rm --name "${name}" --label "loop-small-run=${RUN_ID}" \
    ${gpu_args[@]+"${gpu_args[@]}"} --network host --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=128g \
    -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket '-e' 'NCCL_SOCKET_IFNAME=^docker,veth' \
    -e HF_HOME="${HF_CACHE_DIR}" -e HF_DATASETS_CACHE="${HF_CACHE_DIR}/datasets" -e TMPDIR="${TMP_DIR}" \
    -e HALO_DATA_ROOT="${DATA_ROOT}" -e HF_HUB_OFFLINE=1 \
    -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e PYTHONUNBUFFERED=1 -e PYTHONPATH="${WORK_ROOT}" \
    -v "${DATA_ROOT}:${DATA_ROOT}" -w "${WORK_ROOT}" \
    ${extra[@]+"${extra[@]}"} "${TRAIN_IMAGE}" "$@" || rc=$?
  if [ "${rc}" -eq 124 ] || [ "${rc}" -eq 137 ]; then
    log "ERROR: container ${name} (${role}) hit its time limit of ${CONTAINER_LIMIT_MIN} minutes; stopping it. Raise the limit in its *_TIMEOUT_MIN variable if the run was healthy." >&2
    docker stop "${name}" >/dev/null 2>&1 || true
    return 124
  fi
  return "${rc}"
}

# rc_reason RC: a short phrase for the status of a container command.
rc_reason() {
  if [ "$1" -eq 124 ]; then echo "124 (time limit)"; else echo "$1"; fi
}

# run_logged LOGFILE CMD...: output echoed and written to a fresh LOGFILE (a previous one moves to LOGFILE.prev, so a parse
# never sees two attempts); LOG_APPEND=1 appends instead. Each line is stamped with the epoch when STAMP=1.
# In a dry run the command only prints itself.
run_logged() {
  local logfile="$1" tee_flags=()
  shift
  if is_dry_run; then
    "$@"
    return 0
  fi
  mkdir -p "$(dirname "${logfile}")"
  if [ "${LOG_APPEND:-0}" = "1" ]; then
    tee_flags=(-a)
  elif [ -e "${logfile}" ]; then
    mv -f -- "${logfile}" "${logfile}.prev"
  fi
  local rc=0
  if [ "${STAMP:-0}" = "1" ]; then
    if "$@" 2>&1 | python3 -u -c "${STAMP_PY}" | tee ${tee_flags[@]+"${tee_flags[@]}"} "${logfile}"; then rc=0; else rc=$?; fi
  else
    if "$@" 2>&1 | tee ${tee_flags[@]+"${tee_flags[@]}"} "${logfile}"; then rc=0; else rc=$?; fi
  fi
  return "${rc}"
}

# ---------------------------------------------------------------------------------------------------------------------
# Command lines of the tools, one function each (correct a flag here and nowhere else)
# ---------------------------------------------------------------------------------------------------------------------

cmd_convert() {
  run_logged "${LOG_DIR}/convert.log" run_container convert none -- \
    python scripts/before_training/convert_inkling2_to_loop.py --source "${SOURCE_MODEL}" --output "${LOOP_MODEL}" \
      --start "${SPAN_START}" --end "${SPAN_END}" --passes "${LOOP_PASSES}" --gate-rank "${GATE_RANK}" --seed "${SEED}"
}

cmd_tokenize() {
  run_logged "${LOG_DIR}/tokenize.log" run_container tokenize none -- \
    python scripts/before_training/write_token_folder.py --train "${INTAKE_DIR}" --heldout "${HELDOUT}" \
      --model "${LOOP_MODEL}" --output "${TOKENS_DIR}" --tokens-per-file "${TOKENS_PER_FILE}" --seed "${SEED}" \
      --max-length "${MAX_LENGTH:-16384}" --rows-per-step 8
}

# Flags both arms share: nothing arm-specific may be added here or to cmd_train.
train_common_flags() {
  local flags=("--report_to=none")
  if [ -n "${MAX_LENGTH}" ]; then flags+=("--max_length=${MAX_LENGTH}"); fi
  printf '%s\n' "${flags[@]}"
}

# cmd_train LOGFILE SCHEDULE OUTPUT_DIR MAX_STEPS [FLAG...]: the one training command line of every arm and smoke run.
cmd_train() {
  local logfile="$1" schedule="$2" out="$3" max_steps="$4"
  shift 4
  local common=()
  while IFS= read -r flag; do common+=("${flag}"); done < <(train_common_flags)
  STAMP=1 run_logged "${logfile}" run_container train all -- \
    torchrun --nproc_per_node=8 scripts/training/sft.py "${CFG}" \
      "--model_name_or_path=${LOOP_MODEL}" "${common[@]}" "--max_steps=${max_steps}" \
      "--loop_pass_schedule=${schedule}" "--output_dir=${out}" "$@"
}

# cmd_score LOGFILE CFG MODEL DOCUMENTS CHECKPOINTS PASSES OUTPUT_JSON: one scoring process on all 8 GPUs, with its own
# output folder (named after the output file) so a second process is not refused by the output-folder check.
cmd_score() {
  local logfile="$1" cfg="$2" model="$3" docs="$4" ckpts="$5" passes="$6" out="$7" rc=0 scratch
  scratch="${SCORE_SCRATCH}/$(basename "${out}" .json)"
  CONTAINER_LIMIT_MIN="${SCORE_TIMEOUT_MIN}" run_logged "${logfile}" run_container score all -- \
    torchrun --nproc_per_node=8 scripts/training/sft.py "${cfg}" \
      "--model_name_or_path=${model}" "--output_dir=${scratch}" --overwrite_output_dir=true --report_to=none \
      "--score_documents=${docs}" "--score_checkpoints=${ckpts}" "--score_passes=${passes}" "--score_output=${out}" || rc=$?
  [ "${rc}" -eq 0 ] || die "scoring $(basename "${out}") exited $(rc_reason "${rc}"); see ${logfile}"
}

# cmd_report LOGFILE OUT_MD STAGE STEP [FLAG...]: the loop file first, so the report reads B0 from it and B0_repeat from the control's.
cmd_report() {
  local logfile="$1" out_md="$2" stage="$3" step="$4"
  shift 4
  local control2=()
  if [ -n "${CONTROL2_CHECKPOINT}" ]; then control2=(--control2-checkpoint "${CONTROL2_CHECKPOINT}"); fi
  # shellcheck disable=SC2086
  run_logged "${logfile}" run_container report none -- \
    python scripts/after_training/compare_loop_bpb.py --scores "${SCORE_DIR}/${stage}_loop.json" "${SCORE_DIR}/${stage}_control.json" ${REPORT_EXTRA_SCORES} \
      --loop-checkpoint "${LOOP_OUT}/checkpoint-${step}" --control-checkpoint "${CONTROL_OUT}/checkpoint-${step}" \
      ${control2[@]+"${control2[@]}"} "$@" --out "${out_md}"
}

cmd_lazy_load_row() {
  CONTAINER_LIMIT_MIN="${SMOKE_TIMEOUT_MIN}" run_logged "${SMOKE_DIR}/s2.log" run_container s2 '"device=0,1"' -- \
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_lazy_load_inkling2_frozen.py --family "$1"
}

cmd_subset() {
  run_container subset none -- python3 -c "${LOOP_TOOL_PY}" subset "${HELDOUT}" "$1" 32
}

cmd_tensor_check() {
  run_container tensors none -- python3 -c "${LOOP_TOOL_PY}" tensors "$1"
}

# ---------------------------------------------------------------------------------------------------------------------
# State: markers, spend, steps, disk, GPUs
# ---------------------------------------------------------------------------------------------------------------------

marker_path() {
  echo "${MARKER_DIR}/$1.done"
}

mark_done() {
  run_or_print mkdir -p "${MARKER_DIR}"
  run_or_print touch "$(marker_path "$1")"
  run_or_print sync
}

have_marker() {
  [ -f "$(marker_path "$1")" ]
}

predecessor_of() {
  case "$1" in
    precheck) echo "" ;;
    convert) echo precheck ;;
    tokenize) echo convert ;;
    smoke) echo tokenize ;;
    probe) echo smoke ;;
    score) echo probe ;;
    main) echo score ;;
    report) echo main ;;
    *) die "unknown phase '$1' (phases: ${ALL_PHASES})" ;;
  esac
}

require_predecessor() {
  local pred
  pred="$(predecessor_of "$1")"
  if [ -z "${pred}" ] || [ "${FORCE}" = "1" ]; then return 0; fi
  case " ${DONE_IN_RUN} " in *" ${pred} "*) return 0 ;; esac
  if have_marker "${pred}"; then return 0; fi
  die "phase $1 needs the marker of phase ${pred} ($(marker_path "${pred}") is missing); run ${pred} first, or FORCE=1 to override."
}

main_steps() {
  local row="${MAX_LENGTH:-16384}"
  if [ -f "${STATE_DIR}/MAIN_STEPS" ]; then
    if [ -f "${STATE_DIR}/ROW_LENGTH" ] && [ "$(cat "${STATE_DIR}/ROW_LENGTH")" != "${row}" ]; then
      die "the step count in ${STATE_DIR}/MAIN_STEPS was computed for rows of $(cat "${STATE_DIR}/ROW_LENGTH") tokens, MAX_LENGTH is now ${row}: run the tokenize phase again"
    fi
    cat "${STATE_DIR}/MAIN_STEPS"
  elif [ -n "${MAIN_STEPS}" ]; then
    echo "${MAIN_STEPS}"
  else
    echo $((TARGET_TOKENS / (row * 8)))
  fi
}

# spend_total: SPEND_PRIOR_USD + (now - ladder start) x USD_PER_NODE_HOUR; the start is LADDER_START, written by the first phase.
spend_total() {
  local started=""
  if [ -f "${START_FILE}" ]; then started="$(cat "${START_FILE}")"; fi
  awk -v prior="${SPEND_PRIOR_USD}" -v rate="${USD_PER_NODE_HOUR}" -v now="$(date +%s)" -v start="${started}" \
    'BEGIN {printf "%.2f", prior + (start == "" ? 0 : (now - start) / 3600 * rate)}'
}

# phase_cost PHASE: the projected spend of one phase in USD (main from the S6 projection when there is one).
phase_cost() {
  case "$1" in
    smoke) echo "${PROJECTED_SMOKE_USD}" ;;
    probe) echo "${PROJECTED_PROBE_USD}" ;;
    score) echo "${PROJECTED_SCORE_USD}" ;;
    main)
      if [ -f "${STATE_DIR}/projected_loop_hours" ] && [ -f "${STATE_DIR}/projected_control_hours" ]; then
        awk -v a="$(cat "${STATE_DIR}/projected_loop_hours")" -v b="$(cat "${STATE_DIR}/projected_control_hours")" -v r="${USD_PER_NODE_HOUR}" \
          'BEGIN {printf "%.2f", (a + b) * r}'
      else
        echo "${PROJECTED_MAIN_USD}"
      fi
      ;;
    *) echo 0 ;;
  esac
}

# require_budget PHASE: refuses every phase but report when spend plus the phase's projected cost would reach SPEND_STOP_USD.
require_budget() {
  if [ "$1" = "report" ]; then return 0; fi
  local total cost
  total="$(spend_total)"
  cost="$(phase_cost "$1")"
  if awk -v t="${total}" -v c="${cost}" -v s="${SPEND_STOP_USD}" 'BEGIN {exit !(t + c >= s)}'; then
    log "ERROR: spend \$${total} plus the projected \$${cost} of phase $1 would reach the \$${SPEND_STOP_USD} stop (hard cap \$${SPEND_HARD_USD}). Stop and report to the owner; nothing more runs here." >&2
    exit 4
  fi
  log "Spend so far: \$${total}; phase $1 projected \$${cost}; stop at \$${SPEND_STOP_USD}."
}

# start_ladder_clock: the first phase of the ladder writes the start time; later invocations never reset it.
start_ladder_clock() {
  if is_dry_run || [ -f "${START_FILE}" ]; then return 0; fi
  mkdir -p "${RUNS_DIR}"
  date +%s >"${START_FILE}"
  log "Ladder clock started: ${START_FILE}"
}

spend_record() {
  local phase="$1" seconds="$2"
  if is_dry_run; then
    dry_print spend_record "${phase}" "${seconds}s at \$${USD_PER_NODE_HOUR}/node-hour"
    return 0
  fi
  mkdir -p "${RUNS_DIR}"
  if [ ! -f "${SPEND_FILE}" ]; then
    printf '| utc | phase | node-hours | usd |\n|---|---|---|---|\n' >"${SPEND_FILE}"
  fi
  awk -v p="${phase}" -v s="${seconds}" -v r="${USD_PER_NODE_HOUR}" -v t="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    'BEGIN {printf "| %s | %s | %.3f | %.2f |\n", t, p, s / 3600, s / 3600 * r}' >>"${SPEND_FILE}"
}

ckpt_gb() {
  if [ -f "${STATE_DIR}/measured_ckpt_gb" ]; then cat "${STATE_DIR}/measured_ckpt_gb"; else echo "${CKPT_GB_ESTIMATE}"; fi
}

require_free_disk() {
  if is_dry_run; then
    dry_print require_free_disk "${DATA_ROOT}" "2 x checkpoint + ${DISK_MARGIN_GB} GB"
    return 0
  fi
  local need avail
  need=$((2 * $(ckpt_gb) + DISK_MARGIN_GB))
  avail="$(df --output=avail -BG "${DATA_ROOT}" | tail -n 1 | tr -dc '0-9')"
  if [ "${avail}" -lt "${need}" ]; then
    die "${DATA_ROOT} has ${avail} GB free, need ${need} GB (2 x $(ckpt_gb) GB checkpoint + ${DISK_MARGIN_GB}). Ask the owner before deleting anything."
  fi
  log "Disk: ${avail} GB free on ${DATA_ROOT}, need ${need} GB."
}

require_idle_gpus() {
  if is_dry_run; then
    dry_print require_idle_gpus all-8-gpus-no-compute-process
    return 0
  fi
  local apps
  apps="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv,noheader)"
  if [ -n "${apps}" ]; then
    log "ERROR: a GPU shows a compute process; refusing to start a GPU phase (gpu_bus_id, pid, name, memory):" >&2
    printf '%s\n' "${apps}" >&2
    exit 1
  fi
}

# remove_inside_runs PATH: the only deletion this script makes; containers write as root, so it runs `sudo -n rm -rf`,
# after checking the path is a non-empty string that resolves strictly inside RUNS_DIR.
remove_inside_runs() {
  local target runs
  [ -n "$1" ] || die "refusing to delete an empty path"
  runs="$(realpath -m -- "${RUNS_DIR}")"
  target="$(realpath -m -- "$1")"
  case "${target}" in
    "${runs}"/?*) ;;
    *) die "refusing to delete ${target}: it is not under ${runs}" ;;
  esac
  if is_dry_run; then
    dry_print sudo -n rm -rf -- "${target}"
    return 0
  fi
  [ -e "${target}" ] || return 0
  sudo -n rm -rf -- "${target}" || die "sudo -n rm -rf ${target} failed (passwordless sudo is needed for root-owned container output)"
}

# require_staging_safe: refuses when RUNS_DIR or TOKENS_DIR would be removed by the documented staging command (rsync
# --delete into WORK_ROOT, which excludes only WORK_ROOT/runs and WORK_ROOT/tokens).
require_staging_safe() {
  local work pair var path keep
  work="$(realpath -m -- "${WORK_ROOT}")"
  for pair in "RUNS_DIR runs" "TOKENS_DIR tokens"; do
    var="${pair% *}"
    path="$(realpath -m -- "${!var}")"
    keep="${work}/${pair#* }"
    case "${path}" in
      "${work}" | "${work}"/*)
        case "${path}" in
          "${keep}" | "${keep}"/*) ;;
          *) die "${var}=${path} is inside ${work} but not under ${keep}: the staging command (${STAGE_CMD}) would delete it. Move it under ${keep}, or out of ${work}." ;;
        esac
        ;;
    esac
  done
}

sample_gpu_memory() {
  if is_dry_run; then
    dry_print sample_gpu_memory "$1" "every-${GPU_SAMPLE_INTERVAL_S}s"
    return 0
  fi
  : >"$1"
  (
    while :; do
      printf '%s,%s\n' "$(date +%s)" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd, -)" >>"$1"
      sleep "${GPU_SAMPLE_INTERVAL_S}"
    done
  ) &
  GPU_SAMPLER_PID=$!
}

stop_gpu_sampler() {
  if [ -n "${GPU_SAMPLER_PID}" ]; then
    kill "${GPU_SAMPLER_PID}" 2>/dev/null || true
    wait "${GPU_SAMPLER_PID}" 2>/dev/null || true
    GPU_SAMPLER_PID=""
  fi
}

peak_gpu_mib() {
  awk -F, 'NF > n {n = NF} {for (i = 2; i <= NF; i++) if ($i + 0 > m[i]) m[i] = $i + 0}
    END {
      if (n < 2) {print "no samples"; exit}
      for (i = 2; i <= n; i++) {out = out (i > 2 ? " " : "") "gpu" i - 2 "=" m[i] + 0; if (m[i] > mx) mx = m[i]}
      print out " max=" mx + 0 " MiB"
    }' "$1"
}

has_checkpoint() {
  [ -f "$1/checkpoint-$2/trainer_state.json" ]
}

# ---------------------------------------------------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------------------------------------------------

phase_precheck() {
  require_staging_safe
  log "Stage the code with exactly this command (the excludes keep the runs and the token folder):"
  log "  ${STAGE_CMD}"
  require_idle_gpus
  if is_dry_run; then
    dry_print check_inputs "${SOURCE_MODEL}/config.json" "${HELDOUT}" "${INTAKE_DIR}/train-*.jsonl.zst" "${WORK_ROOT}/${CFG}"
    dry_print check_gpu_count 8
    dry_print check_sidecar_unset host-and-container
    dry_print check_halo_path "${WORK_ROOT}/halo/__init__.py"
  else
    [ -f "${SOURCE_MODEL}/config.json" ] || die "${SOURCE_MODEL}/config.json is missing"
    [ -f "${HELDOUT}" ] || die "${HELDOUT} is missing"
    compgen -G "${INTAKE_DIR}/train-*.jsonl.zst" >/dev/null || die "no ${INTAKE_DIR}/train-*.jsonl.zst"
    [ -f "${WORK_ROOT}/${CFG}" ] || die "${WORK_ROOT}/${CFG} is missing: stage the code to ${WORK_ROOT} first"
    local gpus
    gpus="$(nvidia-smi -L | wc -l)"
    [ "${gpus}" -eq 8 ] || die "the node shows ${gpus} GPUs, expected 8"
    [ -z "${HALO_INKLING2_NEXT_SIDECAR:-}" ] || die "HALO_INKLING2_NEXT_SIDECAR is set in this shell; unset it"
  fi
  require_free_disk
  if is_dry_run; then
    run_container precheck none -- python -c "import os, halo; print(halo.__file__, bool(os.environ.get('HALO_INKLING2_NEXT_SIDECAR')))"
  else
    local out
    out="$(run_container precheck none -- python -c "import os, halo; print(halo.__file__, bool(os.environ.get('HALO_INKLING2_NEXT_SIDECAR')))" | tail -n 1)"
    [ "${out}" = "${WORK_ROOT}/halo/__init__.py False" ] || die "the container reports '${out}', expected '${WORK_ROOT}/halo/__init__.py False'"
    mkdir -p "${MARKER_DIR}" "${LOG_DIR}" "${SMOKE_DIR}" "${SCORE_DIR}" "${STATE_DIR}"
  fi
  log "S0 passed."
  mark_done precheck
}

# check_hardlinks: S1's bar. Every source shard is the same inode in the converted directory (a symlink counts only
# across filesystems), the message shard, the merged index and the provenance file exist.
check_hardlinks() {
  if is_dry_run; then
    dry_print check_hardlinks "${SOURCE_MODEL}" "${LOOP_MODEL}"
    return 0
  fi
  local f name n=0
  for f in "${SOURCE_MODEL}"/model-*.safetensors; do
    name="$(basename "${f}")"
    [ -e "${LOOP_MODEL}/${name}" ] || die "S1: ${LOOP_MODEL}/${name} is missing"
    if [ "$(stat -c %i "${f}")" != "$(stat -c %i "${LOOP_MODEL}/${name}")" ]; then
      die "S1: ${LOOP_MODEL}/${name} is not a hard link of ${f} (different inode)"
    fi
    n=$((n + 1))
  done
  [ "${n}" -gt 0 ] || die "S1: ${SOURCE_MODEL} holds no model-*.safetensors"
  local need
  for need in model-loop-messages.safetensors model.safetensors.index.json loop_conversion.json config.json; do
    [ -f "${LOOP_MODEL}/${need}" ] || die "S1: ${LOOP_MODEL}/${need} is missing"
  done
  log "S1: ${n} source shards are hard links; message shard, index and provenance present."
}

phase_convert() {
  run_or_print mkdir -p "${LOG_DIR}"
  if ! is_dry_run && [ -e "${LOOP_MODEL}" ]; then
    [ -f "${LOOP_MODEL}/loop_conversion.json" ] || die "${LOOP_MODEL} exists without loop_conversion.json; this script deletes nothing there. Move it away or set LOOP_MODEL."
    log "Reusing the existing conversion in ${LOOP_MODEL}."
  else
    cmd_convert
  fi
  check_hardlinks
  mark_done convert
}

phase_tokenize() {
  run_or_print mkdir -p "${LOG_DIR}" "${STATE_DIR}"
  local row="${MAX_LENGTH:-16384}"
  if ! is_dry_run && [ -f "${TOKENS_DIR}/writer_report.json" ]; then
    log "Reusing the token folder ${TOKENS_DIR} (writer_report.json present)."
  elif ! is_dry_run && compgen -G "${TOKENS_DIR}/*.ds" >/dev/null; then
    die "${TOKENS_DIR} holds .ds files but no writer_report.json, which the writer writes last: an interrupted write. Remove the folder (it is outside RUNS_DIR, so this script will not) and run tokenize again."
  else
    cmd_tokenize
  fi
  if is_dry_run; then
    dry_print set_main_steps_from_writer_report "${TOKENS_DIR}/writer_report.json"
  else
    local total stored steps want out per_step=$((row * 8))
    out="$(loop_tool steps "${TOKENS_DIR}" "${row}" 8)" || die "${out}"
    read -r total stored steps <<<"${out}"
    if [ "${stored}" != "${row}" ]; then
      log "Row length is ${row}, the folder was written for ${stored}: step count recomputed from the per-file token counts of writer_report.json."
    fi
    want="${MAIN_STEPS:-$((TARGET_TOKENS / per_step))}"
    [ "${steps}" -ge "${PROBE_STEP}" ] || die "the token folder holds ${total} tokens, ${steps} steps of ${per_step}, fewer than the ${PROBE_STEP} probe steps"
    if [ "${steps}" -lt "${want}" ]; then
      log "WARN: ${total} tokens allow ${steps} steps, not ${want}; both arms use ${steps}."
      want="${steps}"
    fi
    echo "${want}" >"${STATE_DIR}/MAIN_STEPS"
    echo "${row}" >"${STATE_DIR}/ROW_LENGTH"
    log "Token folder: ${total} tokens; main run = ${want} steps of ${per_step} tokens (row length ${row})."
  fi
  mark_done tokenize
}

smoke_s2() {
  require_idle_gpus
  run_or_print mkdir -p "${SMOKE_DIR}"
  cmd_lazy_load_row inkling2
  LOG_APPEND=1 cmd_lazy_load_row inkling2_loop
  log "S2: both tiny lazy-load rows exited 0 (read ${SMOKE_DIR}/s2.log for their lines)."
}

# smoke_score_point LABEL CFG MODEL PASSES: one scoring process on the 32-document subset, output SMOKE_DIR/s3_LABEL.json.
smoke_score_point() {
  cmd_score "${SMOKE_DIR}/s3_$1.log" "$2" "$3" "${SMOKE_DIR}/heldout32.jsonl.zst" base "$4" "${SMOKE_DIR}/s3_$1.json"
}

smoke_s3() {
  require_idle_gpus
  run_or_print mkdir -p "${SMOKE_DIR}"
  local src_cfg="${SMOKE_DIR}/yaml_source_model.yaml"
  if is_dry_run; then
    cmd_subset "${SMOKE_DIR}/heldout32.jsonl.zst"
    dry_print drop_modules_to_save "${WORK_ROOT}/${CFG}" "${src_cfg}"
  else
    cmd_subset "${SMOKE_DIR}/heldout32.jsonl.zst"
    # The release has no message modules, so its copy of the config carries no modules_to_save.
    awk '/^lora_modules_to_save:/ {skip = 1; next} skip && /^[[:space:]]*-/ {next} {skip = 0; print}' "${WORK_ROOT}/${CFG}" >"${src_cfg}"
  fi
  smoke_score_point a "${src_cfg}" "${SOURCE_MODEL}" 1
  smoke_score_point b "${CFG}" "${LOOP_MODEL}" 1,2,3,4
  smoke_score_point c "${CFG}" "${LOOP_MODEL}" 1
  if is_dry_run; then
    dry_print check_identity "${SMOKE_DIR}"/s3_{a,b,c}.json
  else
    local d="${SMOKE_DIR}"
    loop_tool identity "${d}/s3_a.json#base#1" "${d}/s3_b.json#base#1" "${d}/s3_b.json#base#2" "${d}/s3_b.json#base#3" "${d}/s3_b.json#base#4" "${d}/s3_c.json#base#1"
    log "S3 passed: logprob sha256 equal across the six points."
  fi
}

smoke_s4() {
  require_idle_gpus
  require_free_disk
  run_or_print mkdir -p "${SMOKE_DIR}"
  remove_inside_runs "${SMOKE_DIR}/train"
  local rc=0
  sample_gpu_memory "${SMOKE_DIR}/gpu_s4.csv"
  trap 'stop_gpu_sampler' EXIT
  if CONTAINER_LIMIT_MIN="${SMOKE_TIMEOUT_MIN}" cmd_train "${SMOKE_DIR}/s4.log" "${SMOKE_SCHEDULE}" "${SMOKE_DIR}/train" 8 \
    --save_steps=4 --save_total_limit=3 --overwrite_output_dir=true; then
    rc=0
  else
    rc=$?
  fi
  stop_gpu_sampler
  [ "${rc}" -eq 0 ] || die "S4: the trainer exited $(rc_reason "${rc}"); see ${SMOKE_DIR}/s4.log"
  if is_dry_run; then
    dry_print check_s4 "${SMOKE_DIR}/s4.log"
    return 0
  fi
  log "S4 sampler peak: $(peak_gpu_mib "${SMOKE_DIR}/gpu_s4.csv")"
  loop_tool parse "${SMOKE_DIR}/s4.log" "${SMOKE_DIR}/s4_steps.tsv" --first-step 1 --save-steps 4
  loop_tool check "${SMOKE_DIR}/s4_steps.tsv" --expect "${SMOKE_SCHEDULE#seq:}" --grads \
    --max-peak-gib "${S4_PEAK_MAX_GIB}" --sampler "${SMOKE_DIR}/gpu_s4.csv" --slow "${S4_SLOW_FACTOR}"
  has_checkpoint "${SMOKE_DIR}/train" 4 || die "S4: checkpoint-4 is missing"
  has_checkpoint "${SMOKE_DIR}/train" 8 || die "S4: checkpoint-8 is missing"
  log "S4 passed."
}

smoke_s5() {
  require_idle_gpus
  has_checkpoint "${SMOKE_DIR}/train" 8 || is_dry_run || die "S5 needs ${SMOKE_DIR}/train/checkpoint-8 from S4"
  local rc=0
  # A retry must resume from checkpoint-8 again, not from the checkpoint-10 a failed attempt left.
  remove_inside_runs "${SMOKE_DIR}/train/checkpoint-10"
  if CONTAINER_LIMIT_MIN="${SMOKE_TIMEOUT_MIN}" cmd_train "${SMOKE_DIR}/s5.log" "${SMOKE_SCHEDULE}" "${SMOKE_DIR}/train" 10 \
    --save_steps=4 --save_total_limit=3 --resume_from_checkpoint=true; then
    rc=0
  else
    rc=$?
  fi
  [ "${rc}" -eq 0 ] || die "S5: the trainer exited $(rc_reason "${rc}"); see ${SMOKE_DIR}/s5.log"
  if is_dry_run; then
    dry_print check_s5 "${SMOKE_DIR}/s5.log" "${SMOKE_DIR}/train/checkpoint-8"
    cmd_tensor_check "${SMOKE_DIR}/train/checkpoint-8"
    return 0
  fi
  grep -E 'Resuming from checkpoint: .*checkpoint-8' "${SMOKE_DIR}/s5.log" >/dev/null || die "S5: no 'Resuming from checkpoint' line for checkpoint-8"
  if grep -iE 'warm[ -]restart' "${SMOKE_DIR}/s5.log" | grep -viE 'explicitly accept' >/dev/null; then
    die "S5: the resume log mentions a warm restart"
  fi
  loop_tool parse "${SMOKE_DIR}/s5.log" "${SMOKE_DIR}/s5_steps.tsv" --first-step 9 --save-steps 4
  loop_tool check "${SMOKE_DIR}/s5_steps.tsv" --expect "$(echo "${SMOKE_SCHEDULE#seq:}" | cut -d, -f1-2)" --grads
  cmd_tensor_check "${SMOKE_DIR}/train/checkpoint-8"
  log "S5 passed."
}

# S7: one scoring run on S3's 32 documents over base and the smoke's checkpoint-8 at 1 and 3 passes.
smoke_s7() {
  require_idle_gpus
  local ckpt="${SMOKE_DIR}/train/checkpoint-8" d="${SMOKE_DIR}"
  if ! is_dry_run; then
    has_checkpoint "${SMOKE_DIR}/train" 8 || die "S7 needs ${ckpt} from S4"
    [ -f "${d}/heldout32.jsonl.zst" ] && [ -f "${d}/s3_b.json" ] || die "S7 needs S3's ${d}/heldout32.jsonl.zst and ${d}/s3_b.json"
  fi
  cmd_score "${d}/s7.log" "${CFG}" "${LOOP_MODEL}" "${d}/heldout32.jsonl.zst" "base,${ckpt}" 1,3 "${d}/s7.json"
  if is_dry_run; then
    dry_print check_restore "${d}/s3_b.json" "${d}/s7.json"
    return 0
  fi
  loop_tool restore "${d}/s3_b.json#base#1" "${d}/s7.json#base#1" "${d}/s7.json#${ckpt}#1" "${d}/s7.json#${ckpt}#3"
  log "S7 passed: base equals S3, the adapters and the message gates come back from checkpoint-8."
}

# S8: the control arm's resume path: one pass, no message gradient at any step, resume from checkpoint-2.
smoke_s8() {
  require_idle_gpus
  require_free_disk
  local dir="${SMOKE_DIR}/control_resume" rc=0
  run_or_print mkdir -p "${SMOKE_DIR}"
  remove_inside_runs "${dir}"
  if CONTAINER_LIMIT_MIN="${SMOKE_TIMEOUT_MIN}" cmd_train "${SMOKE_DIR}/s8a.log" seq:1 "${dir}" 3 \
    --save_steps=2 --save_total_limit=3 --overwrite_output_dir=true; then
    rc=0
  else
    rc=$?
  fi
  [ "${rc}" -eq 0 ] || die "S8: the first run exited $(rc_reason "${rc}"); see ${SMOKE_DIR}/s8a.log"
  # The final save of step 3 would be the newest checkpoint; the resume must start from the one at step 2.
  remove_inside_runs "${dir}/checkpoint-3"
  if CONTAINER_LIMIT_MIN="${SMOKE_TIMEOUT_MIN}" cmd_train "${SMOKE_DIR}/s8b.log" seq:1 "${dir}" 4 \
    --save_steps=2 --save_total_limit=3 --resume_from_checkpoint=true; then
    rc=0
  else
    rc=$?
  fi
  [ "${rc}" -eq 0 ] || die "S8: the resumed run exited $(rc_reason "${rc}"); see ${SMOKE_DIR}/s8b.log"
  if is_dry_run; then
    dry_print check_s8 "${SMOKE_DIR}/s8a.log" "${SMOKE_DIR}/s8b.log"
    return 0
  fi
  grep -E 'Resuming from checkpoint: .*checkpoint-2' "${SMOKE_DIR}/s8b.log" >/dev/null || die "S8: no 'Resuming from checkpoint' line for checkpoint-2"
  if grep -iE 'warm[ -]restart' "${SMOKE_DIR}/s8b.log" | grep -viE 'explicitly accept' >/dev/null; then
    die "S8: the resume log mentions a warm restart"
  fi
  loop_tool parse "${SMOKE_DIR}/s8a.log" "${SMOKE_DIR}/s8a_steps.tsv" --first-step 1 --save-steps 2
  loop_tool check "${SMOKE_DIR}/s8a_steps.tsv" --expect 1,1,1 --grads
  loop_tool parse "${SMOKE_DIR}/s8b.log" "${SMOKE_DIR}/s8b_steps.tsv" --first-step 3 --save-steps 2
  loop_tool check "${SMOKE_DIR}/s8b_steps.tsv" --expect 1,1 --grads
  log "S8 passed: steps 1-3, then 3-4 after the resume from checkpoint-2, all finite with no message gradient."
}

smoke_s6() {
  if is_dry_run; then
    dry_print check_s6 "${SMOKE_DIR}/train/checkpoint-8" "${SMOKE_DIR}/s4_steps.tsv" "${MAX_LOOP_HOURS}h"
    remove_smoke_folders
    return 0
  fi
  local kb gb out
  if [ -d "${SMOKE_DIR}/train/checkpoint-8" ]; then
    kb="$(du -sk "${SMOKE_DIR}/train/checkpoint-8" | cut -f1)"
    gb=$(((kb + 1048575) / 1048576))
    echo "${gb}" >"${STATE_DIR}/measured_ckpt_gb"
    log "S6: one checkpoint is $(du -sh "${SMOKE_DIR}/train/checkpoint-8" | cut -f1) (${gb} GB used for the disk bar)."
  elif [ -f "${STATE_DIR}/measured_ckpt_gb" ]; then
    log "S6: the smoke checkpoints are already removed; the size measured earlier ($(ckpt_gb) GB) stands."
  else
    die "S6 needs ${SMOKE_DIR}/train/checkpoint-8 from S4"
  fi
  [ -f "${SMOKE_DIR}/s4_steps.tsv" ] || die "S6 needs ${SMOKE_DIR}/s4_steps.tsv from S4"
  out="$(loop_tool project "${SMOKE_DIR}/s4_steps.tsv" "$(main_steps)" "${LOOP_SCHEDULE}" "${MAX_LOOP_HOURS}")" || {
    printf '%s\n' "${out}"
    log "S6 failed. Fallback before asking: span 18-35 (SPAN_START=18, re-run S1, S3, S4)."
    return 1
  }
  printf '%s\n' "${out}"
  echo "${out}" | sed -n 's/^projected_hours=//p' >"${STATE_DIR}/projected_loop_hours"
  loop_tool project "${SMOKE_DIR}/s4_steps.tsv" "$(main_steps)" "${CONTROL_SCHEDULE}" 1000 | sed -n 's/^projected_hours=//p' >"${STATE_DIR}/projected_control_hours"
  log "S6 passed: projected loop arm $(cat "${STATE_DIR}/projected_loop_hours") h, control arm $(cat "${STATE_DIR}/projected_control_hours") h, for $(main_steps) steps."
  remove_smoke_folders
}

smoke_step_done() {
  case " ${SMOKE_DONE_IN_RUN} " in *" $1 "*) return 0 ;; esac
  have_marker "smoke_$1"
}

# remove_smoke_folders: the smoke's training and control-resume folders, once S7 and S8 have used them.
remove_smoke_folders() {
  if ! smoke_step_done S7 || ! smoke_step_done S8; then
    log "S6: the smoke folders stay: S7 and S8 have not both passed, and they read checkpoint-8 and the control-resume folder."
    return 0
  fi
  local folder size
  for folder in "${SMOKE_DIR}/train" "${SMOKE_DIR}/control_resume"; do
    if is_dry_run; then
      remove_inside_runs "${folder}"
    elif [ -d "${folder}" ]; then
      size="$(du -sh "${folder}" | cut -f1)"
      remove_inside_runs "${folder}"
      log "S6: removed ${folder} (${size}) so the main phase's disk check sees the free space."
    fi
  done
}

phase_smoke() {
  local step
  run_or_print mkdir -p "${SMOKE_DIR}" "${STATE_DIR}"
  for step in ${SMOKE_STEPS}; do
    case " ${SMOKE_ALL} " in *" ${step} "*) ;; *) die "unknown smoke step '${step}' (steps: ${SMOKE_ALL})" ;; esac
  done
  for step in ${SMOKE_STEPS}; do
    log "--- smoke ${step} ---"
    case "${step}" in
      S1) check_hardlinks ;;
      S2) smoke_s2 ;;
      S3) smoke_s3 ;;
      S4) smoke_s4 ;;
      S5) smoke_s5 ;;
      S6) smoke_s6 ;;
      S7) smoke_s7 ;;
      S8) smoke_s8 ;;
    esac
    SMOKE_DONE_IN_RUN="${SMOKE_DONE_IN_RUN} ${step}"
    mark_done "smoke_${step}"
  done
  local all=1
  for step in ${SMOKE_ALL}; do
    case " ${SMOKE_STEPS} " in *" ${step} "*) continue ;; esac
    if ! have_marker "smoke_${step}"; then all=0; fi
  done
  if [ "${all}" = "1" ]; then
    mark_done smoke
  else
    log "Smoke sub-steps done so far are marked; the smoke marker waits for all of: ${SMOKE_ALL}."
    exit 10
  fi
}

# train_arm NAME SCHEDULE OUTPUT_DIR TARGET_STEP LIMIT_MIN [FLAG...]: trains one arm to TARGET_STEP's checkpoint (skipped
# when present) under a time limit of LIMIT_MIN minutes.
train_arm() {
  local name="$1" schedule="$2" out="$3" target="$4" limit="$5"
  shift 5
  if has_checkpoint "${out}" "${target}" && ! is_dry_run; then
    log "Arm ${name}: ${out}/checkpoint-${target} exists; not training again."
    return 0
  fi
  require_idle_gpus
  require_free_disk
  run_or_print mkdir -p "${out}"
  local fresh=(--overwrite_output_dir=true) rc=0
  if ! is_dry_run && compgen -G "${out}/checkpoint-*/trainer_state.json" >/dev/null; then
    fresh=(--resume_from_checkpoint=true)
  fi
  sample_gpu_memory "${out}/gpu_${target}.csv"
  trap 'stop_gpu_sampler' EXIT
  if CONTAINER_LIMIT_MIN="${limit}" cmd_train "${LOG_DIR}/train_${name}_${target}.log" "${schedule}" "${out}" "$(main_steps)" "${fresh[@]}" "$@"; then
    rc=0
  else
    rc=$?
  fi
  stop_gpu_sampler
  [ "${rc}" -eq 0 ] || die "arm ${name}: the trainer exited $(rc_reason "${rc}"); see ${LOG_DIR}/train_${name}_${target}.log"
  if is_dry_run; then
    dry_print check_arm "${name}" "${out}/checkpoint-${target}" finite-loss
    return 0
  fi
  has_checkpoint "${out}" "${target}" || die "arm ${name}: ${out}/checkpoint-${target} was not written"
  loop_tool parse "${LOG_DIR}/train_${name}_${target}.log" "${out}/steps_${target}.tsv"
  loop_tool check "${out}/steps_${target}.tsv" --min-records 1
  log "Arm ${name}: peak $(peak_gpu_mib "${out}/gpu_${target}.csv")"
}

# main_limit_min ARM: 1.5 x the S6 projection of that arm in minutes, at least MAIN_TIMEOUT_FLOOR_MIN.
main_limit_min() {
  local file="${STATE_DIR}/projected_$1_hours" hours=0
  if [ -f "${file}" ]; then hours="$(cat "${file}")"; fi
  awk -v h="${hours}" -v f="${MAIN_TIMEOUT_FACTOR}" -v floor="${MAIN_TIMEOUT_FLOOR_MIN}" \
    'BEGIN {m = int(h * f * 60 + 0.999); print (m > floor ? m : floor)}'
}

phase_probe() {
  run_or_print mkdir -p "${LOG_DIR}"
  local flags=("--loop_stop_after_step=${PROBE_STEP}" "--save_steps=${PROBE_STEP}")
  train_arm loop "${LOOP_SCHEDULE}" "${LOOP_OUT}" "${PROBE_STEP}" "${PROBE_TIMEOUT_MIN}" "${flags[@]}"
  train_arm control "${CONTROL_SCHEDULE}" "${CONTROL_OUT}" "${PROBE_STEP}" "${PROBE_TIMEOUT_MIN}" "${flags[@]}"
  mark_done probe
}

# score_stage STAGE STEP LOOP_PASSES CONTROL_PASSES: two scoring processes, so B0 and B0_repeat come from different ones.
score_stage() {
  local stage="$1" step="$2" loop_passes="$3" control_passes="$4"
  require_idle_gpus
  run_or_print mkdir -p "${SCORE_DIR}"
  cmd_score "${LOG_DIR}/score_${stage}_loop.log" "${CFG}" "${LOOP_MODEL}" "${HELDOUT}" "base,${LOOP_OUT}/checkpoint-${step}" "${loop_passes}" "${SCORE_DIR}/${stage}_loop.json"
  cmd_score "${LOG_DIR}/score_${stage}_control.log" "${CFG}" "${LOOP_MODEL}" "${HELDOUT}" "base,${CONTROL_OUT}/checkpoint-${step}" "${control_passes}" "${SCORE_DIR}/${stage}_control.json"
  if is_dry_run; then
    dry_print check_scores "${stage}" B0_repeat-equals-B0
    return 0
  fi
  local l="${SCORE_DIR}/${stage}_loop.json" c="${SCORE_DIR}/${stage}_control.json"
  if loop_tool same "${l}#base#1" "${c}#base#1"; then
    rm -f "${STATE_DIR}/NOISE_RULE"
    log "B0_repeat equals B0 for every document."
  else
    echo "B0_repeat differs from B0 (${stage})" >"${STATE_DIR}/NOISE_RULE"
    log "WARN: B0_repeat differs from B0: the report needs the noise rule (eps = 3 x |bpb(B0_repeat) - bpb(B0)|)."
  fi
  if [ "${stage}" = "main" ]; then
    loop_tool same "${c}#${CONTROL_OUT}#1" "${c}#${CONTROL_OUT}#3" || log "WARN: control@T3 is not bitwise equal to control@T1 (reported, no bar)."
  fi
}

phase_score() {
  score_stage probe "${PROBE_STEP}" 1,2,3 1
  local report="${RUNS_DIR}/report_probe.md" verdict="${PROBE_VERDICT}"
  cmd_report "${LOG_DIR}/report_probe.log" "${report}" probe "${PROBE_STEP}" --probe
  if is_dry_run; then
    dry_print read_probe_verdict "${report}"
    mark_done score
    return 0
  fi
  if [ -z "${verdict}" ]; then
    if grep -qE '^\*\*PROBE: STOP' "${report}"; then
      verdict=stop
    elif grep -qE '^\*\*PROBE: CONTINUE' "${report}"; then
      verdict=continue
    else
      die "${report} has no '**PROBE: STOP...' or '**PROBE: CONTINUE' line; read it and rerun with PROBE_VERDICT=continue|stop"
    fi
  fi
  if [ "${verdict}" = "stop" ]; then
    log "PROBE STOP: a pre-registered stop rule fired (see ${report}). Report to the owner; main does not start."
    exit 3
  fi
  log "Probe rules passed; main may start."
  mark_done score
}

phase_main() {
  run_or_print mkdir -p "${LOG_DIR}"
  local steps flags
  steps="$(main_steps)"
  flags=("--save_steps=${MAIN_SAVE_STEPS}")
  if is_dry_run || [ -f "${STATE_DIR}/projected_loop_hours" ]; then
    log "Main run: ${steps} steps; projected loop arm $(cat "${STATE_DIR}/projected_loop_hours" 2>/dev/null || echo '<from S6>') h."
  fi
  train_arm loop "${LOOP_SCHEDULE}" "${LOOP_OUT}" "${steps}" "$(main_limit_min loop)" "${flags[@]}"
  train_arm control "${CONTROL_SCHEDULE}" "${CONTROL_OUT}" "${steps}" "$(main_limit_min control)" "${flags[@]}"
  score_stage main "${steps}" 1,2,3,4 1,3
  mark_done main
}

phase_report() {
  local report="${RUNS_DIR}/report_main.md"
  cmd_report "${LOG_DIR}/report_main.log" "${report}" main "$(main_steps)"
  if is_dry_run; then
    dry_print print_verdict_words "${report}"
  else
    if [ -f "${STATE_DIR}/NOISE_RULE" ]; then log "Noise rule applies: $(cat "${STATE_DIR}/NOISE_RULE")"; fi
    { grep -hE '^\*\*VERDICT:' "${report}" || true; } | while IFS= read -r line; do log "VERDICT: ${line}"; done
    log "Run-to-run rule: if -0.50% < rel <= -0.25%, train one more control with seed 43 before calling GO. Read ${report}."
  fi
  mark_done report
}

# ---------------------------------------------------------------------------------------------------------------------

run_phase() {
  local name="$1" started rc
  CURRENT_PHASE="${name}"
  predecessor_of "${name}" >/dev/null
  require_predecessor "${name}"
  require_budget "${name}"
  if [ "${name}" != "report" ]; then start_ladder_clock; fi
  log "=== phase ${name} ==="
  started="${SECONDS}"
  set +e
  (
    set -e
    "phase_${name}"
  )
  rc=$?
  set -e
  spend_record "${name}" $((SECONDS - started))
  if [ "${rc}" -eq 10 ]; then
    log "phase ${name} stopped after a partial run; later phases need all of it."
    exit 0
  fi
  if [ "${rc}" -ne 0 ]; then
    log "ERROR: phase ${name} ended with status ${rc}." >&2
    exit "${rc}"
  fi
  DONE_IN_RUN="${DONE_IN_RUN} ${name}"
  log "phase ${name} complete."
}

for phase in ${PHASES}; do
  predecessor_of "${phase}" >/dev/null
done
require_staging_safe
for phase in ${PHASES}; do
  run_phase "${phase}"
done
