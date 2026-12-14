#!/usr/bin/env bash
# Assemble the iter-3 per-turn SFT file on CPU: optionally merge teachers, decontaminate against the previous SFT
# file and every eval file, optionally add RAFT rollouts from harvest journals, then expand to per-turn rows.
#
# Required: OUT_DIR PREV_SFT EFFORT TOKENIZER_PATH.
# Optional: TEACHER_JSONLS (space-separated; empty or unset skips the merge and builds from an empty teacher file)
#   PREV_SFT_KEEP_SOURCES (space-separated `source` prefixes; when set, only matching PREV_SFT rows are used)
#   PYTHON PIPE_DIR DIGEST_JSON MAX_SFT_PER_ENV MAX_TURN_ROWS MAX_ROW_TOKENS MAX_TARGET_TURN_TOKENS
#   RAFT_MAX_PER_ENV RAFT_MAX_PER_PROMPT EVAL_DATA_DIR DRY_RUN=1 (print the commands only).
#   FOLLOWUP_USER_TURN_SOURCES (space-separated `source` prefixes): rows from teacher or previous-SFT files whose
#   source starts with one of these may hold user messages after the first assistant turn; every other row keeps
#   the rule that rejects them.
#   FLAGGED_JSONL (flagged-trajectory records from audit_trajectories_whitecircle.py --flagged-out): drop those
#   trajectories from the selected file before expansion.
# MAX_TARGET_TURN_TOKENS (default 2000, 0 = off) drops rows whose target turn is longer; it mirrors the eval's
#   2048-token turn limit with a small margin, since a cut turn is never graded.
# KEEP_EFFORT_SOURCES (default "inkling_iter6_anchor bedrock_teacher"): rows whose `source` contains one of these
#   keep their own effort label instead of EFFORT (anchors, and teachers that only expose reasoning summaries);
#   set it to an empty string to relabel every row.
# Length-based effort labels (all unset = every relabelled row takes EFFORT; needs the tokenizer):
#   EFFORT_SPLIT_TOKENS N: a relabelled row whose target turn generates more than N tokens takes EFFORT_ABOVE
#     (default high) instead of EFFORT; or, instead of a fixed N, EFFORT_REFERENCE_SOURCES (space-separated `source`
#     substrings): N is the EFFORT_REFERENCE_QUANTILE (default 0.9) of those trajectories' target-turn tokens,
#     clamped to EFFORT_SPLIT_MIN (default 512) and EFFORT_SPLIT_MAX (default 1024). KEEP_EFFORT_SOURCES rows keep
#     their own label. EFFORT_SPLIT_MEASURE (turn, the default, or reasoning = the reasoning text alone; bounds
#     default 150 / 400) picks what is compared; EFFORT_SPLIT_EXEMPT_SOURCES (space-separated `source` substrings):
#     those rows always take EFFORT. EFFORT_SPLIT_MATCH_REFERENCE=1 (needs EFFORT_REFERENCE_SOURCES): rows above
#     the split keep EFFORT in the share the reference has in each upper quantile bin.
# With RAFT_JOURNAL (harvest journals, e.g. hinted re-solve runs; space-separated) also RAFT_PROMPTS_JSONL
# (required; one prompts file per journal, same count) and RAFT_SERVED_MODEL_NAMES, RAFT_MAX_PROMPTS (a number, or
# `auto` = the non-empty lines of each prompts file), RAFT_SEED (which must equal the sampling run's). The journals
# are selected in order, each run extending the previous run's output. RAFT_SELECTION_MODE (default efficient)
# picks which wins of a prompt are kept (median, shortest, efficient or reasoned); a kept trajectory must also fit
# MAX_ROW_TOKENS as one sequence. RAFT_SKIP_ALWAYS_SOLVED=1 keeps no win of a prompt whose completed attempts all
# passed, once it has RAFT_ALWAYS_SOLVED_MIN_ATTEMPTS of them (default: the harvester's 2).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python3}"
MAX_SFT_PER_ENV="${MAX_SFT_PER_ENV:-60}"
MAX_TURN_ROWS="${MAX_TURN_ROWS:-8}"
MAX_ROW_TOKENS="${MAX_ROW_TOKENS:-28000}"
MAX_TARGET_TURN_TOKENS="${MAX_TARGET_TURN_TOKENS:-2000}"
KEEP_EFFORT_SOURCES="${KEEP_EFFORT_SOURCES-inkling_iter6_anchor bedrock_teacher}"
RAFT_MAX_PER_ENV="${RAFT_MAX_PER_ENV:-40}"
RAFT_MAX_PER_PROMPT="${RAFT_MAX_PER_PROMPT:-2}"
RAFT_SELECTION_MODE="${RAFT_SELECTION_MODE:-efficient}"
RAFT_ALWAYS_SOLVED_MIN_ATTEMPTS="${RAFT_ALWAYS_SOLVED_MIN_ATTEMPTS:-}"
RAFT_SERVED_MODEL_NAMES="${RAFT_SERVED_MODEL_NAMES:-stage1-sft,stage2-final}"
RAFT_MAX_PROMPTS="${RAFT_MAX_PROMPTS:-120}"
RAFT_SEED="${RAFT_SEED:-20261203}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-$REPO_ROOT/competition/data}"
LEGACY_EVALS=(cobalt_mcc_eval_holdout cobalt_heldout_factors_eval)
NEWER_EVALS=(cobalt_heldout_factors_dev cobalt_heldout_factors_test cobalt_sealed_holdout_dev cobalt_sealed_holdout_test)

die() { echo "error: $*" >&2; exit 1; }

for name in OUT_DIR PREV_SFT EFFORT TOKENIZER_PATH; do
  [[ -n "${!name:-}" ]] || die "$name is required"
done
[[ -z "${RAFT_JOURNAL:-}" || -n "${RAFT_PROMPTS_JSONL:-}" ]] || die "RAFT_PROMPTS_JSONL is required with RAFT_JOURNAL"

# A missing input is an error even under DRY_RUN, so a dry run proves the inputs exist.
require_file() { [[ -f "$1" ]] || die "missing input file: $1"; }
require_file "$PREV_SFT"
read -r -a teacher_files <<< "${TEACHER_JSONLS:-}"
for file in ${teacher_files[@]+"${teacher_files[@]}"}; do require_file "$file"; done
[[ -d "$TOKENIZER_PATH" ]] || die "missing tokenizer directory: $TOKENIZER_PATH"
read -r -a raft_journals <<< "${RAFT_JOURNAL:-}"
read -r -a raft_prompts <<< "${RAFT_PROMPTS_JSONL:-}"
[[ ${#raft_journals[@]} -eq ${#raft_prompts[@]} ]] ||
  die "RAFT_JOURNAL lists ${#raft_journals[@]} files but RAFT_PROMPTS_JSONL lists ${#raft_prompts[@]}"
for file in ${raft_journals[@]+"${raft_journals[@]}"} ${raft_prompts[@]+"${raft_prompts[@]}"}; do require_file "$file"; done
[[ -z "${DIGEST_JSON:-}" ]] || require_file "$DIGEST_JSON"
[[ -z "${FLAGGED_JSONL:-}" ]] || require_file "$FLAGGED_JSONL"
[[ -z "${PIPE_DIR:-}" ]] || [[ -d "$PIPE_DIR" ]] || die "missing directory: $PIPE_DIR"
eval_files=()
for name in "${LEGACY_EVALS[@]}" "${NEWER_EVALS[@]}"; do
  require_file "$EVAL_DATA_DIR/$name.jsonl"
  eval_files+=("$EVAL_DATA_DIR/$name.jsonl")
done

run() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '+'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

SCRIPTS="$REPO_ROOT/scripts/before_training"
MERGED="$OUT_DIR/teachers_merged.jsonl"
ITER3_SFT="$OUT_DIR/cobalt_mcc_sft_iter3_train.jsonl"
RAFT_SFT="$OUT_DIR/sft_iter3_plus_raft.jsonl"
UNFLAGGED_SFT="$OUT_DIR/sft_iter3_unflagged.jsonl"
FLAG_FILTER_REPORT="$OUT_DIR/flag_filter_report.json"
TURN_ROWS="$OUT_DIR/sft_iter3_turn_rows.jsonl"
EXPAND_REPORT="$OUT_DIR/expand_report.json"

mkdir -p "$OUT_DIR"

PREV_SFT_USED="$PREV_SFT"
if [[ -n "${PREV_SFT_KEEP_SOURCES:-}" ]]; then
  echo "== 0/4 keep the previous SFT rows by source"
  PREV_SFT_USED="$OUT_DIR/prev_sft_kept.jsonl"
  keep_source_args=()
  for prefix in $PREV_SFT_KEEP_SOURCES; do keep_source_args+=(--keep_source_prefix "$prefix"); done
  run "$PYTHON" "$SCRIPTS/filter_rows_by_source.py" --input_jsonl "$PREV_SFT" --output_jsonl "$PREV_SFT_USED" \
    "${keep_source_args[@]}" --report_json "$OUT_DIR/prev_sft_filter_report.json"
fi

if [[ ${#teacher_files[@]} -gt 0 ]]; then
  echo "== 1/4 merge teachers"
  merge_args=()
  for file in "${teacher_files[@]}"; do merge_args+=(--input_jsonl "$file"); done
  run "$PYTHON" "$SCRIPTS/merge_teacher_jsonls.py" "${merge_args[@]}" --output_jsonl "$MERGED"
else
  echo "== 1/4 no TEACHER_JSONLS: merge skipped, building from an empty teacher file"
  : > "$MERGED"
fi

echo "== 2/4 decontaminate and cap"
build_args=(--build --iter1-sft-jsonl "$PREV_SFT_USED" --new-sft-jsonl "$MERGED" --max-sft-per-env "$MAX_SFT_PER_ENV"
  --tokenizer-dir "$TOKENIZER_PATH"
  --whole-holdout "$EVAL_DATA_DIR/${LEGACY_EVALS[0]}.jsonl" --factors-holdout "$EVAL_DATA_DIR/${LEGACY_EVALS[1]}.jsonl"
  --sft-out "$ITER3_SFT" --rl-out "$OUT_DIR/cobalt_mcc_env_prompts_iter3.jsonl"
  --report-out "$OUT_DIR/iter3_decontamination_report.json")
for name in "${NEWER_EVALS[@]}"; do build_args+=(--extra-holdout-jsonl "$EVAL_DATA_DIR/$name.jsonl"); done
for prefix in ${FOLLOWUP_USER_TURN_SOURCES:-}; do build_args+=(--followup-user-turn-source "$prefix"); done
[[ -z "${PIPE_DIR:-}" ]] || build_args+=(--pipe-dir "$PIPE_DIR")
[[ -z "${DIGEST_JSON:-}" ]] || build_args+=(--digest-json "$DIGEST_JSON")
run "$PYTHON" "$SCRIPTS/build_cobalt_iter2_datasets.py" "${build_args[@]}"

FINAL_INPUT="$ITER3_SFT"
if [[ ${#raft_journals[@]} -gt 0 ]]; then
  echo "== 3/4 select RAFT rollouts from the journal"
  holdouts="$(IFS=,; echo "${eval_files[*]}")"
  always_solved_args=()
  [[ "${RAFT_SKIP_ALWAYS_SOLVED:-0}" != 1 ]] || always_solved_args+=(--skip_always_solved)
  [[ -z "$RAFT_ALWAYS_SOLVED_MIN_ATTEMPTS" ]] ||
    always_solved_args+=(--always_solved_min_attempts "$RAFT_ALWAYS_SOLVED_MIN_ATTEMPTS")
  existing="$ITER3_SFT"
  for index in "${!raft_journals[@]}"; do
    number=$((index + 1))
    output="$OUT_DIR/sft_iter3_plus_raft_$number.jsonl"
    report="$OUT_DIR/raft_select_report_$number.json"
    [[ $number -lt ${#raft_journals[@]} ]] || output="$RAFT_SFT"
    [[ ${#raft_journals[@]} -gt 1 ]] || report="$OUT_DIR/raft_select_report.json"
    max_prompts="$RAFT_MAX_PROMPTS"
    [[ "$max_prompts" != auto ]] || max_prompts="$(awk 'NF { n++ } END { print n + 0 }' "${raft_prompts[$index]}")"
    run "$PYTHON" "$SCRIPTS/harvest_raft_trajectories.py" --select_only --journal_jsonl "${raft_journals[$index]}" \
      --prompts_jsonl "${raft_prompts[$index]}" --served_model_names "$RAFT_SERVED_MODEL_NAMES" \
      --max_prompts "$max_prompts" --seed "$RAFT_SEED" --reasoning_effort "$EFFORT" \
      --existing_sft_jsonl "$existing" --holdout_paths "$holdouts" \
      --max_per_env_keep "$RAFT_MAX_PER_ENV" --max_per_prompt_keep "$RAFT_MAX_PER_PROMPT" \
      --selection_mode "$RAFT_SELECTION_MODE" --max_seq_tokens "$MAX_ROW_TOKENS" \
      --tokenizer_path "$TOKENIZER_PATH" --output_sft_jsonl "$output" --report_json "$report" \
      ${always_solved_args[@]+"${always_solved_args[@]}"}
    existing="$output"
  done
  FINAL_INPUT="$RAFT_SFT"
else
  echo "== 3/4 no RAFT_JOURNAL: using $ITER3_SFT as is"
fi

if [[ -n "${FLAGGED_JSONL:-}" ]]; then
  echo "== 3b/4 drop flagged trajectories"
  run "$PYTHON" "$SCRIPTS/filter_flagged_trajectories.py" --input_jsonl "$FINAL_INPUT" \
    --flagged_jsonl "$FLAGGED_JSONL" --output_jsonl "$UNFLAGGED_SFT" --report_json "$FLAG_FILTER_REPORT"
  FINAL_INPUT="$UNFLAGGED_SFT"
fi

echo "== 4/4 expand to per-turn rows"
keep_effort_args=()
for src in $KEEP_EFFORT_SOURCES; do keep_effort_args+=(--keep_effort_source "$src"); done
split_args=()
[[ -z "${EFFORT_SPLIT_TOKENS:-}" ]] || split_args+=(--effort_split_tokens "$EFFORT_SPLIT_TOKENS")
[[ -z "${EFFORT_ABOVE:-}" ]] || split_args+=(--effort_above "$EFFORT_ABOVE")
for src in ${EFFORT_REFERENCE_SOURCES:-}; do split_args+=(--effort_reference_source "$src"); done
[[ -z "${EFFORT_REFERENCE_QUANTILE:-}" ]] || split_args+=(--effort_reference_quantile "$EFFORT_REFERENCE_QUANTILE")
[[ -z "${EFFORT_SPLIT_MIN:-}" ]] || split_args+=(--effort_split_min "$EFFORT_SPLIT_MIN")
[[ -z "${EFFORT_SPLIT_MAX:-}" ]] || split_args+=(--effort_split_max "$EFFORT_SPLIT_MAX")
[[ -z "${EFFORT_SPLIT_MEASURE:-}" ]] || split_args+=(--effort_split_measure "$EFFORT_SPLIT_MEASURE")
for src in ${EFFORT_SPLIT_EXEMPT_SOURCES:-}; do split_args+=(--effort_split_exempt_source "$src"); done
[[ "${EFFORT_SPLIT_MATCH_REFERENCE:-}" != 1 ]] || split_args+=(--effort_split_match_reference)
run "$PYTHON" "$SCRIPTS/expand_cobalt_sft_turn_rows.py" --input_jsonl "$FINAL_INPUT" \
  --output_jsonl "$TURN_ROWS" --report_json "$EXPAND_REPORT" --set_reasoning_effort "$EFFORT" \
  ${keep_effort_args[@]+"${keep_effort_args[@]}"} --max_turn_rows_per_trajectory "$MAX_TURN_ROWS" \
  --max_row_tokens "$MAX_ROW_TOKENS" --max_target_turn_tokens "$MAX_TARGET_TURN_TOKENS" --tokenizer_path "$TOKENIZER_PATH" \
  ${split_args[@]+"${split_args[@]}"}

[[ "${DRY_RUN:-0}" != 1 ]] || exit 0

echo "== summary"
"$PYTHON" - "$EXPAND_REPORT" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
print("trajectories by source:", json.dumps(report["trajectories_by_source"]))
print("rows by effort label:", json.dumps(report["rows_by_reasoning_effort"]))
print("rows relabelled:", report["rows_relabelled"], "of", report["rows_written"])
print("rows dropped:", report["rows_dropped"])
if "target_turn_tokens" in report:
    print("target-turn tokens (median/p90/max):", report["target_turn_tokens"])
    print("trajectories that lost their final turn:", report["trajectories_lost_final_turn"])
print("rendered tokens (expanded total):", report["tokens"]["expanded_total"])
PY
if [[ -n "${FLAGGED_JSONL:-}" ]]; then
  "$PYTHON" - "$FLAG_FILTER_REPORT" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
total, matched = report["flagged_entries"], report["flagged_entries_matched"]
print(f"flag filter: matched {matched} of {total} flagged entries, dropped {report['dropped_rows']} rows")
if total > 0 and matched == 0:
    print("WARNING: no flagged entry matched any row; the flagged file may not belong to this training file")
PY
fi
if command -v sha256sum >/dev/null; then sha256sum "$TURN_ROWS"; else shasum -a 256 "$TURN_ROWS"; fi
