"""Per-document held-out scoring of the model a trainer built, at each (checkpoint, pass count) point: float64 nats per
document and the sha256 of its fp32 logprob vector. The forward is the training one (the trainer's model, its collator),
so a score reads the same kernels and the same expert dispatch as a step. A document is the row segment
``[separator, t_1 .. t_n]``: every text token is scored, the separator never."""

import hashlib
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from halo.callbacks.loop_passes import apply_loop_passes, resolve_loop_text_configs
from halo.checkpoint.adapters import resume_adapter_dir
from halo.checkpoint.atomic import staged_file
from halo.checkpoint.parallel.adapters import restore_adapters
from halo.data.sources.token_folder_writer import SEPARATOR_ID, SEPARATOR_TOKEN, read_documents
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.runtime.collectives import gather_on_rank0
from halo.runtime.consensus import (
    agree_across_ranks,
    refusal_text,
    reject_across_ranks,
    run_on_rank0_raising_everywhere,
)
from halo.runtime.ranks import get_global_rank, get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

BASE_CHECKPOINT = "base"
# Rows of logits turned to fp32 log-probabilities at once, which bounds the fp32 copy of a 200k-wide vocabulary.
LOGPROB_CHUNK_ROWS = 1024
_MISMATCH_EXAMPLES = 5


@dataclass(frozen=True)
class ScoringDocument:
    id: Any
    bucket: str
    n_bytes: int
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class ScoringSet:
    """The documents that fit a row, in id order, and the ids of those that did not."""

    documents: tuple[ScoringDocument, ...]
    empty_ids: tuple[Any, ...]
    too_long_ids: tuple[Any, ...]


def load_scoring_documents(path: str | Path, tokenizer, max_length: int) -> ScoringSet:
    """The documents of a held-out ``.jsonl[.zst]`` (``id``, ``bucket``, ``text``, ``n_bytes``) as token ids with no
    special tokens. Raises ``ValueError`` on a repeated id, a ``n_bytes`` that is not the UTF-8 length of ``text``, or no
    scorable document. A document of no token, or of ``max_length`` tokens or more (its separator takes one place), is
    left out and listed."""
    documents, empty, too_long, mismatched, seen = [], [], [], [], set()
    for record in read_documents([Path(path)]):
        identifier, text = record["id"], record["text"]
        if identifier in seen:
            raise ValueError(f"{path} repeats the document id {identifier!r}.")
        seen.add(identifier)
        if len(text.encode()) != record["n_bytes"]:
            mismatched.append(f"{identifier!r}: n_bytes {record['n_bytes']}, text {len(text.encode())}")
            continue
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not token_ids:
            empty.append(identifier)
        elif len(token_ids) + 1 > max_length:
            too_long.append(identifier)
        else:
            documents.append(ScoringDocument(identifier, record["bucket"], record["n_bytes"], tuple(token_ids)))
    if mismatched:
        raise ValueError(
            f"{path}: n_bytes is not the UTF-8 length of text for {len(mismatched)} document(s), e.g. "
            f"{mismatched[:_MISMATCH_EXAMPLES]}. The bits-per-byte ratio would divide by the wrong bytes: regenerate "
            "the file from the intake."
        )
    if not documents:
        raise ValueError(f"{path} holds no document of 1 to {max_length - 1} tokens to score.")
    return ScoringSet(tuple(sorted(documents, key=lambda d: d.id)), tuple(empty), tuple(too_long))


def pack_rows(token_counts: Sequence[int], max_length: int) -> list[list[int]]:
    """Document indices per row, first fit in the given order: a document takes its tokens plus its separator."""
    rows: list[list[int]] = []
    free: list[int] = []
    for index, count in enumerate(token_counts):
        need = count + 1
        if need > max_length:
            raise ValueError(f"Document {index} needs {need} places and a row holds {max_length}.")
        for position, space in enumerate(free):
            if need <= space:
                rows[position].append(index)
                free[position] -= need
                break
        else:
            rows.append([index])
            free.append(max_length - need)
    return rows


def deal_rows(rows: Sequence[Sequence[int]], rank: int, world: int) -> list[Sequence[int]]:
    """This rank's rows, dealt round robin, with an empty placeholder for each place a rank with fewer rows lacks, so
    every rank runs the same number of forwards (:func:`_score_rows` fills it with a copy of a real row)."""
    local = list(rows[rank::world])
    return local + [[]] * (math.ceil(len(rows) / world) - len(local))


def build_row_features(
    documents: Sequence[ScoringDocument], row: Sequence[int], max_length: int, separator_id: int
) -> dict[str, list[int]]:
    """One collator feature of exactly ``max_length`` tokens: each document of the non-empty ``row`` as
    ``[separator, tokens...]``, then the rest as one document of separators nothing scores. A fixed shape keeps every
    forward on the kernels the run warmed."""
    if not row:
        raise ValueError("A row holds at least one document.")
    ids: list[int] = []
    lengths: list[int] = []
    for index in row:
        ids += [separator_id, *documents[index].token_ids]
        lengths.append(len(documents[index].token_ids) + 1)
    if len(ids) < max_length:
        lengths.append(max_length - len(ids))
        ids += [separator_id] * (max_length - len(ids))
    return {"input_ids": ids, "seq_lengths": lengths}


@torch.no_grad()
def _row_logprobs(model, collator, features: dict[str, list[int]], device: torch.device) -> np.ndarray:
    """The fp32 log-probability of each next token of a row, ``[length - 1]``."""
    batch = collator([dict(features)])
    batch.pop("labels", None)
    if batch["input_ids"].tolist() != [features["input_ids"]]:
        raise RuntimeError("The collator changed the row's tokens, so the scores would not be the document's.")
    batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
    logits = model(**batch, use_cache=False).logits
    targets = batch["input_ids"][0, 1:]
    if logits.shape[:2] != batch["input_ids"].shape:
        raise RuntimeError(
            f"The forward returned logits of shape {tuple(logits.shape)} for a row of {targets.numel() + 1}."
        )
    scored = torch.empty(targets.numel(), dtype=torch.float32, device=logits.device)
    for start in range(0, targets.numel(), LOGPROB_CHUNK_ROWS):
        stop = min(start + LOGPROB_CHUNK_ROWS, targets.numel())
        chunk = torch.log_softmax(logits[0, start:stop].float(), dim=-1)
        scored[start:stop] = chunk.gather(-1, targets[start:stop, None].to(chunk.device)).squeeze(-1)
    return scored.cpu().numpy()


def _document_scores(logprobs: np.ndarray, documents: Sequence[ScoringDocument], row: Sequence[int]) -> list[dict]:
    """Each document's row of the vector: the logits at its separator and its first n-1 tokens predict its n tokens."""
    scores, offset = [], 0
    for index in row:
        count = len(documents[index].token_ids)
        vector = logprobs[offset : offset + count]
        scores.append(
            {
                "index": index,
                "n_scored": count,
                "nats": -float(np.sum(vector, dtype=np.float64)),
                "logprob_sha256": hashlib.sha256(vector.astype("<f4").tobytes()).hexdigest(),
            }
        )
        offset += count + 1
    return scores


def _score_rows(model, collator, documents, local_rows, dummy_row, max_length, separator_id, device) -> list[dict]:
    """One forward per local row and the scores of the documents it holds. An empty row is a dummy: it forwards a copy
    of ``dummy_row`` (a real row, so the expert dispatch sees the load the model trains on) and its scores are dropped.
    Raises ``ValueError`` when a dummy is needed and there is no real row to copy."""
    scores: list[dict] = []
    for row in local_rows:
        if not row and not dummy_row:
            raise ValueError("A rank has no row to score and the session has no real row to copy as its dummy.")
        features = build_row_features(documents, row or dummy_row, max_length, separator_id)
        logprobs = _row_logprobs(model, collator, features, device)
        if row:
            scores += _document_scores(logprobs, documents, row)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return scores


def _merge_point(gathered: list[list[dict]], documents: Sequence[ScoringDocument]) -> list[dict]:
    by_index = {score["index"]: score for scores in gathered for score in scores}
    if sorted(by_index) != list(range(len(documents))):
        raise RuntimeError(
            f"The ranks scored {len(by_index)} of {len(documents)} documents, each exactly once expected."
        )
    return [
        {
            "id": document.id,
            "bucket": document.bucket,
            "n_bytes": document.n_bytes,
            "n_scored": by_index[index]["n_scored"],
            "nats": by_index[index]["nats"],
            "logprob_sha256": by_index[index]["logprob_sha256"],
        }
        for index, document in enumerate(documents)
    ]


def _separator_id(tokenizer) -> int:
    found = tokenizer.convert_tokens_to_ids(SEPARATOR_TOKEN)
    if found != SEPARATOR_ID:
        raise ValueError(
            f"The tokenizer maps {SEPARATOR_TOKEN!r} to {found}, not {SEPARATOR_ID}, the id the checkpoint trains as its "
            "document separator. Score with the checkpoint's own tokenizer."
        )
    return found


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with staged_file(path.parent, path.name) as staged:
        staged.write_text(json.dumps(payload, indent=1))


def score_documents(
    model,
    collator,
    tokenizer,
    *,
    documents_path: str | Path,
    checkpoints: Sequence[str],
    passes: Sequence[int],
    max_length: int,
    device: torch.device,
    restore: Callable[[str], None],
    output_path: str | Path,
) -> dict | None:
    """COLLECTIVE: score every document at every ``(checkpoint, pass count)`` point and write the JSON on rank 0, which
    returns the same record (None elsewhere). ``restore(checkpoint)`` loads a checkpoint's adapters onto ``model``;
    ``base`` restores nothing. ``base`` is scored first whatever its place in ``checkpoints``, since a restore overwrites
    every adapter and nothing puts the built weights back. Every rank runs the same forwards: a rank with fewer rows runs
    dummy ones, each a copy of the first real row whose scores are dropped. A model whose class loops nothing scores at 1 pass only. Raises on a document set the ranks read
    differently."""
    configs = resolve_loop_text_configs(model)
    if not configs and list(passes) != [1]:
        raise ValueError(f"The model's class loops nothing, so only 1 pass can be scored, not {list(passes)}.")
    failure = None
    try:
        scoring_set = load_scoring_documents(documents_path, tokenizer, max_length)
    except (OSError, ValueError) as error:
        failure = refusal_text(error)
    reject_across_ranks(failure, f"Reading {documents_path}", exc_type=ValueError)
    documents = scoring_set.documents
    rows = pack_rows([len(document.token_ids) for document in documents], max_length)
    if not agree_across_ranks((rows, [document.id for document in documents])):
        raise RuntimeError(
            "The ranks packed the scoring documents differently: they read different files or tokenizers."
        )

    rank, world = get_global_rank(), get_global_world_size()
    local_rows = deal_rows(rows, rank, world)
    dummy_row = rows[0] if rows else []
    separator_id = _separator_id(tokenizer)
    ordered = sorted(checkpoints, key=lambda name: name != BASE_CHECKPOINT)
    configured = configs[0].loop_num_passes if configs else 1
    points: list[dict] = []
    was_training = model.training
    model.eval()
    try:
        for checkpoint in ordered:
            if checkpoint != BASE_CHECKPOINT:
                restore(checkpoint)
            for count in passes:
                apply_loop_passes(model, count)
                started = time.perf_counter()
                local = _score_rows(
                    model, collator, documents, local_rows, dummy_row, max_length, separator_id, device
                )
                seconds = time.perf_counter() - started
                gathered = gather_on_rank0(local)
                if gathered is not None:
                    points.append(
                        {
                            "checkpoint": checkpoint,
                            "passes": count,
                            "seconds": seconds,
                            "documents": _merge_point(gathered, documents),
                        }
                    )
                    logger.info(
                        f"Scored {len(documents)} documents at {checkpoint}, {count} pass(es): {seconds:.1f}s."
                    )
    finally:
        apply_loop_passes(model, configured)
        model.train(was_training)

    record = {
        "max_length": max_length,
        "separator_id": separator_id,
        "rows": len(rows),
        "excluded_empty": list(scoring_set.empty_ids),
        "excluded_too_long": list(scoring_set.too_long_ids),
        "points": points,
    }
    run_on_rank0_raising_everywhere(lambda: _write_json(Path(output_path), record), refusal_text)
    return record if is_global_main_process() else None


def run_document_scoring(trainer, args, parallelism_config) -> dict | None:
    """COLLECTIVE: :func:`score_documents` over ``trainer``'s model, collator, tokenizer and ``max_length``, with the
    run's ``score_*`` fields. Refuses a layout where ranks share a batch, which would score each row more than once."""
    if parallelism_config.non_dp_replication_factor != 1:
        raise ValueError(
            "Scoring deals rows to data-parallel ranks, and this layout (TP, ETP, CP or PP) has ranks sharing a batch. "
            "Score under FSDP2 or EP alone."
        )
    if trainer.data_collator is None:
        raise ValueError("Scoring forwards the trainer's own collator, and this run has none.")
    model = trainer.model

    def restore(checkpoint: str) -> None:
        reshard_fsdp2_modules(model)
        if restore_adapters(resume_adapter_dir(checkpoint) or checkpoint, model, is_cp_mode=False) is None:
            raise ValueError(
                f"{checkpoint} holds no adapter file to score; point score_checkpoints at a save directory."
            )

    return score_documents(
        model,
        trainer.data_collator,
        resolve_tokenizer(trainer.processing_class),
        documents_path=args.score_documents,
        checkpoints=args.score_checkpoint_list,
        passes=args.score_pass_list,
        max_length=trainer.args.max_length,
        device=trainer.args.device,
        restore=restore,
        output_path=args.score_output,
    )
