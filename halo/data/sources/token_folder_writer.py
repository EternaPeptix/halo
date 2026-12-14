"""Raw-text documents tokenized into the datatrove token-folder layout that ``token_shards`` reads: ids, document-end
index and metadata, with a seeded shuffle of the documents; the only whole-corpus state is a spool file and the lengths.

Three conventions agree on one layout. Writer: every document is stored ``[SEP, t1..tn]`` (separator id first, none
appended) and the index records each document's end after ``tn``. Training: the packing collator restarts positions at
each recorded document start and masks that document's first label, which is now the separator, so ``t1..tn`` train,
each predicted from the separator or its predecessor, and the separator never does. Scorer: held-out rows are built
``[SEP, t1..tn]`` with positions restarting at the separator and score ``t1..tn``, the same tokens in the same positions."""

import hashlib
import json
import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

# The id every document starts with: the checkpoint's pad token, which the scorer also puts first.
SEPARATOR_TOKEN = "<|endoftext|>"
SEPARATOR_ID = 199999
# Inkling's vocabulary exceeds 65,536 ids, so every file is written 4 bytes per id.
TOKEN_BYTES = 4
TOKEN_DTYPE = np.dtype("<u4")
INDEX_DTYPE = np.dtype("<u8")
REPORT_NAME = "writer_report.json"
_SPOOL_NAME = "tokens.spool"
_BATCH_DOCUMENTS = 256
_READ_CHUNK_BYTES = 1 << 20
_MISMATCH_EXAMPLES = 20


@dataclass(frozen=True)
class HeldoutGuard:
    """The ids and text hashes of the held-out documents, which no train document may carry."""

    ids: frozenset[str]
    text_hashes: frozenset[str]

    def refuse_if_held_out(self, document: dict) -> None:
        """Raise ``ValueError`` when ``document`` has a held-out id or a held-out text."""
        if document["id"] in self.ids:
            raise ValueError(
                f"Train document {document['id']!r} has the id of a held-out document. Rebuild the train shards "
                f"without the held-out ids, or point --train at the intake's train shards."
            )
        if hash_text(document["text"]) in self.text_hashes:
            raise ValueError(
                f"Train document {document['id']!r} has the text of a held-out document under another id. Rebuild "
                f"the train shards without the held-out texts, or point --train at the intake's train shards."
            )


@dataclass
class WriterReport:
    """What one write produced, saved beside the files as ``writer_report.json``."""

    tokenizer_name: str
    separator_id: int
    documents: int = 0
    tokens: int = 0
    seed: int = 0
    tokens_per_file: int = 0
    order_sha256: str = ""
    files: list[dict] = field(default_factory=list)
    max_length: int = 0
    windows: int = 0
    max_steps: int = 0
    token_count_mismatches: int = 0
    token_count_mismatch_examples: list[dict] = field(default_factory=list)
    byte_count_mismatches: int = 0
    layout: str = "[separator, t1..tn]"
    trained_targets: int = 0


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_tokenizer(model_dir: Path, separator_token: str = SEPARATOR_TOKEN, separator_id: int = SEPARATOR_ID):
    """The model directory's ``tokenizer.json`` and the sha256 of that file. Raises ``ValueError`` when the separator
    token is absent or has an id other than ``separator_id``."""
    path = Path(model_dir) / "tokenizer.json"
    if not path.is_file():
        raise ValueError(f"{path} does not exist: --model must be a checkpoint directory that holds tokenizer.json.")
    tokenizer = Tokenizer.from_file(str(path))
    found = tokenizer.token_to_id(separator_token)
    if found != separator_id:
        raise ValueError(
            f"{path} maps {separator_token!r} to {found}, not {separator_id}: the folder would start its documents "
            f"with an id the checkpoint does not use as its separator. Use the checkpoint's own tokenizer."
        )
    return tokenizer, hashlib.sha256(path.read_bytes()).hexdigest()


def _read_lines(path: Path) -> Iterator[bytes]:
    """The non-empty lines of a plain or zstd-compressed (multi-frame) file, read in chunks."""
    stream = pa.CompressedInputStream(pa.OSFile(str(path)), "zstd") if path.suffix == ".zst" else open(path, "rb")  # noqa: SIM115
    with stream:
        pending = b""
        while chunk := stream.read(_READ_CHUNK_BYTES):
            *lines, pending = (pending + chunk).split(b"\n")
            yield from (line for line in lines if line.strip())
        if pending.strip():
            yield pending


def read_documents(paths: Iterable[Path]) -> Iterator[dict]:
    """The JSON documents of every file in ``paths``, in order, one at a time."""
    for path in paths:
        for line in _read_lines(Path(path)):
            yield json.loads(line)


def load_heldout_guard(path: Path) -> HeldoutGuard:
    """The guard built from the held-out file. Raises ``ValueError`` on a file with no document."""
    ids, hashes = set(), set()
    for document in read_documents([path]):
        ids.add(document["id"])
        hashes.add(hash_text(document["text"]))
    if not ids:
        raise ValueError(f"{path} holds no document, so it would guard nothing. Pass the intake's heldout file.")
    return HeldoutGuard(frozenset(ids), frozenset(hashes))


def find_train_shards(directory: Path) -> list[Path]:
    """The ``train-*.jsonl.zst`` (or ``.jsonl``) files of ``directory`` in name order; raises when there are none."""
    shards = sorted([*Path(directory).glob("train-*.jsonl.zst"), *Path(directory).glob("train-*.jsonl")])
    if not shards:
        raise ValueError(f"{directory} holds no train-*.jsonl.zst file. Point --train at the intake's output folder.")
    return shards


def _spool_documents(
    documents: Iterable[dict], guard: HeldoutGuard, tokenizer: Tokenizer, separator_id: int, spool: Path
) -> tuple[list[int], WriterReport, list[str]]:
    """Tokenize ``documents`` in input order into ``spool`` (ids, each document starting with the separator). Returns the
    document lengths, a partly filled report and the document ids."""
    report = WriterReport(tokenizer_name="", separator_id=separator_id)
    lengths: list[int] = []
    ids: list[str] = []
    seen: set[str] = set()
    iterator = iter(documents)
    with open(spool, "wb") as sink:
        while batch := list(islice(iterator, _BATCH_DOCUMENTS)):
            for document in batch:
                guard.refuse_if_held_out(document)
                if document["id"] in seen:
                    raise ValueError(f"Train document id {document['id']!r} appears twice in the train input.")
                seen.add(document["id"])
            encodings = tokenizer.encode_batch([document["text"] for document in batch], add_special_tokens=False)
            for document, encoding in zip(batch, encodings, strict=True):
                if len(encoding.ids) != document["n_tokens"]:
                    report.token_count_mismatches += 1
                    if len(report.token_count_mismatch_examples) < _MISMATCH_EXAMPLES:
                        report.token_count_mismatch_examples.append(
                            {"id": document["id"], "n_tokens": document["n_tokens"], "counted": len(encoding.ids)}
                        )
                if len(document["text"].encode("utf-8")) != document["n_bytes"]:
                    report.byte_count_mismatches += 1
                sink.write(np.asarray([separator_id, *encoding.ids], dtype=TOKEN_DTYPE).tobytes())
                lengths.append(len(encoding.ids) + 1)
                ids.append(document["id"])
    return lengths, report, ids


def _write_file(path: Path, tokens: Sequence[np.ndarray], tokenizer_name: str) -> dict:
    """One ``.ds`` file from whole documents, with its index and metadata; returns its entry for the report."""
    ends = np.cumsum([len(document) for document in tokens], dtype=INDEX_DTYPE)
    count = int(ends[-1])
    with open(path, "wb") as sink:
        for document in tokens:
            sink.write(document.tobytes())
    path.with_name(f"{path.name}.index").write_bytes(ends.tobytes())
    path.with_name(f"{path.name}.metadata").write_text(
        f"{tokenizer_name}|{TOKEN_BYTES}\n{count}\n{count} T", encoding="utf-8"
    )
    return {"name": path.name, "tokens": count, "documents": len(tokens)}


def write_document_folder(
    documents: Iterable[dict],
    guard: HeldoutGuard,
    tokenizer: Tokenizer,
    output: Path,
    *,
    tokenizer_name: str,
    tokens_per_file: int,
    seed: int,
    max_length: int,
    rows_per_step: int,
    separator_id: int = SEPARATOR_ID,
) -> WriterReport:
    """Write ``documents`` (dicts with ``id, text, n_tokens, n_bytes``) to ``output`` as token files of about
    ``tokens_per_file`` ids holding whole documents, shuffled with ``seed``; the report also counts the windows of
    ``max_length`` the reader will cut and the steps of ``rows_per_step`` rows they feed. Raises ``ValueError`` on a
    held-out or repeated document, or when ``output`` already holds ``.ds`` files."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if next(output.glob("*.ds"), None) is not None:
        raise ValueError(f"{output} already holds .ds files. Write to a new folder: a folder is one tokenization.")
    spool = output / _SPOOL_NAME
    try:
        lengths, report, document_ids = _spool_documents(documents, guard, tokenizer, separator_id, spool)
        if not lengths:
            raise ValueError("The train input holds no document.")
        starts = np.concatenate(([0], np.cumsum(lengths)))
        order = np.random.default_rng(seed).permutation(len(lengths))
        spooled = np.memmap(spool, dtype=TOKEN_DTYPE, mode="r")
        digest = hashlib.sha256()
        pending: list[np.ndarray] = []
        pending_tokens = 0

        def flush() -> None:
            nonlocal pending, pending_tokens
            if pending:
                name = f"{len(report.files):05d}_tokens.ds"
                report.files.append(_write_file(output / name, pending, tokenizer_name))
                pending, pending_tokens = [], 0

        for index in order:
            digest.update(document_ids[index].encode("utf-8") + b"\n")
            pending.append(np.array(spooled[starts[index] : starts[index + 1]]))
            pending_tokens += lengths[index]
            if pending_tokens >= tokens_per_file:
                flush()
        flush()
        del spooled
    finally:
        spool.unlink(missing_ok=True)
    report.tokenizer_name = tokenizer_name
    report.documents = len(lengths)
    report.tokens = sum(lengths)
    report.trained_targets = report.tokens - len(lengths)
    report.seed = seed
    report.tokens_per_file = tokens_per_file
    report.order_sha256 = digest.hexdigest()
    report.max_length = max_length
    report.windows = sum(file["tokens"] // max_length for file in report.files)
    report.max_steps = report.windows // rows_per_step
    (output / REPORT_NAME).write_text(json.dumps(asdict(report), indent=1), encoding="utf-8")
    return report
