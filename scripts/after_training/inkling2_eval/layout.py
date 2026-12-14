"""Manifest validation for the EP8 loader."""

import hashlib
import json
from pathlib import Path

RAW = "model.llm."


def require(expr, msg):
    if not expr:
        raise ValueError(msg)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())
