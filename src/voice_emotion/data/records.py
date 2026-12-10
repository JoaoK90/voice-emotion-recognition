"""Records that later stages read from CSV files, and the typed CSV reader and writer.

Each CSV column is one field of a record. Reading validates every row, so a
table edited by hand or written by an older version fails with a clear error.
"""

import csv
import os
import tempfile
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from voice_emotion.corpora import Corpus
from voice_emotion.emotions import Emotion


class Gender(StrEnum):
    """Gender of a speaker as the corpus documents it."""

    FEMALE = "female"
    MALE = "male"


class Record(BaseModel):
    """Immutable table row; an unknown column is an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Clip(Record):
    """One recording. ``path`` is relative to the data root and uses forward slashes."""

    path: PurePosixPath
    corpus: Corpus
    speaker: str
    emotion: Emotion


class Speaker(Record):
    """One voice. ``id`` is unique across corpora, for example ``ravdess-07``."""

    id: str
    corpus: Corpus
    gender: Gender


class FoldAssignment(Speaker):
    """A speaker and the cross-validation fold that holds all of their clips."""

    fold: NonNegativeInt


def write_table[R: Record](path: Path, model: type[R], records: Iterable[R]) -> None:
    """Write records as CSV. The file is replaced in one step, never left half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", newline="", encoding="utf-8") as file:
            # LF line endings, as .gitattributes asks, so tables diff cleanly in git.
            writer = csv.DictWriter(file, fieldnames=list(model.model_fields), lineterminator="\n")
            writer.writeheader()
            writer.writerows(record.model_dump(mode="json") for record in records)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_table[R: Record](path: Path, model: type[R]) -> list[R]:
    """Read and validate every row of a CSV file written by :func:`write_table`."""
    with path.open(newline="", encoding="utf-8") as file:
        return [model.model_validate(row) for row in csv.DictReader(file)]
