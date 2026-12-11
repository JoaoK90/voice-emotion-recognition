"""The two corpora: download them, read their file names, and store what they hold as CSV.

Each corpus has a reader that fetches its files, lists its speakers and reads
the labels of a clip from its file name. The rest of the project only sees the
records defined here (``Clip``, ``Speaker``, ``FoldAssignment``), written to and
read from CSV files by :func:`write_table` and :func:`read_table`. Reading
validates every row, so a table edited by hand or written by an older version
fails with a clear error.
"""

import csv
import hashlib
import logging
import os
import shutil
import tempfile
import time
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Protocol
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from voice_emotion.config import Corpus, Emotion

log = logging.getLogger(__name__)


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


# Downloads are retried, and each file is written in a single step.

_ATTEMPTS = 3
_RETRY_DELAY_S = 2.0
_TIMEOUT_S = 60.0
_HEADERS = {"User-Agent": "voice-emotion-recognition (course project)"}


def fetch(url: str, destination: Path) -> None:
    """Download ``url`` to ``destination`` unless that file already exists.

    A failed attempt is retried after a short wait; the last failure is raised.
    """
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, _ATTEMPTS):
        try:
            _download(url, destination)
        except OSError:
            log.warning("Download of %s failed, retrying (%d/%d)", url, attempt, _ATTEMPTS)
            time.sleep(_RETRY_DELAY_S * attempt)
        else:
            return
    _download(url, destination)


def _download(url: str, destination: Path) -> None:
    """Stream ``url`` into a ``.part`` file and rename it once complete.

    An interrupted transfer therefore never leaves a truncated file that looks
    finished.
    """
    partial = destination.with_name(f"{destination.name}.part")
    try:
        with (
            urlopen(Request(url, headers=_HEADERS), timeout=_TIMEOUT_S) as response,
            partial.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def fetch_all(downloads: Iterable[tuple[str, Path]], workers: int) -> None:
    """Run :func:`fetch` for many ``(url, destination)`` pairs in parallel.

    The first download that still fails after its retries stops the run:
    downloads that have not started yet are cancelled and the error is raised.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, url, path) for url, path in downloads]
        try:
            for future in futures:
                future.result()
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def md5(path: Path) -> str:
    """Hexadecimal MD5 digest of a file, as corpus download pages publish it."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


class CorpusReader(Protocol):
    """What the project needs from each corpus."""

    def download(self, corpus_dir: Path) -> None:
        """Put the corpus files in ``corpus_dir``, skipping what is already there."""

    def speakers(self, corpus_dir: Path) -> list[Speaker]:
        """List every speaker of the corpus with their gender."""

    def parse_clip(self, path: PurePosixPath) -> Clip:
        """Read the labels of one audio file from its name."""


_RAVDESS_ARCHIVE = "Audio_Speech_Actors_01-24.zip"
_RAVDESS_ARCHIVE_URL = f"https://zenodo.org/records/1188976/files/{_RAVDESS_ARCHIVE}?download=1"
_RAVDESS_ARCHIVE_MD5 = "bc696df654c87fed845eb13823edef8a"
_RAVDESS_ACTORS = range(1, 25)
_RAVDESS_AUDIO_ONLY = "03"
_RAVDESS_SPEECH = "01"
_RAVDESS_EMOTIONS = {
    "01": Emotion.NEUTRAL,
    "02": Emotion.CALM,
    "03": Emotion.HAPPINESS,
    "04": Emotion.SADNESS,
    "05": Emotion.ANGER,
    "06": Emotion.FEAR,
    "07": Emotion.DISGUST,
    "08": Emotion.SURPRISE,
}


class Ravdess:
    """RAVDESS speech: 24 actors, 1,440 clips, North American English.

    A file name holds seven codes, for example ``03-01-06-01-02-01-12.wav``:
    modality, vocal channel, emotion, intensity, statement, repetition and actor.
    Actors with odd numbers are male and actors with even numbers are female.
    Livingstone and Russo, PLoS ONE 13(5), 2018. Licence: CC BY-NC-SA 4.0.
    """

    def download(self, corpus_dir: Path) -> None:
        """Fetch the speech archive from Zenodo, check its MD5 and unpack it."""
        if all((corpus_dir / f"Actor_{actor:02d}").is_dir() for actor in _RAVDESS_ACTORS):
            return
        archive = corpus_dir / _RAVDESS_ARCHIVE
        fetch(_RAVDESS_ARCHIVE_URL, archive)
        if md5(archive) != _RAVDESS_ARCHIVE_MD5:
            msg = f"{archive} does not match the published MD5; delete it and download again"
            raise ValueError(msg)
        with zipfile.ZipFile(archive) as contents:
            contents.extractall(corpus_dir)

    def speakers(self, corpus_dir: Path) -> list[Speaker]:
        """The 24 actors. The corpus documents them, so ``corpus_dir`` is not read."""
        del corpus_dir
        return [
            Speaker(
                id=self._speaker_id(actor),
                corpus=Corpus.RAVDESS,
                gender=Gender.MALE if actor % 2 else Gender.FEMALE,
            )
            for actor in _RAVDESS_ACTORS
        ]

    def parse_clip(self, path: PurePosixPath) -> Clip:
        """Read the speaker and emotion that a RAVDESS file name encodes."""
        try:
            modality, channel, emotion, _intensity, _statement, _repetition, actor = (
                path.stem.split("-")
            )
        except ValueError as error:
            msg = f"not a RAVDESS file name: {path.name}"
            raise ValueError(msg) from error
        if (modality, channel) != (_RAVDESS_AUDIO_ONLY, _RAVDESS_SPEECH):
            msg = f"not an audio-only speech clip: {path.name}"
            raise ValueError(msg)
        return Clip(
            path=path,
            corpus=Corpus.RAVDESS,
            speaker=self._speaker_id(int(actor)),
            emotion=_RAVDESS_EMOTIONS[emotion],
        )

    @staticmethod
    def _speaker_id(actor: int) -> str:
        return f"{Corpus.RAVDESS}-{actor:02d}"


_CREMA_D_REPOSITORY = "CheyneyComputerScience/CREMA-D/master"
_CREMA_D_FILES_URL = f"https://raw.githubusercontent.com/{_CREMA_D_REPOSITORY}"
_CREMA_D_AUDIO_URL = f"https://media.githubusercontent.com/media/{_CREMA_D_REPOSITORY}"
_CREMA_D_DEMOGRAPHICS = "VideoDemographics.csv"
_CREMA_D_CLIP_LIST = "processedResults/summaryTable.csv"
_CREMA_D_AUDIO_DIR = "AudioWAV"
_CREMA_D_PARALLEL_DOWNLOADS = 8
_CREMA_D_EMOTIONS = {
    "ANG": Emotion.ANGER,
    "DIS": Emotion.DISGUST,
    "FEA": Emotion.FEAR,
    "HAP": Emotion.HAPPINESS,
    "NEU": Emotion.NEUTRAL,
    "SAD": Emotion.SADNESS,
}
_CREMA_D_GENDERS = {"Female": Gender.FEMALE, "Male": Gender.MALE}


class CremaD:
    """CREMA-D: 91 actors, 7,442 clips, English with varied accents and ages.

    A file name holds four codes, for example ``1001_DFA_ANG_XX.wav``: actor,
    sentence, emotion and intensity. Audio and metadata come from the corpus's
    GitHub repository; the audio is stored there with Git LFS.
    Cao et al., IEEE Trans. Affective Computing 5(4), 2014. Licence: ODbL 1.0.
    """

    def download(self, corpus_dir: Path) -> None:
        """Fetch the demographics, the list of clips, then every listed WAV file."""
        for name in (_CREMA_D_DEMOGRAPHICS, _CREMA_D_CLIP_LIST):
            fetch(f"{_CREMA_D_FILES_URL}/{name}", corpus_dir / name)
        with (corpus_dir / _CREMA_D_CLIP_LIST).open(newline="", encoding="utf-8") as file:
            names = [f"{row['FileName']}.wav" for row in csv.DictReader(file)]
        fetch_all(
            (
                (
                    f"{_CREMA_D_AUDIO_URL}/{_CREMA_D_AUDIO_DIR}/{name}",
                    corpus_dir / _CREMA_D_AUDIO_DIR / name,
                )
                for name in names
            ),
            workers=_CREMA_D_PARALLEL_DOWNLOADS,
        )

    def speakers(self, corpus_dir: Path) -> list[Speaker]:
        """One speaker per row of the corpus's demographics table."""
        with (corpus_dir / _CREMA_D_DEMOGRAPHICS).open(newline="", encoding="utf-8") as file:
            return [
                Speaker(
                    id=self._speaker_id(row["ActorID"]),
                    corpus=Corpus.CREMA_D,
                    gender=_CREMA_D_GENDERS[row["Sex"]],
                )
                for row in csv.DictReader(file)
            ]

    def parse_clip(self, path: PurePosixPath) -> Clip:
        """Read the speaker and emotion that a CREMA-D file name encodes."""
        try:
            actor, _sentence, emotion, _intensity = path.stem.split("_")
        except ValueError as error:
            msg = f"not a CREMA-D file name: {path.name}"
            raise ValueError(msg) from error
        return Clip(
            path=path,
            corpus=Corpus.CREMA_D,
            speaker=self._speaker_id(actor),
            emotion=_CREMA_D_EMOTIONS[emotion],
        )

    @staticmethod
    def _speaker_id(actor: str) -> str:
        return f"{Corpus.CREMA_D}-{actor}"


READERS: dict[Corpus, CorpusReader] = {Corpus.CREMA_D: CremaD(), Corpus.RAVDESS: Ravdess()}
