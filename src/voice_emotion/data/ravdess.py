"""RAVDESS speech: 24 actors, 1,440 clips, North American English.

A file name holds seven codes, for example ``03-01-06-01-02-01-12.wav``:
modality, vocal channel, emotion, intensity, statement, repetition and actor.
Actors with odd numbers are male and actors with even numbers are female.
Livingstone and Russo, PLoS ONE 13(5), 2018. Licence: CC BY-NC-SA 4.0.
"""

import zipfile
from pathlib import Path, PurePosixPath

from voice_emotion.corpora import Corpus
from voice_emotion.data.download import fetch, md5
from voice_emotion.data.records import Clip, Gender, Speaker
from voice_emotion.emotions import Emotion

_ARCHIVE = "Audio_Speech_Actors_01-24.zip"
_ARCHIVE_URL = f"https://zenodo.org/records/1188976/files/{_ARCHIVE}?download=1"
_ARCHIVE_MD5 = "bc696df654c87fed845eb13823edef8a"
_ACTORS = range(1, 25)
_AUDIO_ONLY = "03"
_SPEECH = "01"
_EMOTIONS = {
    "01": Emotion.NEUTRAL,
    "02": Emotion.CALM,
    "03": Emotion.HAPPINESS,
    "04": Emotion.SADNESS,
    "05": Emotion.ANGER,
    "06": Emotion.FEAR,
    "07": Emotion.DISGUST,
    "08": Emotion.SURPRISE,
}


def download(corpus_dir: Path) -> None:
    """Fetch the speech archive from Zenodo, check its MD5 and unpack it."""
    if all((corpus_dir / f"Actor_{actor:02d}").is_dir() for actor in _ACTORS):
        return
    archive = corpus_dir / _ARCHIVE
    fetch(_ARCHIVE_URL, archive)
    if md5(archive) != _ARCHIVE_MD5:
        msg = f"{archive} does not match the published MD5; delete it and download again"
        raise ValueError(msg)
    with zipfile.ZipFile(archive) as contents:
        contents.extractall(corpus_dir)


def speakers(corpus_dir: Path) -> list[Speaker]:
    """The 24 actors. The corpus documents them, so ``corpus_dir`` is not read."""
    del corpus_dir
    return [
        Speaker(
            id=_speaker_id(actor),
            corpus=Corpus.RAVDESS,
            gender=Gender.MALE if actor % 2 else Gender.FEMALE,
        )
        for actor in _ACTORS
    ]


def parse_clip(path: PurePosixPath) -> Clip:
    """Read the speaker and emotion that a RAVDESS file name encodes."""
    try:
        modality, channel, emotion, _intensity, _statement, _repetition, actor = path.stem.split(
            "-"
        )
    except ValueError as error:
        msg = f"not a RAVDESS file name: {path.name}"
        raise ValueError(msg) from error
    if (modality, channel) != (_AUDIO_ONLY, _SPEECH):
        msg = f"not an audio-only speech clip: {path.name}"
        raise ValueError(msg)
    return Clip(
        path=path,
        corpus=Corpus.RAVDESS,
        speaker=_speaker_id(int(actor)),
        emotion=_EMOTIONS[emotion],
    )


def _speaker_id(actor: int) -> str:
    return f"{Corpus.RAVDESS}-{actor:02d}"
