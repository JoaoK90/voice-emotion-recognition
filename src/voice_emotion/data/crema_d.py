"""CREMA-D: 91 actors, 7,442 clips, English with varied accents and ages.

A file name holds four codes, for example ``1001_DFA_ANG_XX.wav``: actor,
sentence, emotion and intensity. Audio and metadata come from the corpus's
GitHub repository; the audio is stored there with Git LFS.
Cao et al., IEEE Trans. Affective Computing 5(4), 2014. Licence: ODbL 1.0.
"""

import csv
from pathlib import Path, PurePosixPath

from voice_emotion.corpora import Corpus
from voice_emotion.data.download import fetch, fetch_all
from voice_emotion.data.records import Clip, Gender, Speaker
from voice_emotion.emotions import Emotion

_REPOSITORY = "CheyneyComputerScience/CREMA-D/master"
_FILES_URL = f"https://raw.githubusercontent.com/{_REPOSITORY}"
_AUDIO_URL = f"https://media.githubusercontent.com/media/{_REPOSITORY}"
_DEMOGRAPHICS = "VideoDemographics.csv"
_CLIP_LIST = "processedResults/summaryTable.csv"
_AUDIO_DIR = "AudioWAV"
_PARALLEL_DOWNLOADS = 8
_EMOTIONS = {
    "ANG": Emotion.ANGER,
    "DIS": Emotion.DISGUST,
    "FEA": Emotion.FEAR,
    "HAP": Emotion.HAPPINESS,
    "NEU": Emotion.NEUTRAL,
    "SAD": Emotion.SADNESS,
}
_GENDERS = {"Female": Gender.FEMALE, "Male": Gender.MALE}


def download(corpus_dir: Path) -> None:
    """Fetch the demographics, the list of clips, then every listed WAV file."""
    for name in (_DEMOGRAPHICS, _CLIP_LIST):
        fetch(f"{_FILES_URL}/{name}", corpus_dir / name)
    with (corpus_dir / _CLIP_LIST).open(newline="", encoding="utf-8") as file:
        names = [f"{row['FileName']}.wav" for row in csv.DictReader(file)]
    fetch_all(
        ((f"{_AUDIO_URL}/{_AUDIO_DIR}/{name}", corpus_dir / _AUDIO_DIR / name) for name in names),
        workers=_PARALLEL_DOWNLOADS,
    )


def speakers(corpus_dir: Path) -> list[Speaker]:
    """One speaker per row of the corpus's demographics table."""
    with (corpus_dir / _DEMOGRAPHICS).open(newline="", encoding="utf-8") as file:
        return [
            Speaker(
                id=_speaker_id(row["ActorID"]), corpus=Corpus.CREMA_D, gender=_GENDERS[row["Sex"]]
            )
            for row in csv.DictReader(file)
        ]


def parse_clip(path: PurePosixPath) -> Clip:
    """Read the speaker and emotion that a CREMA-D file name encodes."""
    try:
        actor, _sentence, emotion, _intensity = path.stem.split("_")
    except ValueError as error:
        msg = f"not a CREMA-D file name: {path.name}"
        raise ValueError(msg) from error
    return Clip(
        path=path,
        corpus=Corpus.CREMA_D,
        speaker=_speaker_id(actor),
        emotion=_EMOTIONS[emotion],
    )


def _speaker_id(actor: str) -> str:
    return f"{Corpus.CREMA_D}-{actor}"
