"""Names of the supported corpora.

The readers that download and parse each corpus live in ``voice_emotion.data``;
this module only holds the names, so the config can refer to them.
"""

from enum import StrEnum


class Corpus(StrEnum):
    """Public speech emotion corpora that the project can read."""

    CREMA_D = "crema_d"
    RAVDESS = "ravdess"
