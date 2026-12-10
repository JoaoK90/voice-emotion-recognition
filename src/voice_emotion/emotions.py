"""Canonical emotion vocabulary.

Each corpus spells its labels its own way ("05" in RAVDESS, "ANG" in CREMA-D).
Corpus readers translate those codes into these members, so every other module
only ever deals with ``Emotion``. Which members an experiment actually uses is
decided by ``labels`` in the config, not here.
"""

from enum import StrEnum


class Emotion(StrEnum):
    """Every emotion that a supported corpus can express."""

    ANGER = "anger"
    CALM = "calm"
    DISGUST = "disgust"
    FEAR = "fear"
    HAPPINESS = "happiness"
    NEUTRAL = "neutral"
    SADNESS = "sadness"
    SURPRISE = "surprise"
