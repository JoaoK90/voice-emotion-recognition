"""The web demo: record a sentence, see its log-mel spectrogram and what the CNNs make of it.

It needs the ``demo`` extra, which installs Gradio. ``analysis`` computes and
draws, ``markup`` writes the page text and ``page`` lays out the Gradio page.
"""

from voice_emotion.demo.analysis import load_models
from voice_emotion.demo.page import build_demo, launch_options

__all__ = ["build_demo", "launch_options", "load_models"]
