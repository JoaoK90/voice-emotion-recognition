"""The model bundle: what the demo downloads to classify a recording.

A bundle is a folder with two files. ``weights.pt`` is the state dict of one
training run, copied as it is. ``model_card.json`` holds everything needed to
rebuild the network around those weights (the run's config, with the model's
settings made download-free) and where the weights come from (the run's
metadata and scores). Only this module writes or reads that format.
"""

import shutil
import tempfile
from pathlib import Path
from typing import NamedTuple, Self

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from voice_emotion.audio import Waveform, windows
from voice_emotion.config import Config
from voice_emotion.emotions import Emotion
from voice_emotion.models import EmotionNet, build_model
from voice_emotion.training.runs import (
    WEIGHTS_FILE,
    FinishedRun,
    RunInfo,
    RunMetrics,
    collect_runs,
    read_run,
)

CARD_FILE = "model_card.json"
# Shorter recordings hold too little speech to classify.
MIN_SECONDS = 1.0


class ModelCard(BaseModel):
    """Contents of ``model_card.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    config: Config
    run: RunInfo
    metrics: RunMetrics


class Prediction(NamedTuple):
    """What the model makes of one recording."""

    # One probability per class, in label order, averaged over the windows.
    probabilities: NDArray[np.float32]
    # What ``image`` shows: a recording of up to 3 s centred in 3 s of silence,
    # exactly as the backbone classified it, or a longer recording as it is.
    waveform: Waveform
    # The standardised log-mel image of ``waveform``, [mels, frames].
    image: NDArray[np.float32]


class ModelBundle:
    """A trained network in evaluation mode, with its card."""

    def __init__(self, card: ModelCard, model: EmotionNet) -> None:
        self.card = card
        self.model = model.eval()

    @property
    def labels(self) -> tuple[Emotion, ...]:
        """The classes, in the order of ``Prediction.probabilities``."""
        return self.card.config.labels

    @property
    def sample_rate(self) -> int:
        """Rate that ``predict`` expects its waveform at."""
        return self.card.config.features.sample_rate

    def to(self, device: torch.device | str) -> Self:
        """Move the network, for example to the GPU of the demo."""
        self.model.to(device)
        return self

    @torch.no_grad()
    def predict(self, waveform: Waveform) -> Prediction:
        """Classify a whole recording: mono float32 at ``sample_rate``, at least 1 s long.

        The network was trained and evaluated on 3 s windows, short clips padded
        with silence, and it scores a recording the same way: one padded window
        for a short recording, the mean over overlapping windows for a long one.
        """
        if waveform.ndim != 1:
            msg = f"expected a mono waveform, got an array of shape {waveform.shape}"
            raise ValueError(msg)
        if len(waveform) < MIN_SECONDS * self.sample_rate:
            seconds = len(waveform) / self.sample_rate
            msg = f"the recording lasts {seconds:.2f} s; need at least {MIN_SECONDS:g} s"
            raise ValueError(msg)
        waveform = waveform.astype(np.float32, copy=False)
        device = next(self.model.parameters()).device
        batch = torch.from_numpy(windows(waveform, self.card.config.features.clip_samples))
        probabilities = self.model(batch.to(device)).float().softmax(dim=1).mean(dim=0)
        shown = batch[0] if len(batch) == 1 else torch.from_numpy(waveform)
        image = self.model.front_end(shown[None].to(device))[0]
        return Prediction(
            probabilities=probabilities.cpu().numpy(),
            waveform=shown.numpy(),
            image=image.cpu().numpy(),
        )


def choose_run(runs_dir: Path, model: str) -> FinishedRun:
    """The clean run of ``model`` with the best validation UAR.

    The choice never looks at the test scores, which stay an unbiased estimate.
    """
    runs = collect_runs(runs_dir).get(model)
    if not runs:
        msg = f"{runs_dir} has no finished clean run of {model}"
        raise ValueError(msg)
    return max(runs, key=lambda run: run.metrics.validation.uar)


def save_bundle(run_folder: Path, destination: Path) -> Path:
    """Package the weights of a finished run as a bundle in ``destination``.

    The folder is filled under a temporary name and renamed at the end, so a
    bundle is either complete or absent. An existing ``destination`` is an
    error rather than being overwritten.
    """
    if destination.exists():
        msg = f"{destination} already exists; remove it or choose another folder"
        raise FileExistsError(msg)
    run = read_run(run_folder)
    settings = run.config.models[run.info.model].without_downloads()
    config = run.config.model_copy(update={"models": {run.info.model: settings}})
    card = ModelCard(model=run.info.model, config=config, run=run.info, metrics=run.metrics)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix=f".{destination.name}-"))
    staging.chmod(0o755)  # mkdtemp makes it private to the owner
    try:
        shutil.copyfile(run_folder / WEIGHTS_FILE, staging / WEIGHTS_FILE)
        (staging / CARD_FILE).write_text(card.model_dump_json(indent=2), encoding="utf-8")
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def load_bundle(folder: Path) -> ModelBundle:
    """Rebuild the network of a bundle on the CPU, with its trained weights."""
    card = ModelCard.model_validate_json((folder / CARD_FILE).read_text(encoding="utf-8"))
    model = build_model(card.config, card.model)
    state = torch.load(folder / WEIGHTS_FILE, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return ModelBundle(card, model)
