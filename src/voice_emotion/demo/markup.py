"""The HTML and Markdown of the page, as plain strings that tests can read.

Probabilities are drawn as HTML bars rather than a picture: they follow the
width of the screen, stay sharp, and their numbers are text. The two series
colours passed the dataviz palette validator on the panel colour (CVD ΔE 14.4,
normal-vision ΔE 23.7, contrast above 3:1), and every bar also carries its
network's name in a legend and a tooltip, so colour is never the only cue.
"""

import hashlib
from collections.abc import Sequence
from html import escape

import numpy as np
from numpy.typing import NDArray

from voice_emotion.bundle import ModelBundle
from voice_emotion.demo.analysis import MAX_SECONDS, Analysis, model_title
from voice_emotion.emotions import Emotion

REPOSITORY = "https://github.com/JoaoK90/voice-emotion-recognition"
TEAM = ("François GRASTILLEUR", "João Kennedy RODRIGUES LEITAO FILHO", "Pedro MONTEIRO RIPPER")
ANALYSE = "Analyse emotion"
WAITING = f"Record or upload a sentence, then press **{ANALYSE}**."
FAILED = "The last analysis stopped. Try another recording."
# One colour per network, best first.
SERIES = ("#A07CF0", "#1E9E8E")
# Bars below this share show no number, only their tooltip.
_SMALLEST_LABELLED = 0.005

TIPS = """
<div id="tips-box">
  <strong>Try it</strong>
  Act one emotion: anger, disgust, fear, happiness, neutral or sadness. The networks
  learned from actors, so sentences from their scripts work well, such as
  <q>Kids are talking by the door</q> or <q>It's eleven o'clock</q>.
</div>
"""

NO_VERDICT = (
    '<div class="verdicts"><div class="verdict verdict-empty">'
    "The emotion each network hears will appear here.</div></div>"
)


def series_colours(count: int) -> tuple[str, ...]:
    """The colour of each of ``count`` networks, best first."""
    if count > len(SERIES):
        msg = f"the page has colours for {len(SERIES)} networks, not {count}"
        raise ValueError(msg)
    return SERIES[:count]


def _name(emotion: Emotion) -> str:
    return emotion.capitalize()


def header(badge: str) -> str:
    """Brand, hardware badge and introduction."""
    return f"""
<header class="studio-header">
  <a class="brand" href="{REPOSITORY}" target="_blank" rel="noopener" aria-label="Source code">
    <span class="brand-mark">ve.</span>
    <span>Voice emotion<span class="brand-section"> / Robotics 2026</span></span>
  </a>
  <span class="preview-tag"><span></span>{escape(badge)}</span>
</header>
<section class="studio-intro">
  <div class="eyebrow">SPEECH EMOTION RECOGNITION WITH CNNS</div>
  <h1>Emotion Studio<span>.</span></h1>
  <p>Record a sentence. Two convolutional networks read its log-mel spectrogram and
  each names one of six emotions.</p>
</section>
"""


def panel_heading(number: str, title: str, tag: str) -> str:
    """Numbered panel title, as in Motion Studio."""
    return (
        f'<div class="panel-heading"><span class="section-number">{number}</span>'
        f'<h2>{escape(title)}</h2><span class="format-tag">{escape(tag)}</span></div>'
    )


def help_caption(text: str, hint: str) -> str:
    """A field caption with an "i" that shows ``hint``, bound by ``assets/tooltip.js``."""
    tooltip_id = "help-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return (
        f'<div class="field-caption">{escape(text)}'
        f'<span class="help-anchor" tabindex="0" role="button" aria-label="About {escape(text)}" '
        f'aria-describedby="{tooltip_id}" title="{escape(hint)}">i</span>'
        f'<div id="{tooltip_id}" class="help-tooltip" role="tooltip" popover="manual">'
        f"{escape(hint)}</div></div>"
    )


def verdict_cards(analysis: Analysis) -> str:
    """One card per network with the emotion it hears, then whether they agree."""
    cards = "".join(
        f'<div class="verdict" style="--series:{colour}">'
        f'<span class="verdict-model"><i aria-hidden="true"></i>{escape(verdict.title)}</span>'
        f'<div class="verdict-emotion">{_name(verdict.emotion)}'
        f"<span>{verdict.confidence:.0%}</span></div></div>"
        for verdict, colour in zip(
            analysis.verdicts, series_colours(len(analysis.verdicts)), strict=True
        )
    )
    emotions = {verdict.emotion for verdict in analysis.verdicts}
    if len(analysis.verdicts) == 1:
        agreement = ""
    elif len(emotions) == 1:
        agreement = f"The networks agree: <strong>{analysis.verdicts[0].emotion}</strong>."
    else:
        agreement = "The networks disagree, so the recording is ambiguous to them."
    return f'<div class="verdicts">{cards}</div><p class="agreement">{agreement}</p>'


def _track(title: str, colour: str, share: float | None) -> str:
    width = 0.0 if share is None else 100 * share
    value = f"{share:.0%}" if share is not None and share >= _SMALLEST_LABELLED else ""
    tooltip = escape(title) if share is None else f"{escape(title)}: {share:.1%}"
    return (
        f'<div class="bar-track" title="{tooltip}">'
        f'<span class="bar" style="--series:{colour};width:{width:.1f}%"></span>'
        f'<span class="bar-value">{value}</span></div>'
    )


def probability_bars(
    labels: Sequence[Emotion],
    titles: Sequence[str],
    probabilities: Sequence[NDArray[np.float32]] = (),
) -> str:
    """Bars of the probability of each emotion, one per network; empty tracks before a result."""
    colours = series_colours(len(titles))
    shares: Sequence[Sequence[float | None]] = (
        [network.tolist() for network in probabilities]
        if probabilities
        else [[None] * len(labels)] * len(titles)
    )
    legend = "".join(
        f'<span><i style="--series:{colour}" aria-hidden="true"></i>{escape(title)}</span>'
        for title, colour in zip(titles, colours, strict=True)
    )
    rows = []
    for row, label in enumerate(labels):
        tracks = "".join(
            _track(title, colour, network[row])
            for title, colour, network in zip(titles, colours, shares, strict=True)
        )
        rows.append(
            f'<div class="bar-row"><span class="bar-label">{_name(label)}</span>'
            f'<div class="bar-tracks">{tracks}</div></div>'
        )
    return f'<div class="bars"><div class="bars-legend">{legend}</div>{"".join(rows)}</div>'


def describe_input(analysis: Analysis) -> str:
    """Status line: how the recording was fed to the networks."""
    seconds = analysis.recording_seconds
    clip_seconds = analysis.features.clip_ms / 1000
    if seconds <= clip_seconds:
        return (
            f"Analysed **{seconds:.1f} s** of audio, centred in {clip_seconds:g} s of silence "
            "as the training clips were."
        )
    return (
        f"Analysed **{seconds:.1f} s** of audio in {clip_seconds:g} s windows that overlap "
        "by half; the probabilities are averaged over them."
    )


def _score_line(bundle: ModelBundle) -> str:
    card = bundle.card
    title = model_title(card.config.models[card.model])
    return (
        f"- **{title}** (`{card.model}`): UAR {card.metrics.test.uar:.3f} on the "
        f"{card.run.test_clips:,} clips of test fold {card.run.test_fold}, whose speakers it "
        "never heard."
    )


def about(models: Sequence[ModelBundle]) -> str:
    """The text of "About this demo", with each network's own test score."""
    features = models[0].card.config.features
    clip_seconds = features.clip_ms / 1000
    chance = 1 / len(models[0].labels)
    scores = "\n".join(_score_line(bundle) for bundle in models)
    return f"""\
### What the spectrogram shows
The networks never see the waveform itself. Their first layer turns the
{features.sample_rate // 1000} kHz recording into a log-mel image: a
{features.window_ms} ms window every {features.hop_ms} ms, {features.n_mels} mel
bands up to {features.sample_rate // 2000} kHz, in decibels, then standardised to
zero mean and unit variance. The page draws the image computed by that same layer.
A recording shorter than {clip_seconds:g} s, the length of the training clips, is
centred in {clip_seconds:g} s of silence. A longer one is scored in windows of that
length that overlap by half, and the probabilities are averaged.

### The networks
{scores}

UAR is the recall averaged over the emotions, each weighted equally; chance is
{chance:.3f}. The [repository]({REPOSITORY}) has the scores over all five folds, by
corpus and by emotion.

### Data
The networks learned from RAVDESS and CREMA-D: 115 actors reading English
sentences with six emotions. Everyday speech is usually less marked than acted
speech, so the networks may be less sure of a natural voice.

### Your recording
Recordings stay in the server's temporary storage and are deleted within two
hours. They are not kept or used for training. Recordings longer than
{MAX_SECONDS:g} s are refused, to keep the shared GPU free.
"""


def footer() -> str:
    """Team, source code and licences."""
    return (
        '<footer class="studio-footer"><span>Voice emotion <span class="footer-dot">/</span> '
        f'Robotics 2026<span class="license-note">{escape(", ".join(TEAM))}</span></span>'
        f'<span><a href="{REPOSITORY}" target="_blank" rel="noopener">Source code ↗</a>'
        '<span class="license-note">RAVDESS: CC BY-NC-SA 4.0 · CREMA-D: ODbL · '
        "Inter and Space Grotesk: SIL OFL 1.1</span></span></footer>"
    )
