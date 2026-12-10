from dataclasses import replace

import numpy as np
import pytest

from tests.conftest import tone
from voice_emotion.bundle import ModelBundle
from voice_emotion.demo import markup
from voice_emotion.demo.analysis import Analysis, classify
from voice_emotion.emotions import Emotion


@pytest.fixture
def analysis(models: list[ModelBundle]) -> Analysis:
    return classify(models, tone(2.0, models[0].sample_rate))


def _choose(analysis: Analysis, emotions: list[Emotion]) -> Analysis:
    verdicts = tuple(
        replace(verdict, emotion=emotion)
        for verdict, emotion in zip(analysis.verdicts, emotions, strict=True)
    )
    return replace(analysis, verdicts=verdicts)


def test_cards_say_when_the_networks_agree(analysis: Analysis) -> None:
    agreed = markup.verdict_cards(_choose(analysis, [Emotion.FEAR, Emotion.FEAR]))
    split = markup.verdict_cards(_choose(analysis, [Emotion.FEAR, Emotion.ANGER]))
    alone = markup.verdict_cards(replace(analysis, verdicts=analysis.verdicts[:1]))

    assert "The networks agree: <strong>fear</strong>." in agreed
    assert agreed.count('class="verdict"') == 2
    assert "Fear" in agreed
    assert "The networks disagree" in split
    assert '<p class="agreement"></p>' in alone


def test_bars_start_empty_and_fill_with_the_probabilities() -> None:
    labels = (Emotion.ANGER, Emotion.SADNESS)
    titles = ["First", "Second"]

    empty = markup.probability_bars(labels, titles)
    filled = markup.probability_bars(
        labels, titles, [np.array([0.75, 0.25]), np.array([0.999, 0.001])]
    )

    assert empty.count("width:0.0%") == 4
    assert 'title="First"' in empty
    assert "width:75.0%" in filled
    assert 'title="Second: 0.1%"' in filled
    # A share too small to read gets no number, only its tooltip.
    assert filled.count('<span class="bar-value"></span>') == 1
    assert '<span class="bar-value">75%</span>' in filled


def test_there_is_a_colour_for_at_most_two_networks() -> None:
    assert markup.series_colours(2) == markup.SERIES

    with pytest.raises(ValueError, match="colours for 2 networks, not 3"):
        markup.series_colours(3)


def test_the_status_line_says_how_the_recording_was_cut(analysis: Analysis) -> None:
    long = replace(analysis, recording_seconds=7.5)

    assert "centred in 3 s of silence" in markup.describe_input(analysis)
    assert "7.5 s** of audio, 3 s at a time" in markup.describe_input(long)


def test_about_gives_each_network_its_own_test_score(models: list[ModelBundle]) -> None:
    text = markup.about(models)

    for bundle in models:
        assert f"UAR {bundle.card.metrics.test.uar:.3f}" in text
        assert f"test fold {bundle.card.run.test_fold}" in text
    assert "guessing at random gives 0.167" in text


def test_page_text_is_escaped() -> None:
    assert "&lt;b&gt;" in markup.header("<b>")
    assert "a &amp; b" in markup.help_caption("a & b", "hint")
    assert "<h2>Q&amp;A</h2>" in markup.panel_heading("01", "Q&A", "<TAG>")
    assert "&lt;TAG&gt;" in markup.panel_heading("01", "Q&A", "<TAG>")


def test_a_panel_heading_shows_a_tag_only_when_given_one() -> None:
    assert "format-tag" in markup.panel_heading("03", "Spectrogram", "64 MEL BANDS")
    assert "format-tag" not in markup.panel_heading("01", "Your voice")
