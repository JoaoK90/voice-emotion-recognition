import pytest

from tests.conftest import tone
from voice_emotion.bundle import ModelBundle
from voice_emotion.demo.analysis import classify
from voice_emotion.demo.figures import spectrogram_figure


@pytest.mark.parametrize(("seconds", "shown"), [(2.0, 3.0), (4.5, 4.5)])
def test_the_spectrogram_spans_the_audio_the_networks_received(
    models: list[ModelBundle], seconds: float, shown: float
) -> None:
    figure = spectrogram_figure(classify(models, tone(seconds, models[0].sample_rate)))

    wave, image, colourbar = figure.axes
    assert wave.get_xlim() == image.get_xlim() == pytest.approx((0, shown))
    assert [label.get_text() for label in image.get_yticklabels()] == [
        "250",
        "500",
        "1k",
        "2k",
        "4k",
    ]
    assert [label.get_text() for label in colourbar.get_yticklabels()] == ["quiet", "loud"]
