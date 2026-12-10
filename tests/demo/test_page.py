from pathlib import Path

import gradio as gr
import pytest
import soundfile
from gradio.data_classes import FileData
from matplotlib.figure import Figure

from tests.conftest import DEFAULT_CONFIG
from voice_emotion import cli
from voice_emotion.audio import Waveform
from voice_emotion.bundle import ModelBundle
from voice_emotion.demo import build_demo, launch_options, markup
from voice_emotion.demo.analysis import Analysis
from voice_emotion.demo.page import ClassifyStep, prepare_recording, render, stop


def test_launch_options_point_the_styles_at_the_bundled_fonts() -> None:
    options = launch_options()

    assert "__ASSET_URL__" not in options["css"]
    assert "/gradio_api/file=" in options["css"]
    assert "Inter.ttf" in options["css"]
    assert options["footer_links"] == []
    assert "dark" in options["js"]


def test_preparing_checks_the_recording_and_locks_the_button(recording: Path) -> None:
    waveform, status, button = prepare_recording(str(recording), 16_000)

    assert waveform.shape == (32_000,)
    assert status == "Analysing 2.0 s of audio…"
    assert button.interactive is False


def test_a_missing_or_unreadable_recording_shows_its_reason(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")

    with pytest.raises(gr.Error, match="Record or upload a sentence first"):
        prepare_recording(None, 16_000)
    with pytest.raises(gr.Error, match="could not be read as audio"):
        prepare_recording(str(empty), 16_000)


@pytest.mark.parametrize("extension", ["flac", "ogg", "mp3"])
def test_an_upload_reaches_the_networks_without_ffmpeg(
    models: list[ModelBundle], recording: Path, extension: str
) -> None:
    upload = recording.with_suffix(f".{extension}")
    soundfile.write(upload, *soundfile.read(recording))
    page = build_demo(models, badge="Test")
    (audio,) = [block for block in page.blocks.values() if isinstance(block, gr.Audio)]

    # Gradio passes the file on untouched, so it needs no ffmpeg to convert it.
    assert audio.preprocess(FileData(path=str(upload))) == str(upload)
    waveform, _, _ = prepare_recording(str(upload), 16_000)

    assert waveform.shape == (32_000,)


def test_the_page_runs_the_networks_through_the_gpu_step(
    models: list[ModelBundle], recording: Path
) -> None:
    gpu_calls: list[int] = []

    def on_gpu(step: ClassifyStep) -> ClassifyStep:
        def run(waveform: Waveform) -> Analysis:
            gpu_calls.append(len(waveform))
            return step(waveform)

        return run

    page = build_demo(models, badge="Test", run_on_gpu=on_gpu)
    steps = {block.name: block.fn for block in page.fns.values()}
    waveform, _, _ = steps["prepare"](str(recording))  # type: ignore[misc]
    analysis = steps["run"](waveform)  # type: ignore[misc]
    cards, bars, spectrogram, status = render(analysis)

    assert gpu_calls == [32_000]
    assert "verdict-emotion" in cards
    assert bars.count('class="bar-row"') == 6
    assert isinstance(spectrogram, Figure)
    assert status.startswith("Analysed **2.0 s**")
    assert stop()[1] == markup.FAILED


def test_the_page_refuses_more_networks_than_colours(models: list[ModelBundle]) -> None:
    with pytest.raises(ValueError, match="colours for 2 networks, not 3"):
        build_demo([*models, models[0]], badge="Test")


def test_demo_command_serves_the_bundles(
    bundles_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched: list[dict[str, object]] = []
    monkeypatch.setattr(gr.Blocks, "launch", lambda _, **options: launched.append(options))

    cli.main(["demo", "--config", str(DEFAULT_CONFIG), "--bundles", str(bundles_dir)])

    (options,) = launched
    assert options["server_port"] == 7860
    assert "theme" in options
