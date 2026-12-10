"""The demo page: Gradio layout, theme and the chain of events.

The layout, palette and type come from the Motion Studio Space, and so does
the chain behind the button: read the recording on the CPU, classify it in a
short call that ``run_on_gpu`` can hand to ZeroGPU, then draw on the CPU.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, TypedDict
from urllib.parse import quote

import gradio as gr
from matplotlib.figure import Figure

from voice_emotion.audio import Waveform
from voice_emotion.bundle import ModelBundle
from voice_emotion.demo import markup
from voice_emotion.demo.analysis import (
    MAX_SECONDS,
    Analysis,
    classify,
    model_title,
    read_recording,
)
from voice_emotion.demo.figures import WAVEFORM, spectrogram_figure

# Styles, scripts and fonts of the page.
ASSETS = Path(__file__).parent / "assets"
# Gradio keeps uploads and session state this long, in seconds, then deletes them.
KEEP_SECONDS = 3600

ClassifyStep = Callable[[Waveform], Analysis]

_COLOURS = {
    "body_background_fill": "#0B1020",
    "body_text_color": "#EDF0F7",
    "body_text_color_subdued": "#BFC8DA",
    "background_fill_primary": "#10182A",
    "background_fill_secondary": "#0D1526",
    "border_color_primary": "#2B354C",
    "border_color_accent": "#BAA3E5",
    "border_color_accent_subdued": "#786995",
    "color_accent_soft": "#25253C",
    "link_text_color": "#BAA3E5",
    "link_text_color_hover": "#E0D4F8",
    "block_background_fill": "#10182A",
    "block_border_color": "#2B354C",
    "block_info_text_color": "#BFC8DA",
    "block_label_background_fill": "#10182A",
    "block_label_text_color": "#BFC8DA",
    "block_title_text_color": "#EDF0F7",
    "panel_background_fill": "#10182A",
    "panel_border_color": "#2B354C",
    "accordion_text_color": "#EDF0F7",
    "input_background_fill": "#0B1324",
    "input_background_fill_focus": "#0D1629",
    "input_background_fill_hover": "#121C30",
    "input_border_color": "#33405A",
    "input_border_color_focus": "#BAA3E5",
    "input_border_color_hover": "#65718A",
    "input_placeholder_color": "#8C98B0",
    "loader_color": "#BAA3E5",
    "button_primary_background_fill": "#BAA3E5",
    "button_primary_background_fill_hover": "#E0D4F8",
    "button_primary_border_color": "#BAA3E5",
    "button_primary_text_color": "#101426",
    "button_secondary_background_fill": "#172238",
    "button_secondary_background_fill_hover": "#24314B",
    "button_secondary_border_color": "#3A4560",
    "button_secondary_text_color": "#EDF0F7",
}
_RADII = (
    "block_radius",
    "container_radius",
    "input_radius",
    "button_large_radius",
    "button_medium_radius",
    "button_small_radius",
)


class LaunchOptions(TypedDict):
    """Keyword arguments of ``Blocks.launch`` that style the page."""

    theme: gr.themes.Base
    css: str
    js: str
    footer_links: list[Literal["api", "gradio", "settings", "runs"] | dict[str, str]]


def launch_options() -> LaunchOptions:
    """The Motion Studio theme, styles and script, with this package's fonts."""
    theme = gr.themes.Base(
        primary_hue="purple",
        neutral_hue="slate",
        font=["Inter", "sans-serif"],
        font_mono=["Consolas", "monospace"],
    )
    # Both palettes get the same colours, so a light-mode URL cannot change the page.
    theme.set(
        **_COLOURS,
        **{f"{name}_dark": colour for name, colour in _COLOURS.items()},
        **dict.fromkeys(_RADII, "12px"),
    )
    gr.set_static_paths(paths=[ASSETS])
    asset_url = "/gradio_api/file=" + quote(ASSETS.as_posix(), safe="/:")
    css = (ASSETS / "studio.css").read_text(encoding="utf-8").replace("__ASSET_URL__", asset_url)
    return LaunchOptions(
        theme=theme,
        css=css,
        js=(ASSETS / "studio.js").read_text(encoding="utf-8"),
        footer_links=[],
    )


def prepare_recording(path: str | None, sample_rate: int) -> tuple[Waveform, str, gr.Button]:
    """First step, on the CPU: check and resample the recording, and lock the button."""
    if path is None:
        msg = "Record or upload a sentence first."
        raise gr.Error(msg)
    try:
        waveform = read_recording(Path(path), sample_rate)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    seconds = len(waveform) / sample_rate
    return (
        waveform,
        f"Analysing {seconds:.1f} s of audio…",
        gr.Button("Analysing…", interactive=False),
    )


def render(analysis: Analysis) -> tuple[str, str, Figure, str]:
    """Last step, on the CPU: the cards, the bars, the spectrogram and the status line."""
    bars = markup.probability_bars(
        analysis.labels,
        [verdict.title for verdict in analysis.verdicts],
        [verdict.probabilities for verdict in analysis.verdicts],
    )
    return (
        markup.verdict_cards(analysis),
        bars,
        spectrogram_figure(analysis),
        markup.describe_input(analysis),
    )


def unlock() -> gr.Button:
    """Give the button back once the chain has ended."""
    return gr.Button(markup.ANALYSE, interactive=True)


def stop() -> tuple[gr.Button, str]:
    """After a failed step: give the button back and say so. Gradio shows the error itself."""
    return unlock(), markup.FAILED


def _html(value: str) -> gr.HTML:
    return gr.HTML(value, container=False)


def _help_caption(text: str, hint: str) -> gr.HTML:
    # Each gr.HTML has its own shadow root, so every tooltip binds its own script and styles.
    return gr.HTML(
        markup.help_caption(text, hint),
        container=False,
        css_template=(ASSETS / "tooltip.css").read_text(encoding="utf-8"),
        js_on_load=(ASSETS / "tooltip.js").read_text(encoding="utf-8"),
    )


def build_demo(
    models: Sequence[ModelBundle],
    *,
    badge: str,
    run_on_gpu: Callable[[ClassifyStep], ClassifyStep] = lambda step: step,
) -> gr.Blocks:
    """The page for ``models`` (from :func:`~voice_emotion.demo.analysis.load_models`).

    ``badge`` is the hardware shown in the header. On a ZeroGPU Space,
    ``run_on_gpu`` is ``spaces.GPU``; the default runs the networks where they are.
    """
    markup.series_colours(len(models))  # more networks than colours fails now, not on first use
    titles = [model_title(bundle.card.config.models[bundle.card.model]) for bundle in models]
    labels = models[0].labels
    features = models[0].card.config.features

    @run_on_gpu
    def classify_recording(waveform: Waveform) -> Analysis:
        return classify(models, waveform)

    def prepare(path: str | None) -> tuple[Waveform, str, gr.Button]:
        return prepare_recording(path, features.sample_rate)

    demo = gr.Blocks(
        title="Emotion Studio · Voice emotion recognition",
        delete_cache=(KEEP_SECONDS, KEEP_SECONDS),
    )
    with demo:
        waveform_state = gr.State(None, time_to_live=KEEP_SECONDS)
        analysis_state = gr.State(None, time_to_live=KEEP_SECONDS)
        _html(markup.header(badge))
        with gr.Row(elem_id="studio-workspace", equal_height=False):
            with gr.Column(scale=4, min_width=320, elem_classes="studio-panel"):
                _html(markup.panel_heading("01", "Your voice", f"1 TO {MAX_SECONDS:g} S"))
                _help_caption(
                    "Recording",
                    "Record with the microphone or upload an audio file. It is converted to "
                    f"{features.sample_rate // 1000} kHz mono, the format of the training clips.",
                )
                recording = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    format="wav",
                    show_label=False,
                    elem_id="recording",
                    waveform_options=gr.WaveformOptions(
                        waveform_color=WAVEFORM, waveform_progress_color="#BAA3E5"
                    ),
                )
                _html(markup.TIPS)
                button = gr.Button(
                    markup.ANALYSE, variant="primary", interactive=False, elem_id="analyse-button"
                )
                status = gr.Markdown(markup.WAITING, elem_id="status")
            with gr.Column(
                scale=7, min_width=380, elem_id="result-panel", elem_classes="studio-panel"
            ):
                _html(
                    markup.panel_heading("02", "What the networks hear", f"{len(labels)} EMOTIONS")
                )
                verdicts = _html(markup.NO_VERDICT)
                _help_caption(
                    "Probability of each emotion",
                    "The softmax output of each network. For a recording longer than "
                    f"{features.clip_ms // 1000} s it is the mean over windows that overlap "
                    "by half.",
                )
                bars = _html(markup.probability_bars(labels, titles))
        with gr.Column(elem_id="spectrogram-panel", elem_classes="studio-panel"):
            _html(
                markup.panel_heading(
                    "03",
                    "What the networks see",
                    f"{features.n_mels} MEL BANDS · {features.hop_ms} MS HOP",
                )
            )
            _help_caption(
                "Log-mel spectrogram the networks classify",
                "Computed by the first layer of the networks: time runs left to right, pitch "
                "goes up, and light means loud for this recording. The waveform above it is the "
                "audio that layer received.",
            )
            spectrogram = gr.Plot(show_label=False, format="png", elem_id="spectrogram-plot")
        with gr.Accordion("About this demo", open=False, elem_id="studio-information"):
            gr.Markdown(markup.about(models))
        _html(markup.footer())

        recording.change(
            lambda path: gr.Button(interactive=path is not None),
            inputs=recording,
            outputs=button,
            show_progress="hidden",
            api_visibility="private",
        )
        preparation = button.click(
            prepare,
            inputs=recording,
            outputs=[waveform_state, status, button],
            trigger_mode="once",
            api_visibility="private",
        )
        inference = preparation.success(
            classify_recording,
            inputs=waveform_state,
            outputs=analysis_state,
            show_progress_on=[verdicts, bars, spectrogram],
            api_visibility="private",
        )
        drawing = inference.success(
            render,
            inputs=analysis_state,
            outputs=[verdicts, bars, spectrogram, status],
            api_visibility="private",
        )
        drawing.success(unlock, outputs=button, api_visibility="private", queue=False)
        for step in (preparation, inference, drawing):
            step.failure(stop, outputs=[button, status], api_visibility="private", queue=False)
    demo.queue(max_size=16)
    return demo
