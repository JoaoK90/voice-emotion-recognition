import re
from pathlib import Path

import gradio

SPACE = Path(__file__).parents[1] / "deploy" / "space"


def test_the_space_runs_the_gradio_version_of_the_lock() -> None:
    card = (SPACE / "README.md").read_text(encoding="utf-8")

    assert f"\nsdk_version: {gradio.__version__}\n" in card


def test_the_space_installs_this_package_from_a_pinned_commit() -> None:
    requirements = (SPACE / "requirements.txt").read_text(encoding="utf-8")
    package = r"voice-emotion\[demo\] @ git\+https://github\.com/JoaoK90/voice-emotion-recognition"

    assert re.search(rf"^{package}@[0-9a-f]{{40}}$", requirements, re.MULTILINE)
