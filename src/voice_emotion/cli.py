"""Command line: ``voice-emotion COMMAND [--config PATH]``.

Each command is one function that takes the loaded config. Adding a stage's
command means adding one line to ``COMMANDS``.
"""

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from voice_emotion import waveforms
from voice_emotion.config import Config, load_config
from voice_emotion.data import prepare

COMMANDS: dict[str, tuple[Callable[[Config], None], str]] = {
    "prepare-data": (
        prepare.prepare_data,
        "Download the corpora and check that every clip can be used.",
    ),
    "make-folds": (
        prepare.make_folds,
        "Assign speakers to folds and write the folds file (run once, then commit it).",
    ),
    "cache-audio": (
        waveforms.cache_audio,
        "Decode and resample every clip once into data/cache, for fast training.",
    ),
}


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the arguments and run the chosen command."""
    parser = argparse.ArgumentParser(prog="voice-emotion", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, summary) in COMMANDS.items():
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument(
            "--config",
            type=Path,
            default=Path("configs/default.yaml"),
            help="experiment config (default: %(default)s)",
        )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run, _ = COMMANDS[args.command]
    run(load_config(args.config))
