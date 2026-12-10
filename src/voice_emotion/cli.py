"""Command line: ``voice-emotion COMMAND [--config PATH] [OPTIONS]``.

Each command is a function that takes the loaded config and the parsed
arguments. Adding a stage's command means adding one entry to ``COMMANDS``.
"""

import argparse
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from voice_emotion import bundle, reports, training, waveforms
from voice_emotion.config import Config, load_config
from voice_emotion.data import prepare


def _no_options(parser: argparse.ArgumentParser) -> None:
    del parser


@dataclass(frozen=True)
class Command:
    """One subcommand: what it does, how to run it and the options it adds."""

    summary: str
    run: Callable[[Config, argparse.Namespace], object]
    add_options: Callable[[argparse.ArgumentParser], None] = _no_options


def _train_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="a name under `models` in the config")
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        metavar="K",
        help="test folds to run, one training each (default: every fold)",
    )


def _train(config: Config, args: argparse.Namespace) -> None:
    folds = args.folds if args.folds is not None else range(config.data.n_folds)
    training.train(config, args.model, folds)


def _report_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports"),
        help="folder of the report (default: %(default)s)",
    )


def _report(config: Config, args: argparse.Namespace) -> None:
    reports.write_report(reports.build_report(config.training.runs_dir), args.out)


def _bundle_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="a model with finished runs")
    parser.add_argument("--out", type=Path, required=True, help="new folder for the bundle")


def _bundle(config: Config, args: argparse.Namespace) -> None:
    run = bundle.choose_run(config.training.runs_dir, args.model)
    bundle.save_bundle(run.folder, args.out)
    logging.getLogger(__name__).info(
        "Bundled %s (test fold %d, validation UAR %.3f) into %s",
        run.folder.name,
        run.info.test_fold,
        run.metrics.validation.uar,
        args.out,
    )


def _demo_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bundles",
        type=Path,
        default=Path("bundles"),
        help="folder with one model bundle per subfolder (default: %(default)s)",
    )
    parser.add_argument("--port", type=int, default=7860, help="local port (default: %(default)s)")


def _demo(config: Config, args: argparse.Namespace) -> None:
    del config  # each bundle carries the config of its run
    # Imported here: Gradio comes with the optional `demo` extra and is slow to import.
    import torch  # noqa: PLC0415

    from voice_emotion import demo  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [model.to(device) for model in demo.load_models(args.bundles)]
    page = demo.build_demo(models, badge=f"Local · {device.upper()}")
    page.launch(server_port=args.port, **demo.launch_options())


COMMANDS: dict[str, Command] = {
    "prepare-data": Command(
        "Download the corpora and check that every clip can be used.",
        lambda config, _: prepare.prepare_data(config),
    ),
    "make-folds": Command(
        "Assign speakers to folds and write the folds file (run once, then commit it).",
        lambda config, _: prepare.make_folds(config),
    ),
    "cache-audio": Command(
        "Decode and resample every clip once into data/cache, for fast training.",
        lambda config, _: waveforms.cache_audio(config),
    ),
    "train": Command(
        "Train a model on the speaker folds and write one run folder per fold.",
        _train,
        _train_options,
    ),
    "report": Command(
        "Summarise the finished runs into tables and confusion matrices.",
        _report,
        _report_options,
    ),
    "bundle": Command(
        "Package the run of a model with the best validation UAR for the demo.",
        _bundle,
        _bundle_options,
    ),
    "demo": Command(
        "Open the web demo on this machine with the bundles of a folder.",
        _demo,
        _demo_options,
    ),
}


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the arguments and run the chosen command."""
    parser = argparse.ArgumentParser(prog="voice-emotion", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, command in COMMANDS.items():
        subparser = commands.add_parser(name, help=command.summary, description=command.summary)
        subparser.add_argument(
            "--config",
            type=Path,
            default=Path("configs/default.yaml"),
            help="experiment config (default: %(default)s)",
        )
        command.add_options(subparser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    COMMANDS[args.command].run(load_config(args.config), args)
