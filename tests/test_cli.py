from pathlib import Path

import pytest
import yaml

from voice_emotion import cli, evaluation
from voice_emotion.bundle import choose_run, load_bundle
from voice_emotion.config import Config
from voice_emotion.corpora import FoldAssignment, read_table
from voice_emotion.training import train


def test_make_folds_command_writes_the_folds_file(fake_corpora: Config, tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(fake_corpora.model_dump(mode="json")), encoding="utf-8")

    cli.main(["make-folds", "--config", str(config_path)])

    assert len(read_table(fake_corpora.data.folds_file, FoldAssignment)) == 24 + 2


@pytest.mark.parametrize("argv", [[], ["train-everything"]])
def test_a_missing_or_unknown_command_exits_with_usage(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(argv)


@pytest.mark.usefixtures("committed_tree")
def test_report_and_bundle_commands_read_the_runs_of_the_config(
    training_config: Config, tmp_path: Path
) -> None:
    train(training_config, "tiny", [0, 1])
    evaluation.write_config(tmp_path, training_config)
    config = ["--config", str(tmp_path / "config.yaml")]

    cli.main(["report", *config, "--out", str(tmp_path / "reports")])
    cli.main(["bundle", *config, "--model", "tiny", "--out", str(tmp_path / "bundle")])

    assert (tmp_path / "reports" / "results.md").exists()
    chosen = choose_run(training_config.training.runs_dir, "tiny")
    assert load_bundle(tmp_path / "bundle").card.run == chosen.info
