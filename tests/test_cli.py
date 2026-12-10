from pathlib import Path

import pytest
import yaml

from voice_emotion import cli
from voice_emotion.config import Config
from voice_emotion.data.records import FoldAssignment, read_table


def test_make_folds_command_writes_the_folds_file(fake_corpora: Config, tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(fake_corpora.model_dump(mode="json")), encoding="utf-8")

    cli.main(["make-folds", "--config", str(config_path)])

    assert len(read_table(fake_corpora.data.folds_file, FoldAssignment)) == 24 + 2


@pytest.mark.parametrize("argv", [[], ["train-everything"]])
def test_a_missing_or_unknown_command_exits_with_usage(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(argv)
