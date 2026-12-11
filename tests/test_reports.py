import json
import shutil
import statistics
from pathlib import Path

import pytest

from tests.conftest import COMMIT
from voice_emotion import evaluation
from voice_emotion.config import Config, Corpus
from voice_emotion.evaluation import collect_runs
from voice_emotion.reports import Report, Spread, build_report, render_markdown, write_report
from voice_emotion.training import train

pytestmark = pytest.mark.usefixtures("committed_tree")


def test_the_report_summarises_each_model_over_its_test_folds(training_config: Config) -> None:
    folders = train(training_config, "tiny", [1, 0])
    finished = [evaluation.read_run(folder) for folder in reversed(folders)]
    uars = [run.metrics.test.uar for run in finished]

    report = build_report(training_config.training.runs_dir)

    (summary,) = report.models
    assert summary.folds == [0, 1]
    assert summary.uar.mean == pytest.approx(statistics.fmean(uars))
    assert summary.uar.std == pytest.approx(statistics.stdev(uars))
    assert set(summary.uar_by_corpus) == {Corpus.RAVDESS}
    assert set(summary.recall_by_emotion) == set(training_config.labels)
    assert sum(map(sum, summary.confusion)) == sum(run.info.test_clips for run in finished)
    assert report.chance_uar == pytest.approx(1 / 6)
    assert [(row.test_fold, row.commit) for row in report.runs] == [(0, "9b4da54"), (1, "9b4da54")]


def test_unfinished_runs_and_runs_with_uncommitted_changes_are_left_out(
    training_config: Config, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (clean,) = train(training_config, "tiny", [0])
    monkeypatch.setattr(evaluation, "git_state", lambda: (COMMIT, True))
    (dirty,) = train(training_config, "tiny", [1])
    crashed = training_config.training.runs_dir / "20260101-000000-tiny-fold2"
    crashed.mkdir()
    (crashed / "config.yaml").touch()

    with caplog.at_level("INFO"):
        collected = collect_runs(training_config.training.runs_dir)

    assert [run.folder for run in collected["tiny"]] == [clean]
    assert f"Skipping {dirty.name}: it ran with uncommitted changes" in caplog.text
    assert f"Skipping {crashed.name}: the run did not finish" in caplog.text


def test_two_clean_runs_of_one_fold_are_an_error(training_config: Config) -> None:
    (folder,) = train(training_config, "tiny", [0])
    shutil.copytree(folder, folder.with_name("20260101-000000-tiny-fold0"))

    with pytest.raises(ValueError, match=r"tiny has more than one clean run for test folds \[0\]"):
        collect_runs(training_config.training.runs_dir)


def test_a_folder_without_clean_runs_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no finished clean run in"):
        build_report(tmp_path)


def test_runs_with_different_labels_cannot_share_a_report(training_config: Config) -> None:
    (folder,) = train(training_config, "tiny", [0])
    other = folder.with_name("20260101-000000-other-fold0")
    shutil.copytree(folder, other)
    info = json.loads((other / "run.json").read_text(encoding="utf-8"))
    metrics = json.loads((other / "metrics.json").read_text(encoding="utf-8"))
    info["model"] = "other"
    metrics["labels"].reverse()
    (other / "run.json").write_text(json.dumps(info), encoding="utf-8")
    (other / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(ValueError, match="do not share the same labels"):
        build_report(training_config.training.runs_dir)


@pytest.mark.parametrize(("values", "text"), [([0.5], "0.500"), ([0.6, 0.7], "0.650 ± 0.071")])
def test_a_spread_prints_its_mean_and_a_std_when_there_is_one(
    values: list[float], text: str
) -> None:
    assert str(Spread.of(values)) == text


def test_write_report_saves_the_tables_and_a_confusion_matrix_per_model(
    training_config: Config, tmp_path: Path
) -> None:
    train(training_config, "tiny", [0, 1])
    report = build_report(training_config.training.runs_dir)

    write_report(report, tmp_path / "reports")

    assert sorted(path.name for path in (tmp_path / "reports").iterdir()) == [
        "confusion-tiny.png",
        "results.json",
        "results.md",
    ]
    saved = (tmp_path / "reports" / "results.json").read_text(encoding="utf-8")
    assert Report.model_validate_json(saved) == report
    markdown = (tmp_path / "reports" / "results.md").read_text(encoding="utf-8")
    assert markdown == render_markdown(report)
    assert "chance UAR is 0.167" in markdown
    assert f"| tiny | 2 | {report.models[0].uar} |" in markdown
