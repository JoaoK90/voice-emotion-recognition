from pathlib import Path
from urllib.error import URLError

import pytest

from voice_emotion.data import download


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []
    monkeypatch.setattr("time.sleep", delays.append)
    return delays


def test_fetch_copies_the_file(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"audio")
    destination = tmp_path / "out" / "copy.bin"

    download.fetch(source.as_uri(), destination)

    assert destination.read_bytes() == b"audio"


def test_fetch_keeps_a_file_that_is_already_there(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"new")
    destination = tmp_path / "copy.bin"
    destination.write_bytes(b"old")

    download.fetch(source.as_uri(), destination)

    assert destination.read_bytes() == b"old"


def test_fetch_retries_then_raises_and_leaves_nothing_behind(
    tmp_path: Path, no_retry_delay: list[float]
) -> None:
    destination = tmp_path / "copy.bin"

    with pytest.raises(URLError):
        download.fetch((tmp_path / "missing.bin").as_uri(), destination)

    assert len(no_retry_delay) == 2  # three attempts, two waits
    assert list(tmp_path.iterdir()) == []


def test_fetch_all_downloads_every_pair(tmp_path: Path) -> None:
    sources = []
    for index in range(5):
        source = tmp_path / f"{index}.bin"
        source.write_bytes(bytes([index]))
        sources.append(source)

    download.fetch_all(
        ((source.as_uri(), tmp_path / "out" / source.name) for source in sources), workers=3
    )

    assert sorted(path.read_bytes() for path in (tmp_path / "out").iterdir()) == [
        bytes([index]) for index in range(5)
    ]


def test_fetch_all_raises_the_first_failure(tmp_path: Path) -> None:
    with pytest.raises(URLError):
        download.fetch_all([((tmp_path / "missing.bin").as_uri(), tmp_path / "x.bin")], workers=2)


def test_md5_matches_the_reference_digest(tmp_path: Path) -> None:
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")

    assert download.md5(path) == "900150983cd24fb0d6963f7d28e17f72"
