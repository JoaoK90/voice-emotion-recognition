"""Download files with retries, writing each one in a single step."""

import hashlib
import logging
import shutil
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

_ATTEMPTS = 3
_RETRY_DELAY_S = 2.0
_TIMEOUT_S = 60.0
_HEADERS = {"User-Agent": "voice-emotion-recognition (course project)"}

log = logging.getLogger(__name__)


def fetch(url: str, destination: Path) -> None:
    """Download ``url`` to ``destination`` unless that file already exists.

    A failed attempt is retried after a short wait; the last failure is raised.
    """
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, _ATTEMPTS):
        try:
            _download(url, destination)
        except OSError:
            log.warning("Download of %s failed, retrying (%d/%d)", url, attempt, _ATTEMPTS)
            time.sleep(_RETRY_DELAY_S * attempt)
        else:
            return
    _download(url, destination)


def _download(url: str, destination: Path) -> None:
    """Stream ``url`` into a ``.part`` file and rename it once complete.

    An interrupted transfer therefore never leaves a truncated file that looks
    finished.
    """
    partial = destination.with_name(f"{destination.name}.part")
    try:
        with (
            urlopen(Request(url, headers=_HEADERS), timeout=_TIMEOUT_S) as response,
            partial.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def fetch_all(downloads: Iterable[tuple[str, Path]], workers: int) -> None:
    """Run :func:`fetch` for many ``(url, destination)`` pairs in parallel.

    The first download that still fails after its retries stops the run:
    downloads that have not started yet are cancelled and the error is raised.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, url, path) for url, path in downloads]
        try:
            for future in futures:
                future.result()
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def md5(path: Path) -> str:
    """Hexadecimal MD5 digest of a file, as corpus download pages publish it."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()
