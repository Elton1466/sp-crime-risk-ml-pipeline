"""HTTP dataset file abstraction with TLS verification, retries, and atomic persistence."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import requests
from requests.exceptions import HTTPError, RequestException
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from modules.util import logging_utils

logger = logging_utils.get_logger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 30.0


def _is_retryable_exception(exc: BaseException) -> bool:
    """Retry transient network failures and HTTP 5xx errors, but fail fast on HTTP 4xx."""
    if isinstance(exc, HTTPError):
        response = exc.response
        if response is not None and 400 <= response.status_code < 500:
            return False
        return True
    return isinstance(exc, RequestException)


class DatasetFile:
    """Represents a downloadable SSP-SP dataset spreadsheet with atomic disk persistence."""

    def __init__(self, filename: str, dest_dir_path: str | os.PathLike[str] | Path) -> None:
        self.filename = filename
        self.dest_dir_path = Path(dest_dir_path)
        self.filepath = self.dest_dir_path / self.filename
        self.content: bytes | None = None

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_is_retryable_exception),
        reraise=True,
    )
    def download_dataset(
        self,
        base_url: str,
        proxies: dict[str, str] | None = None,
        timeout: float | tuple[float, float] | None = _DEFAULT_TIMEOUT_SECONDS,
        verify: bool | str = True,
    ) -> bytes:
        """Download the file over HTTPS with TLS certificate verification enabled by default.

        Parameters
        ----------
        base_url : str
            Base URL hosting the dataset files.
        proxies : dict[str, str] | None, optional
            Optional requests proxy mapping.
        timeout : float | tuple[float, float] | None, optional
            Request timeout in seconds (defaults to 30.0s).
        verify : bool | str, optional
            TLS verification flag or path to a custom CA certificate bundle.
            Defaults to ``True`` (never silently disabled).
        """
        url = f"{base_url.rstrip('/')}/{self.filename}"
        effective_timeout = _DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout

        logger.debug("Downloading dataset from %s", url)
        response = requests.get(
            url,
            verify=verify,
            proxies=proxies,
            timeout=effective_timeout,
        )
        response.raise_for_status()

        self.content = response.content
        logger.debug("Downloaded %d bytes for %s", len(self.content), self.filename)
        return self.content

    def save_dataset(self) -> Path:
        """Atomically persist the downloaded bytes to ``self.filepath``."""
        if self.content is None:
            raise ValueError(
                f"Cannot save '{self.filename}': dataset content has not been downloaded yet."
            )

        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.filepath.parent,
                prefix=f".{self.filename}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_file.write(self.content)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
                tmp_path = Path(tmp_file.name)
            os.replace(tmp_path, self.filepath)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        logger.debug("Saved dataset atomically to %s", self.filepath)
        return self.filepath
