"""High-level facade to download and unify official SSP-SP datasets."""

from __future__ import annotations

import os
from pathlib import Path

from modules.config import (
    CONSOLIDATED_DATASET_NAME,
    DATA_INTERIM_DIR,
    DATA_RAW_DIR,
    INITIAL_YEAR,
)

from . import download_dataset, unify_dataset


def make_dataset(
    raw_data_path: str | os.PathLike[str] | Path = DATA_RAW_DIR,
    interim_data_path: str | os.PathLike[str] | Path = DATA_INTERIM_DIR,
    dataset_filename: str = CONSOLIDATED_DATASET_NAME,
    proxies: dict[str, str] | None = None,
    timeout: float | tuple[float, float] | None = None,
    *,
    initial_year: int | str = INITIAL_YEAR,
    final_year: int | str | None = None,
    verify: bool | str = True,
    max_workers: int = 1,
) -> Path:
    """Download SSP-SP spreadsheets into ``raw_data_path`` and unify them into ``interim_data_path``."""
    dest_file_path = Path(interim_data_path) / dataset_filename
    download_dataset.download_dataset(
        dest_dir_path=raw_data_path,
        proxies=proxies,
        timeout=timeout,
        initial_year=initial_year,
        final_year=final_year,
        verify=verify,
        max_workers=max_workers,
    )
    return unify_dataset.unify_dataset(raw_data_path, dest_file_path)
