"""Download official SSP-SP annual crime spreadsheets with TLS verification and optional concurrency."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import json
import os
from pathlib import Path

from requests.exceptions import HTTPError, RequestException

from modules.config import DATA_RAW_DIR, INITIAL_YEAR
from modules.core import DatasetFile
from modules.util import logging_utils

logger = logging_utils.get_logger(__name__)

_INITIAL_DATASET_YEAR = INITIAL_YEAR
_BASE_URL = "https://www.ssp.sp.gov.br/assets/estatistica/transparencia/spDados"
_BASE_DATASET_NAME = "SPDadosCriminais_{}.xlsx"


def _get_dataset_file(
    year: int | str,
    dest_dir_path: str | os.PathLike[str] | Path,
    proxies: dict[str, str] | None = None,
    timeout: float | tuple[float, float] | None = None,
    verify: bool | str = True,
) -> DatasetFile | None:
    dataset_file = DatasetFile(
        filename=_BASE_DATASET_NAME.format(year),
        dest_dir_path=dest_dir_path,
    )

    try:
        dataset_file.download_dataset(
            base_url=_BASE_URL,
            proxies=proxies,
            timeout=timeout,
            verify=verify,
        )
        return dataset_file
    except HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 404:
            logger.warning("Dataset for year %s not found (HTTP 404)", year)
            return None
        logger.exception("HTTP error downloading dataset for year %s", year)
        return None
    except RequestException:
        logger.exception("Network error downloading dataset for year %s", year)
        return None


def _get_all_dataset_files(
    dest_dir_path: str | os.PathLike[str] | Path,
    initial_year: int | str = _INITIAL_DATASET_YEAR,
    final_year: int | str | None = None,
    proxies: dict[str, str] | None = None,
    timeout: float | tuple[float, float] | None = None,
    verify: bool | str = True,
    max_workers: int = 1,
) -> list[DatasetFile]:
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    start_year = int(initial_year)
    end_year = date.today().year if final_year is None else int(final_year)

    if start_year > end_year:
        raise ValueError(
            f"Initial dataset year ({start_year}) must be <= final dataset year ({end_year})"
        )

    years = list(range(start_year, end_year + 1))

    if max_workers == 1 or len(years) <= 1:
        dataset_files: list[DatasetFile] = []
        for year in years:
            logger.info("Downloading SSP-SP dataset for year %s", year)
            dataset_file = _get_dataset_file(
                year,
                dest_dir_path,
                proxies=proxies,
                timeout=timeout,
                verify=verify,
            )
            if dataset_file is None:
                if final_year is None:
                    logger.info("Stopping discovery at year %s (unavailable)", year)
                    break
                continue
            dataset_files.append(dataset_file)
        return dataset_files

    results_by_year: dict[int, DatasetFile] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(years))) as executor:
        futures = {
            executor.submit(
                _get_dataset_file,
                year,
                dest_dir_path,
                proxies,
                timeout,
                verify,
            ): year
            for year in years
        }
        for future in as_completed(futures):
            year = futures[future]
            dataset_file = future.result()
            if dataset_file is not None:
                results_by_year[year] = dataset_file

    return [results_by_year[y] for y in sorted(results_by_year)]


def _save_dataset_files(dataset_files: list[DatasetFile]) -> list[Path]:
    return [dataset_file.save_dataset() for dataset_file in dataset_files]


def download_dataset(
    dest_dir_path: str | os.PathLike[str] | Path = DATA_RAW_DIR,
    proxies: dict[str, str] | None = None,
    timeout: float | tuple[float, float] | None = None,
    *,
    initial_year: int | str = _INITIAL_DATASET_YEAR,
    final_year: int | str | None = None,
    verify: bool | str = True,
    max_workers: int = 1,
) -> list[Path]:
    """Download and persist SSP-SP annual crime spreadsheets into ``dest_dir_path``."""
    dataset_files = _get_all_dataset_files(
        dest_dir_path,
        initial_year=initial_year,
        final_year=final_year,
        proxies=proxies,
        timeout=timeout,
        verify=verify,
        max_workers=max_workers,
    )
    return _save_dataset_files(dataset_files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SSP-SP annual crime spreadsheets.")
    parser.add_argument(
        "--dest-dir-path",
        default=str(DATA_RAW_DIR),
        help="Directory where downloaded spreadsheets will be saved.",
    )
    parser.add_argument(
        "--initial-year",
        type=int,
        default=_INITIAL_DATASET_YEAR,
        help="First year to download (default: 2022).",
    )
    parser.add_argument(
        "--final-year",
        type=int,
        default=None,
        help="Last year to download (defaults to current calendar year).",
    )
    parser.add_argument(
        "--proxies",
        type=json.loads,
        help='Optional proxy configuration JSON, e.g. \'{"https": "http://proxy:8080"}\'.',
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Request timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--ca-bundle",
        default=None,
        help="Optional path to a custom CA certificate bundle for TLS verification.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of concurrent download workers (default: 1).",
    )

    args = parser.parse_args()
    verify_option: bool | str = args.ca_bundle if args.ca_bundle else True
    download_dataset(
        dest_dir_path=args.dest_dir_path,
        proxies=args.proxies,
        timeout=args.timeout,
        initial_year=args.initial_year,
        final_year=args.final_year,
        verify=verify_option,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
