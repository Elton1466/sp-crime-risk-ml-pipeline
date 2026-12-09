"""Unify annual SSP-SP Excel spreadsheets into a single validated interim CSV file."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import tempfile

import pandas as pd

from modules.config import CONSOLIDATED_DATASET_NAME, DATA_INTERIM_DIR, DATA_RAW_DIR
from modules.util import logging_utils

logger = logging_utils.get_logger(__name__)

_DEFAULT_FILE_PATTERN = r"SPDadosCriminais_\d{4}\.xlsx"


def find_excel_files(directory: str | os.PathLike[str] | Path, pattern: str = _DEFAULT_FILE_PATTERN) -> list[Path]:
    """Return sorted Excel files matching ``pattern`` inside ``directory``."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {dir_path}")

    compiled = re.compile(pattern)
    files = sorted(
        entry
        for entry in dir_path.iterdir()
        if entry.is_file() and compiled.match(entry.name)
    )
    logger.info("Found %d Excel file(s) matching '%s' in %s", len(files), pattern, dir_path)
    return files


def read_semestral_sheets(filepath: str | os.PathLike[str] | Path) -> tuple[list[pd.DataFrame], int]:
    """Read all sheets from an annual SSP-SP workbook and tag rows with ``ano_referencia``."""
    path = Path(filepath)
    match = re.search(r"(\d{4})", path.name)
    if not match:
        raise ValueError(f"Could not identify reference year from filename: {path.name}")
    year = int(match.group(1))

    dfs: list[pd.DataFrame] = []
    total_rows = 0

    with pd.ExcelFile(path, engine="openpyxl") as excel_obj:
        sheet_names = excel_obj.sheet_names
        logger.debug("Workbook %s contains sheets: %s", path.name, sheet_names)
        for sheet_name in sheet_names:
            df = pd.read_excel(excel_obj, sheet_name=sheet_name)
            df["ano_referencia"] = year
            dfs.append(df)
            total_rows += len(df)
            logger.debug("Loaded %d rows from %s [%s]", len(df), path.name, sheet_name)

    return dfs, total_rows


# Backwards-compatible alias for legacy callers referencing the original typo
read_semetral_sheets = read_semestral_sheets


def concat_and_validate(dfs: list[pd.DataFrame], expected_rows: int) -> pd.DataFrame:
    """Concatenate dataframes and verify exact row-count integrity."""
    if not dfs:
        raise ValueError("No dataframes provided for unification; verify raw Excel files exist.")

    logger.info("Concatenating %d sheet dataframe(s)...", len(dfs))
    df_final = pd.concat(dfs, ignore_index=True)

    actual_rows = len(df_final)
    if actual_rows != expected_rows:
        raise ValueError(
            f"Row count mismatch after concatenation: expected {expected_rows}, got {actual_rows}"
        )

    logger.info("Validated unified dataset with %d rows and %d columns.", actual_rows, len(df_final.columns))
    return df_final


def save_csv(df: pd.DataFrame, dest_file_path: str | os.PathLike[str] | Path, sep: str = ";") -> Path:
    """Atomically write the unified dataframe to UTF-8 CSV."""
    dest = Path(dest_file_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            df.to_csv(tmp_file, sep=sep, index=False)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
            tmp_path = Path(tmp_file.name)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    logger.info("Exported unified CSV atomically to %s (%d rows).", dest, len(df))
    return dest


def unify_dataset(
    raw_dir_path: str | os.PathLike[str] | Path = DATA_RAW_DIR,
    dest_file_path: str | os.PathLike[str] | Path = DATA_INTERIM_DIR / CONSOLIDATED_DATASET_NAME,
    *,
    pattern: str = _DEFAULT_FILE_PATTERN,
    sep: str = ";",
) -> Path:
    """Read all annual SSP-SP Excel spreadsheets in ``raw_dir_path`` and write one unified CSV."""
    excel_files = find_excel_files(raw_dir_path, pattern=pattern)
    if not excel_files:
        raise FileNotFoundError(
            f"No SSP-SP Excel files matching '{pattern}' found in {Path(raw_dir_path)}"
        )

    all_dfs: list[pd.DataFrame] = []
    expected_rows = 0

    for filepath in excel_files:
        dfs_file, num_rows_file = read_semestral_sheets(filepath)
        all_dfs.extend(dfs_file)
        expected_rows += num_rows_file

    df_unified = concat_and_validate(all_dfs, expected_rows)
    return save_csv(df_unified, dest_file_path, sep=sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unify SSP-SP Excel spreadsheets into a single CSV.")
    parser.add_argument(
        "--raw-dir-path",
        default=str(DATA_RAW_DIR),
        help="Directory containing annual SSP-SP .xlsx spreadsheets.",
    )
    parser.add_argument(
        "--dest-file-path",
        default=str(DATA_INTERIM_DIR / CONSOLIDATED_DATASET_NAME),
        help="Output CSV path (defaults to data/interim/SPDadosCriminais_Unificado.csv).",
    )
    args = parser.parse_args()
    unify_dataset(raw_dir_path=args.raw_dir_path, dest_file_path=args.dest_file_path)


if __name__ == "__main__":
    main()
