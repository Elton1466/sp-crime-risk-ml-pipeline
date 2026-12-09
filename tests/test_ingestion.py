"""Unit tests for config .env loading, TLS-verified downloads, atomic writes, and Excel unification."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import HTTPError

from modules.config import (
    CONSOLIDATED_DATASET_NAME,
    DATA_INTERIM_DIR,
    DATA_RAW_DIR,
    _resolve_base_dir,
    load_dotenv_file,
)
from modules.core.dataset_file import DatasetFile
from modules.data.make_dataset import download_dataset, make_dataset, unify_dataset


def test_load_dotenv_file_respects_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Comment line\n"
        "SP_TEST_VAR_A=hello\n"
        "SP_TEST_VAR_B='quoted value'\n"
        "INVALID_LINE_NO_EQUALS\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SP_TEST_VAR_A", "already_set")
    monkeypatch.delenv("SP_TEST_VAR_B", raising=False)

    loaded = load_dotenv_file(env_file, override=False)
    assert loaded == {"SP_TEST_VAR_A": "hello", "SP_TEST_VAR_B": "quoted value"}
    assert os.environ["SP_TEST_VAR_A"] == "already_set"
    assert os.environ["SP_TEST_VAR_B"] == "quoted value"

    load_dotenv_file(env_file, override=True)
    assert os.environ["SP_TEST_VAR_A"] == "hello"


def test_dataset_file_enforces_tls_verify_true_and_atomic_save(tmp_path: Path) -> None:
    mock_resp = MagicMock()
    mock_resp.content = b"excel-binary-payload"
    mock_resp.raise_for_status.return_value = None

    nested_dir = tmp_path / "nested" / "raw"
    df_obj = DatasetFile("SPDadosCriminais_2024.xlsx", nested_dir)

    with patch("modules.core.dataset_file.requests.get", return_value=mock_resp) as mock_get:
        data = df_obj.download_dataset("https://example.gov.br/data")
        assert data == b"excel-binary-payload"
        _, kwargs = mock_get.call_args
        assert kwargs["verify"] is True
        assert kwargs["timeout"] == 30.0

    saved_path = df_obj.save_dataset()
    assert saved_path.exists()
    assert saved_path.read_bytes() == b"excel-binary-payload"


def test_dataset_file_save_without_download_raises(tmp_path: Path) -> None:
    df_obj = DatasetFile("SPDadosCriminais_2024.xlsx", tmp_path)
    with pytest.raises(ValueError, match="has not been downloaded"):
        df_obj.save_dataset()


def test_dataset_file_404_does_not_retry(tmp_path: Path) -> None:
    response = MagicMock()
    response.status_code = 404
    err = HTTPError("404 Not Found", response=response)
    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = err

    df_obj = DatasetFile("SPDadosCriminais_2099.xlsx", tmp_path)
    with patch("modules.core.dataset_file.requests.get", return_value=mock_resp) as mock_get:
        with pytest.raises(HTTPError):
            df_obj.download_dataset("https://example.gov.br/data")
        assert mock_get.call_count == 1


def test_download_dataset_handles_string_final_year_and_concurrency(tmp_path: Path) -> None:
    mock_resp = MagicMock()
    mock_resp.content = b"xlsx-bytes"
    mock_resp.raise_for_status.return_value = None

    # Regression test: final_year passed as str must be cast before comparing with initial_year
    with patch("modules.core.dataset_file.requests.get", return_value=mock_resp):
        saved = download_dataset.download_dataset(
            dest_dir_path=tmp_path,
            initial_year="2022",
            final_year="2023",
            max_workers=2,
        )
    assert len(saved) == 2
    assert (tmp_path / "SPDadosCriminais_2022.xlsx").exists()
    assert (tmp_path / "SPDadosCriminais_2023.xlsx").exists()

    with pytest.raises(ValueError, match="Initial dataset year"):
        download_dataset.download_dataset(
            dest_dir_path=tmp_path,
            initial_year=2025,
            final_year="2023",
        )


def test_download_dataset_handles_network_error_gracefully(tmp_path: Path) -> None:
    with patch(
        "modules.core.dataset_file.requests.get",
        side_effect=RequestsConnectionError("offline"),
    ):
        saved = download_dataset.download_dataset(
            dest_dir_path=tmp_path,
            initial_year=2022,
            final_year=2022,
        )
    assert saved == []


def test_unify_dataset_reads_multi_sheet_excel_and_validates_rows(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    xlsx_path = raw_dir / "SPDadosCriminais_2023.xlsx"

    df_s1 = pd.DataFrame({"NUM_BO": ["BO1", "BO2"], "RUBRICA": ["Furto", "Roubo"]})
    df_s2 = pd.DataFrame({"NUM_BO": ["BO3"], "RUBRICA": ["Furto"]})
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_s1.to_excel(writer, sheet_name="JAN-JUN", index=False)
        df_s2.to_excel(writer, sheet_name="JUL-DEZ", index=False)

    out_csv = tmp_path / "interim" / CONSOLIDATED_DATASET_NAME
    result_path = unify_dataset.unify_dataset(raw_dir_path=raw_dir, dest_file_path=out_csv)

    assert result_path == out_csv
    df_loaded = pd.read_csv(out_csv, sep=";")
    assert len(df_loaded) == 3
    assert set(df_loaded["ano_referencia"]) == {2023}

    with pytest.raises(ValueError, match="Row count mismatch"):
        unify_dataset.concat_and_validate([df_s1], expected_rows=99)

    with pytest.raises(ValueError, match="No dataframes provided"):
        unify_dataset.concat_and_validate([], expected_rows=0)


def test_resolve_base_dir_supports_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SP_CRIME_BASE_DIR", str(tmp_path))
    assert _resolve_base_dir() == tmp_path.resolve()


def test_make_dataset_defaults_align_with_config() -> None:
    import inspect

    sig = inspect.signature(make_dataset)
    assert sig.parameters["raw_data_path"].default == DATA_RAW_DIR
    assert sig.parameters["interim_data_path"].default == DATA_INTERIM_DIR
    assert sig.parameters["dataset_filename"].default == CONSOLIDATED_DATASET_NAME
