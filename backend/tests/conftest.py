"""Test configuration.

Storage, database and the upload limit are redirected to a temporary folder
before the app is imported, so tests never touch the development data.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="neuroguard-tests-"))

os.environ.update(
    {
        "NEUROGUARD_DATA_DIR": str(_TMP / "data"),
        "NEUROGUARD_UPLOAD_DIR": str(_TMP / "data" / "uploads"),
        "NEUROGUARD_MODEL_DIR": str(_TMP / "models"),
        "NEUROGUARD_REPORT_DIR": str(_TMP / "reports"),
        "NEUROGUARD_DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",
        "NEUROGUARD_MAX_UPLOAD_MB": "1",
    }
)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def upload_root() -> Path:
    return _TMP / "data" / "uploads"


@pytest.fixture()
def client() -> Iterator[TestClient]:
    """Fresh app per test, with an empty recording table and upload folder."""
    import app.db.session as db_session

    db_session.Base.metadata.drop_all(bind=db_session.engine)
    db_session.Base.metadata.create_all(bind=db_session.engine)
    shutil.rmtree(_TMP / "data" / "uploads", ignore_errors=True)
    (_TMP / "data" / "uploads").mkdir(parents=True, exist_ok=True)

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session", autouse=True)
def _cleanup() -> Iterator[None]:
    yield
    shutil.rmtree(_TMP, ignore_errors=True)
