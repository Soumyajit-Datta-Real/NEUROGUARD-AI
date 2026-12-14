"""SQLAlchemy engine and session helpers.

SQLite is the default for local development. Set
``NEUROGUARD_DATABASE_URL`` to a PostgreSQL URL for a server database.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    """Declarative base for all NEUROGUARD tables."""


def _connect_args() -> dict[str, Any]:
    if settings.database_url.startswith("sqlite"):
        return {"check_same_thread": False}
    return {}


def _database_url() -> str:
    """Make a relative SQLite file path independent of the working directory."""
    url = settings.database_url
    if url.startswith("sqlite:///"):
        raw = url.removeprefix("sqlite:///")
        path = Path(raw)
        if not path.is_absolute():
            path = settings.resolve(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path.as_posix()}"
    return url


engine = create_engine(
    _database_url(),
    echo=False,
    future=True,
    pool_pre_ping=True,
    connect_args=_connect_args(),
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency that yields a session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session for background work."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """Create tables that do not exist yet (pre-Alembic bootstrap)."""
    settings.ensure_directories()
    from app.db import models  # noqa: F401  (import registers the tables)

    Base.metadata.create_all(bind=engine)


def database_health() -> dict[str, Any]:
    """Return a real connectivity result, never an assumed one."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {"status": "ok", "dialect": engine.dialect.name}
    except Exception as exc:  # pragma: no cover - depends on local setup
        return {"status": "unavailable", "dialect": engine.dialect.name, "detail": str(exc)}
