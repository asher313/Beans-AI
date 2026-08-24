"""Engine and session management.

One habit from Ch. 11: never hold a database transaction open across a slow
LLM call — sessions here are short-lived units of work, opened around reads
and writes, never around the agent loop.
"""
from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ..config import settings

_engine = None
_SessionLocal = None


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        # pool_pre_ping guards against stale connections; keep pools modest and
        # add a pooler (pgbouncer) before scaling out (Ch. 11).
        _engine = create_engine(settings.sqlalchemy_url, pool_pre_ping=True, pool_size=5, max_overflow=5)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


@contextmanager
def db_session() -> Session:
    get_engine()
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
