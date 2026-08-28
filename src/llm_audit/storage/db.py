from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from .models import Base

_ENGINE_CACHE: dict[str, object] = {}


def get_engine(database_url: str = "sqlite:///audit.db"):
    if database_url not in _ENGINE_CACHE:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        _ENGINE_CACHE[database_url] = create_engine(database_url, connect_args=connect_args)
    return _ENGINE_CACHE[database_url]


def init_db(database_url: str = "sqlite:///audit.db"):
    engine = get_engine(database_url)
    Base.metadata.create_all(engine)
    return engine


@contextmanager
def get_session(database_url: str = "sqlite:///audit.db") -> Session:
    engine = init_db(database_url)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
