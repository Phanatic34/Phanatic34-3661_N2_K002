"""SQLAlchemy engine from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_engine() -> Engine:
    """
    Build a MySQL engine using MYSQL_* variables from .env (or the process environment).
    MYSQL_DATABASE defaults to bda2026.
    """
    load_dotenv(_PROJECT_ROOT / ".env")

    host = os.getenv("MYSQL_HOST", "127.0.0.1")
    port = os.getenv("MYSQL_PORT", "3306")
    user = os.getenv("MYSQL_USER")
    password = os.getenv("MYSQL_PASSWORD", "")
    database = os.getenv("MYSQL_DATABASE", "bda2026")

    if not user:
        raise ValueError(
            "MYSQL_USER is not set. Copy .env.example to .env and configure MySQL credentials."
        )

    user_q = quote_plus(user)
    password_q = quote_plus(password)
    database_q = quote_plus(database)

    url = (
        f"mysql+pymysql://{user_q}:{password_q}@{host}:{port}/{database_q}?charset=utf8mb4"
    )
    return create_engine(url, pool_pre_ping=True)
