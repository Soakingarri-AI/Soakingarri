"""
Database access for SoakinGarri, using SQLAlchemy with the psycopg (v3) driver.

Connection string (environment variable):
    SOAKINGARRI_DATABASE_URL
    default: postgresql+psycopg://postgres@localhost:5432/soakingarri

Queries use named parameters (``:name``) and return plain dictionaries, so
callers never depend on the driver.

Example:
    >>> import db
    >>> db.execute("INSERT INTO app_config (key, value) VALUES (:k, :v) ON CONFLICT (key) DO NOTHING",
    ...            {"k": "feed_mode", "v": "newest"})  # doctest: +SKIP
    >>> db.fetch_one("SELECT value FROM app_config WHERE key = :k", {"k": "feed_mode"})  # doctest: +SKIP
    {'value': 'newest'}
"""

import os
from typing import Any, Dict, List, Optional, Union

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

def _database_url() -> Union[str, URL]:
    """
    Work out the database connection from environment variables.

    If ``DB_HOST`` is set, the connection is built from separate settings:
    ``DB_HOST``, ``DB_PORT`` (default 5432), ``DB_NAME`` (default soakingarri),
    ``DB_USER`` and ``DB_PASSWORD``. Building it this way means the password
    never has to be typed into a connection string, so special characters are safe.
    Otherwise ``SOAKINGARRI_DATABASE_URL`` is used, with a local default.

    Returns:
        A SQLAlchemy ``URL`` object or a connection string.

    Example:
        >>> import os; os.environ["DB_HOST"] = "db.example.com"; os.environ["DB_PASSWORD"] = "p@ss:w/rd"
        >>> _database_url().render_as_string(hide_password=True)
        'postgresql+psycopg://postgres:***@db.example.com:5432/soakingarri?sslmode=require'
        >>> del os.environ["DB_HOST"]; del os.environ["DB_PASSWORD"]
    """
    host = os.getenv("DB_HOST", "").strip()
    if host:
        return URL.create(
            "postgresql+psycopg",
            username=os.getenv("DB_USER", "postgres"),
            password=os.getenv("DB_PASSWORD", "") or None,
            host=host,
            port=int(os.getenv("DB_PORT", "5432")),
            database=os.getenv("DB_NAME", "soakingarri"),
            query={"sslmode": "require"},
        )
    return os.getenv(
        "SOAKINGARRI_DATABASE_URL",
        "postgresql+psycopg://postgres@localhost:5432/soakingarri",
    )

_engine: Optional[Engine] = None


def get_engine() -> Engine:
    """
    Return the shared SQLAlchemy engine, creating it on first use.

    The engine keeps a connection pool, and ``pool_pre_ping`` checks each
    connection before use, so a restarted server doesn't break the app.

    Returns:
        The SQLAlchemy ``Engine`` for ``DATABASE_URL``.

    Example:
        >>> engine = get_engine()  # doctest: +SKIP
        >>> engine.dialect.name  # doctest: +SKIP
        'postgresql'
        >>> get_engine() is get_engine()  # doctest: +SKIP
        True
    """
    global _engine
    if _engine is None:
        _engine = create_engine(_database_url(), pool_pre_ping=True)
    return _engine


def execute(sql: str, params: Optional[Dict[str, Any]] = None) -> None:
    """
    Run a statement that changes data (INSERT, UPDATE, CREATE) and commit it.

    Args:
        sql: SQL text with ``:name`` placeholders.
        params: Values for the placeholders. ``None`` means no parameters.

    Raises:
        sqlalchemy.exc.SQLAlchemyError: If the database rejects the statement.

    Example:
        >>> execute("CREATE TABLE IF NOT EXISTS demo (id INT PRIMARY KEY)")  # doctest: +SKIP
        >>> execute("INSERT INTO demo (id) VALUES (:id)", {"id": 1})  # doctest: +SKIP
    """
    with get_engine().begin() as conn:
        conn.execute(text(sql), params or {})


def execute_rowcount(sql: str, params: Optional[Dict[str, Any]] = None) -> int:
    """
    Run a data-changing statement and return how many rows it touched.

    Args:
        sql: SQL text with ``:name`` placeholders.
        params: Values for the placeholders.

    Returns:
        The number of rows inserted, updated or deleted.

    Example:
        >>> execute_rowcount("INSERT INTO demo (id) VALUES (:id) ON CONFLICT DO NOTHING",
        ...                  {"id": 2})  # doctest: +SKIP
        1
        >>> execute_rowcount("INSERT INTO demo (id) VALUES (:id) ON CONFLICT DO NOTHING",
        ...                  {"id": 2})  # doctest: +SKIP
        0
    """
    with get_engine().begin() as conn:
        return conn.execute(text(sql), params or {}).rowcount


def fetch_all(sql: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """
    Run a SELECT and return every row as a dictionary.

    Args:
        sql: SQL text with ``:name`` placeholders.
        params: Values for the placeholders.

    Returns:
        A list of rows, each a dictionary keyed by column name. Empty if nothing matches.

    Example:
        >>> fetch_all("SELECT id, status FROM memes ORDER BY created_at DESC LIMIT 2")  # doctest: +SKIP
        [{'id': '3f9c...', 'status': 'done'}, {'id': '9ab1...', 'status': 'queued'}]
        >>> fetch_all("SELECT id FROM memes WHERE status = :s", {"s": "failed"})  # doctest: +SKIP
        []
    """
    with get_engine().connect() as conn:
        return [dict(row._mapping) for row in conn.execute(text(sql), params or {})]


def fetch_one(sql: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """
    Run a SELECT and return the first row as a dictionary, or ``None``.

    Args:
        sql: SQL text with ``:name`` placeholders.
        params: Values for the placeholders.

    Returns:
        The first matching row as a dictionary, or ``None`` if there is no match.

    Example:
        >>> fetch_one("SELECT value FROM app_config WHERE key = :k", {"k": "feed_mode"})  # doctest: +SKIP
        {'value': 'newest'}
        >>> fetch_one("SELECT value FROM app_config WHERE key = :k", {"k": "missing"})  # doctest: +SKIP
        None
    """
    rows = fetch_all(sql, params)
    return rows[0] if rows else None
