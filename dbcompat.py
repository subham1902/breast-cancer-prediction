"""
Database connection helper: SQLite locally, PostgreSQL when DATABASE_URL (or POSTGRES_URL) is set.

The data-access code is written once in SQLite-flavoured SQL with "?" placeholders. When a Postgres URL is
configured (for example a Neon database on Vercel), statements are translated on the fly and run through
psycopg, so the same code persists data on a hosted server instead of a local file.
"""
import decimal
import os
import re
import sqlite3
import threading

try:  # psycopg is only needed when a Postgres URL is configured
    import psycopg
except ImportError:  # pragma: no cover - local SQLite use only
    psycopg = None


def database_url():
    """The Postgres URL from the environment, or None to use SQLite."""
    for key in ("DATABASE_URL", "POSTGRES_URL"):
        url = os.environ.get(key, "").strip()
        if url.startswith(("postgres://", "postgresql://")):
            return url
    return None


class Row(dict):
    """A dict row that also allows positional access, like sqlite3.Row."""

    def __getitem__(self, key):
        if isinstance(key, int):
            return list(self.values())[key]
        return dict.__getitem__(self, key)


_SUBS = [
    (re.compile(r"INTEGER PRIMARY KEY AUTOINCREMENT", re.I), "SERIAL PRIMARY KEY"),
    (re.compile(r"\bREAL\b"), "DOUBLE PRECISION"),
    (re.compile(r"\bBLOB\b"), "BYTEA"),
    (re.compile(r"\(datetime\('now',\s*'localtime'\)\)", re.I),
     "(to_char(now() AT TIME ZONE 'Asia/Kolkata', 'YYYY-MM-DD HH24:MI:SS'))"),
    (re.compile(r"datetime\('now',\s*'localtime'\)", re.I),
     "to_char(now() AT TIME ZONE 'Asia/Kolkata', 'YYYY-MM-DD HH24:MI:SS')"),
    (re.compile(r"GROUP_CONCAT\(DISTINCT ([^()]+)\)", re.I), r"string_agg(DISTINCT \1, ',')"),
    (re.compile(r"GROUP_CONCAT\(([^()]+)\)", re.I), r"string_agg(\1, ',')"),
    (re.compile(r"substr\(", re.I), "substring("),
]


def to_pg(sql):
    for pattern, repl in _SUBS:
        sql = pattern.sub(repl, sql)
    return sql.replace("%", "%%").replace("?", "%s")


def _plain(v):
    if isinstance(v, decimal.Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, memoryview):
        return bytes(v)
    return v


def _row_factory(cursor):
    names = [c.name for c in cursor.description] if cursor.description else []
    return lambda values: Row(zip(names, (_plain(v) for v in values)))


class _PgCursor:
    def __init__(self, cur, first=None):
        self._cur, self._first = cur, first
        self.lastrowid = first[0] if first else None

    def fetchone(self):
        if self._first is not None:
            row, self._first = self._first, None
            return row
        return self._cur.fetchone() if self._cur.description else None

    def fetchall(self):
        rest = self._cur.fetchall() if self._cur.description else []
        return ([self._first] if self._first is not None else []) + rest

    def __iter__(self):
        return iter(self.fetchall())


class PgConnection:
    """Mimics the parts of sqlite3.Connection the app uses."""

    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, args=()):
        q = to_pg(sql)
        insert = sql.lstrip().upper().startswith("INSERT")
        if insert and "RETURNING" not in q.upper():
            q += " RETURNING *"
        cur = self.conn.cursor(row_factory=_row_factory)
        cur.execute(q, tuple(args))
        return _PgCursor(cur, cur.fetchone() if insert else None)

    def executemany(self, sql, rows):
        rows = list(rows)
        if rows:
            with self.conn.cursor() as cur:
                cur.executemany(to_pg(sql), rows)

    def executescript(self, script):
        for stmt in script.split(";"):
            if stmt.strip():
                self.conn.execute(to_pg(stmt).replace("%%", "%"))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type:
            self.conn.rollback()
        else:
            self.conn.commit()


_local = threading.local()


def pg_connect(url):
    """One reusable connection per thread; reconnects if the server dropped it (e.g. Neon auto-suspend)."""
    if psycopg is None:
        raise RuntimeError("DATABASE_URL is set but psycopg is not installed: pip install 'psycopg[binary]'")
    conn = getattr(_local, "conn", None)
    if conn is not None and not conn.closed:
        try:
            conn.execute("SELECT 1")
            conn.rollback()
            return PgConnection(conn)
        except psycopg.Error:
            try:
                conn.close()
            except psycopg.Error:
                pass
    conn = psycopg.connect(url, prepare_threshold=None, connect_timeout=10)
    _local.conn = conn
    return PgConnection(conn)


def sqlite_connect(path):
    conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


class BaseDatabase:
    """Shared connect() logic for both back ends."""

    def __init__(self, path, url=None):
        self.path, self.url = path, url

    @property
    def is_pg(self):
        return bool(self.url)

    def connect(self):
        return pg_connect(self.url) if self.url else sqlite_connect(self.path)

    def run_schema(self, c, schema):
        if self.is_pg:
            c.execute("SELECT pg_advisory_xact_lock(724001)")  # avoid races when several instances start together
        c.executescript(schema)

    def columns(self, c, table):
        if self.is_pg:
            return {r["column_name"] for r in c.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = ?", (table,)).fetchall()}
        return {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}

    def add_columns(self, c, table, cols):
        """Add columns missing from databases created by older versions of the app."""
        have = self.columns(c, table)
        for col, ddl in cols:
            if col not in have:
                ddl = to_pg(ddl).replace("%%", "%") if self.is_pg else ddl
                c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
