"""Apply sql/*.sql in order, once each."""

from __future__ import annotations

from pathlib import Path

from energy_forecasting.config import ROOT_DIR

SQL_DIR = ROOT_DIR / "sql"


def split_sql(script: str) -> list[str]:
    """Split a script on semicolons.

    Semicolons inside ``--`` comments, ``/* */`` comments, single quotes, and
    ``$$`` bodies stay attached to the statement.
    """
    statements: list[str] = []
    current: list[str] = []
    index = 0
    length = len(script)
    in_dollar = False
    in_line = False
    in_block = False
    in_quote = False

    def _push() -> None:
        statement = "".join(current).strip()
        current.clear()
        if _has_sql(statement):
            statements.append(statement)

    while index < length:
        if in_line:
            current.append(script[index])
            if script[index] == "\n":
                in_line = False
            index += 1
            continue
        if in_block:
            if script.startswith("*/", index):
                current.append("*/")
                index += 2
                in_block = False
            else:
                current.append(script[index])
                index += 1
            continue
        if in_quote:
            current.append(script[index])
            if script[index] == "'":
                if index + 1 < length and script[index + 1] == "'":
                    current.append("'")
                    index += 2
                    continue
                in_quote = False
            index += 1
            continue
        if in_dollar:
            if script.startswith("$$", index):
                current.append("$$")
                index += 2
                in_dollar = False
            else:
                current.append(script[index])
                index += 1
            continue
        if script.startswith("--", index):
            current.append("--")
            index += 2
            in_line = True
            continue
        if script.startswith("/*", index):
            current.append("/*")
            index += 2
            in_block = True
            continue
        if script.startswith("$$", index):
            current.append("$$")
            index += 2
            in_dollar = True
            continue
        if script[index] == "'":
            current.append("'")
            index += 1
            in_quote = True
            continue
        if script[index] == ";":
            _push()
            index += 1
            continue
        current.append(script[index])
        index += 1
    _push()
    return statements


def _has_sql(statement: str) -> bool:
    """False when the text is empty or only comments."""
    index = 0
    length = len(statement)
    while index < length:
        if statement.startswith("--", index):
            newline = statement.find("\n", index)
            index = length if newline < 0 else newline + 1
            continue
        if statement.startswith("/*", index):
            end = statement.find("*/", index + 2)
            index = length if end < 0 else end + 2
            continue
        if not statement[index].isspace():
            return True
        index += 1
    return False


def list_migrations(sql_dir: Path | None = None) -> list[Path]:
    """Return top-level SQL files in lexical order. Queries live in a subdirectory."""
    directory = sql_dir or SQL_DIR
    return sorted(path for path in directory.glob("*.sql") if path.is_file())


def apply_migrations(engine, *, sql_dir: Path | None = None) -> list[str]:
    """Apply unapplied migrations. Returns the filenames applied on this call."""
    from sqlalchemy import text

    applied: list[str] = []
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
        )
        seen = {
            row[0]
            for row in conn.execute(text("SELECT filename FROM schema_migrations")).fetchall()
        }
        for path in list_migrations(sql_dir):
            if path.name in seen:
                continue
            for statement in split_sql(path.read_text(encoding="utf-8")):
                conn.execute(text(statement))
            conn.execute(
                text("INSERT INTO schema_migrations (filename) VALUES (:name)"),
                {"name": path.name},
            )
            applied.append(path.name)
    return applied
