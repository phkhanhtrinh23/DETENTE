"""Random legal databases, and the small edits that turn one into another."""

from collections.abc import Callable, Hashable, Sequence
from typing import Any

import numpy as np

from detente.model import Column, Database, Schema, Table
from detente.model.database import Row

_ATTEMPTS = 1000

Edit = Callable[[Database, np.random.Generator], Database | None]


def generator(seed: Hashable) -> np.random.Generator:
    """A random generator for a seed of nested tuples of whole numbers."""
    flat: list[int] = []
    stack = [seed]
    while stack:
        item = stack.pop()
        if isinstance(item, tuple):
            stack.extend(item)
        else:
            flat.append(int(item))
    return np.random.default_rng(flat)


def random_database(schema: Schema, rows: int, seed: Hashable) -> Database:
    """A legal database whose values are drawn from the domains, with up to `rows` rows per table."""
    rng = generator(seed)
    for _ in range(_ATTEMPTS):
        content: dict[str, tuple[Row, ...]] = {}
        for table in schema.tables:
            size = int(rng.integers(0, rows + 1))
            drawn = (tuple(_draw(c, k, content, schema, rng) for c in table.columns) for k in range(size))
            content[table.name] = tuple(drawn)
        database = Database(schema, content)
        if database.legal():
            return database
    raise ValueError(f"no legal database in {_ATTEMPTS} draws; check the domains and constraints")


def _draw(column: Column, number: int, content: dict, schema: Schema, rng: np.random.Generator) -> Any:
    if column.references:
        target = schema.table(column.references)
        known = [row[target.key[0]] for row in content.get(target.name, ())]
        return known[rng.integers(len(known))] if known else None
    if column.role == "key":
        return _fresh_key(column, number)
    return _value(column, rng)


def _fresh_key(column: Column, number: int) -> Any:
    return f"new{number}" if _is_text(column) else number + 1


def _is_text(column: Column) -> bool:
    return column.type.upper().startswith(("VARCHAR", "TEXT", "CHAR", "STRING"))


def _value(column: Column, rng: np.random.Generator) -> Any:
    if not column.domain:
        raise ValueError(f"column {column.name!r} needs a domain")
    return column.domain[rng.integers(len(column.domain))]


def _columns(table: Table, role: str) -> list[int]:
    return [i for i, c in enumerate(table.columns) if c.role == role]


def _pick(database: Database, rng: np.random.Generator, role: str, rows: int) -> tuple | None:
    """A table, `rows` different rows of it, and a column of the given role."""
    tables = database.schema.tables
    fitting = [t for t in tables if len(database.rows[t.name]) >= rows and _columns(t, role)]
    if not fitting:
        return None
    table = fitting[rng.integers(len(fitting))]
    columns = _columns(table, role)
    chosen = rng.choice(len(database.rows[table.name]), rows, replace=False)
    return table, [int(k) for k in chosen], columns[rng.integers(len(columns))]


def _with_values(database: Database, table: Table, column: int, values: dict[int, Any]) -> Database:
    rows = list(database.rows[table.name])
    for k, value in values.items():
        rows[k] = rows[k][:column] + (value,) + rows[k][column + 1 :]
    return database.replace(table.name, rows)


def _round_like(value: float, column: Column) -> float | int:
    whole = all(float(v).is_integer() for v in column.domain if v is not None)
    return int(round(value)) if whole else round(value, 2)


def move_amount(database: Database, rng: np.random.Generator) -> Database | None:
    """Moves a part of an amount from one row to another, which keeps their sum."""
    picked = _pick(database, rng, "amount", 2)
    if picked is None:
        return None
    table, (a, b), column = picked
    rows = database.rows[table.name]
    if rows[a][column] is None or rows[b][column] is None:
        return None
    moved = _round_like(float(rows[a][column]) * rng.random(), table.columns[column])
    return _with_values(database, table, column, {a: rows[a][column] - moved, b: rows[b][column] + moved})


def exchange_values(database: Database, rng: np.random.Generator) -> Database | None:
    """Exchanges an attribute, such as the customer, between two rows."""
    picked = _pick(database, rng, "attribute", 2)
    if picked is None:
        return None
    table, (a, b), column = picked
    rows = database.rows[table.name]
    return _with_values(database, table, column, {a: rows[b][column], b: rows[a][column]})


def split_row(database: Database, rng: np.random.Generator) -> Database | None:
    """Splits a row into two that share its amounts and may differ in one attribute."""
    picked = _pick(database, rng, "amount", 1)
    if picked is None:
        return None
    table, (k,), _ = picked
    row, share = database.rows[table.name][k], rng.random()
    kept, new = list(row), list(row)
    for i in _columns(table, "amount"):
        if row[i] is not None:
            new[i] = _round_like(float(row[i]) * share, table.columns[i])
            kept[i] = row[i] - new[i]
    attributes = _columns(table, "attribute")
    if attributes:
        i = attributes[rng.integers(len(attributes))]
        new[i] = _draw(table.columns[i], 0, database.rows, database.schema, rng)
    rows = list(database.rows[table.name])
    rows[k] = tuple(kept)
    return database.replace(table.name, [*rows, _with_fresh_key(table, rows, new)])


def _with_fresh_key(table: Table, rows: Sequence[Row], new: list[Any]) -> Row:
    for i in table.key:
        column, taken = table.columns[i], {row[i] for row in rows}
        if column.references is None:
            number = len(rows) if _is_text(column) else max(taken, default=0)
            while _fresh_key(column, number) in taken:
                number += 1
            new[i] = _fresh_key(column, number)
    return tuple(new)


def redraw_value(database: Database, rng: np.random.Generator) -> Database | None:
    """Draws an amount or attribute of one row again."""
    picked = _pick(database, rng, "amount" if rng.random() < 0.5 else "attribute", 1)
    if picked is None:
        return None
    table, (k,), column = picked
    drawn = _draw(table.columns[column], 0, database.rows, database.schema, rng)
    return _with_values(database, table, column, {k: drawn})


def add_row(database: Database, rng: np.random.Generator) -> Database | None:
    """Adds a row with values from the domains."""
    tables = database.schema.tables
    table = tables[rng.integers(len(tables))]
    rows = database.rows[table.name]
    new = [_draw(c, 0, database.rows, database.schema, rng) for c in table.columns]
    return database.replace(table.name, [*rows, _with_fresh_key(table, rows, new)])


def remove_row(database: Database, rng: np.random.Generator) -> Database | None:
    """Removes a row."""
    fitting = [t for t in database.schema.tables if database.rows[t.name]]
    if not fitting:
        return None
    table = fitting[rng.integers(len(fitting))]
    rows = list(database.rows[table.name])
    del rows[rng.integers(len(rows))]
    return database.replace(table.name, rows)


EDITS: tuple[Edit, ...] = (move_amount, exchange_values, split_row, redraw_value, add_row, remove_row)


def invent_values(first: Database, second: Database, rng: np.random.Generator) -> tuple[Database, Database] | None:
    """Replaces all values of two databases by values from the domains, equal ones by equal ones.

    Returns none if a domain is too small. The result may no longer be a pair and has to be
    checked again.
    """
    schema = first.schema
    renamed: dict[tuple[str, int], dict[Any, Any]] = {}
    for table in schema.tables:
        for i, column in enumerate(table.columns):
            old = sorted(
                {row[i] for d in (first, second) for row in d.rows[table.name] if row[i] is not None}, key=repr
            )
            if column.references:
                target = schema.table(column.references)
                renamed[table.name, i] = renamed[target.name, target.key[0]]
            elif column.role == "key":
                renamed[table.name, i] = {value: _fresh_key(column, k) for k, value in enumerate(old)}
            elif len(column.domain) < len(old):
                return None
            else:
                drawn = rng.permutation(len(column.domain))[: len(old)]
                renamed[table.name, i] = {value: column.domain[k] for value, k in zip(old, drawn, strict=True)}

    def rename(database: Database) -> Database:
        content = {}
        for table in schema.tables:
            maps = [renamed[table.name, i] for i in range(len(table.columns))]
            content[table.name] = [
                tuple(None if v is None else m[v] for v, m in zip(row, maps, strict=True))
                for row in database.rows[table.name]
            ]
        return Database(schema, content)

    return rename(first), rename(second)
