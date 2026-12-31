"""Legal databases, and the answers of definitions and recipes on them."""

import functools
import itertools
import struct
import weakref
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal

import duckdb

Row = tuple[Any, ...]
Role = Literal["key", "attribute", "amount"]

_BATCH = 500  # rows per INSERT
_AS_TEXT = {"TIMESTAMP_NS", "TIME_NS", "TIME WITH TIME ZONE", "INTERVAL"}
_CHECK_INFINITY = {"DATE", "TIMESTAMP", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP WITH TIME ZONE"}


@dataclass(frozen=True)
class Column:
    """A column with the values that a legal database may hold in it.

    `domain` lists example values; amounts may take any value between the least and the
    largest one. `references` names the table whose key the column refers to.
    """

    name: str
    type: str
    role: Role
    domain: tuple[Any, ...] = ()
    references: str | None = None


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]

    def index(self, column: str) -> int:
        return next(i for i, c in enumerate(self.columns) if c.name == column)

    @property
    def key(self) -> tuple[int, ...]:
        return tuple(i for i, c in enumerate(self.columns) if c.role == "key")


@dataclass(frozen=True)
class Constraint:
    """A business rule, given as a query over the base tables that returns the violations."""

    name: str
    violations: str


@dataclass(frozen=True)
class Schema:
    """The base tables, in an order in which references point backwards, and their rules."""

    tables: tuple[Table, ...]
    constraints: tuple[Constraint, ...] = ()

    def table(self, name: str) -> Table:
        return next(t for t in self.tables if t.name == name)


@dataclass(frozen=True, eq=False)
class Relation:
    """The result of a query. Two relations are equal if they hold the same rows, in any order."""

    columns: tuple[str, ...]
    rows: tuple[Row, ...]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Relation):
            return NotImplemented
        return self.columns == other.columns and self._counts == other._counts

    def __hash__(self) -> int:
        return hash((self.columns, frozenset(self._counts.items())))

    @functools.cached_property
    def _counts(self) -> Counter:
        return Counter(tuple(observation_key(v) for v in row) for row in self.rows)


def observation_key(value: Any) -> Any:
    """A hashable key that preserves order within a value, including map entries."""
    if isinstance(value, float):
        # SQL can distinguish signed zeros even though Python compares them equal.
        return (float, struct.pack(">d", value))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(observation_key(item) for item in value))
    if isinstance(value, dict):
        return (dict, tuple((observation_key(k), observation_key(v)) for k, v in value.items()))
    return value


Program = str | Callable[[Mapping[str, Relation]], Relation]


class QueryError(ValueError):
    """A query that the database cannot run."""


@functools.cache
def _instance() -> duckdb.DuckDBPyConnection:
    # Small databases are schemas of one instance, since opening an instance per database is slow.
    return duckdb.connect(config={"enable_external_access": "false", "threads": 1})


_numbers = itertools.count()


def _clean(value: Any) -> Any:
    return Fraction(value) if isinstance(value, Decimal) else value


def _nested_type(dtype):
    """Preserve temporal leaves before Python builds containers or merges equal map keys."""
    if str(dtype) in _AS_TEXT or str(dtype) in _CHECK_INFINITY:
        return duckdb.sqltype("VARCHAR")
    if dtype.id not in {"list", "array", "map", "struct", "tuple"}:
        return dtype
    children = dtype.children
    if dtype.id == "array":
        return duckdb.array_type(_nested_type(children[0][1]), children[1][1])
    types = [_nested_type(child) for _, child in children]
    if types == [child for _, child in children]:
        return dtype
    if dtype.id == "list":
        return duckdb.list_type(types[0])
    if dtype.id == "map":
        return duckdb.map_type(*types)
    if dtype.id == "tuple":
        return duckdb.sqltype(f"TUPLE({', '.join(map(str, types))})")
    if not children[0][0]:  # unnamed ROW fields on older DuckDB versions
        return duckdb.struct_type(types)
    return duckdb.struct_type({name: t for (name, _), t in zip(children, types, strict=True)})


def _fetch_rows(result: duckdb.DuckDBPyRelation) -> list[Row]:
    """Preserve temporal distinctions before DuckDB converts values to Python."""
    types = result.types
    # Top-level dates retain native Python types with separate infinity markers.
    targets = [t if str(t) in _CHECK_INFINITY else _nested_type(t) for t in types]
    if targets == types and not any(str(t) in _CHECK_INFINITY for t in types):
        return result.fetchall()

    result = result.project("*")  # disambiguate duplicate output labels
    projection = []
    markers = {}
    for i, (name, kind, target) in enumerate(zip(result.columns, types, targets, strict=True)):
        column = '"' + name.replace('"', '""') + '"'
        # Python truncates nanoseconds, folds interval months into days and
        # compares offset-aware times by UTC. SQL can observe each local hour and offset.
        projection.append(f"CAST({column} AS {target})" if kind != target else column)
        if str(kind) in _CHECK_INFINITY:
            # Python maps +/-infinity onto finite datetime extrema. Keep the
            # SQL spelling only for infinities, leaving finite values and NULLs intact.
            markers[i] = f"CASE WHEN isinf({column}) THEN CAST({column} AS VARCHAR) END"

    rows = result.project(", ".join([*projection, *markers.values()])).fetchall()
    if not markers:
        return rows
    width = len(types)
    restored = []
    for row in rows:
        values = list(row[:width])
        for i, marker in zip(markers, row[width:], strict=True):
            if marker is not None:
                values[i] = marker
        restored.append(tuple(values))
    return restored


def _drop(cursor: duckdb.DuckDBPyConnection, names: Sequence[str]) -> None:
    for name in names:
        cursor.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")
    cursor.close()


class Database:
    """One database over a schema. The rows are fixed; definitions are computed on first use."""

    def __init__(self, schema: Schema, rows: Mapping[str, Sequence[Row]]):
        self.schema = schema
        self.rows = {t.name: tuple(map(tuple, rows.get(t.name, ()))) for t in schema.tables}
        number = next(_numbers)
        self._base, self._offered = f"base{number}", f"offered{number}"
        self._cursor: duckdb.DuckDBPyConnection | None = None
        self._current = ""
        self._relations: dict[str, Relation] = {}
        self._tables: dict[str, str] = {}

    def replace(self, table: str, rows: Sequence[Row]) -> "Database":
        """A copy in which one table holds other rows."""
        return Database(self.schema, {**self.rows, table: rows})

    def legal(self) -> bool:
        """Whether keys are unique, amounts in range, references known, and no constraint is violated."""
        for table in self.schema.tables:
            keys = [tuple(row[i] for i in table.key) for row in self.rows[table.name]]
            if table.key and (len(set(keys)) < len(keys) or any(None in key for key in keys)):
                return False
            for i, column in enumerate(table.columns):
                if column.role == "amount" and column.domain:
                    least, largest = min(column.domain), max(column.domain)
                    if any(row[i] is not None and not least <= row[i] <= largest for row in self.rows[table.name]):
                        return False
                if column.references is None:
                    continue
                target = self.schema.table(column.references)
                known = {row[target.key[0]] for row in self.rows[target.name]}
                if any(row[i] is not None and row[i] not in known for row in self.rows[table.name]):
                    return False
        return not any(self.query(c.violations).rows for c in self.schema.constraints)

    def query(self, sql: str) -> Relation:
        """The result of a query over the base tables."""
        if sql not in self._relations:
            self._relations[sql] = self._execute(self._base, sql)
        return self._relations[sql]

    def answer(self, sql: str) -> Relation | None:
        """The same for a definition, or none if it fails on this database, e.g., at a cast."""
        try:
            return self.query(sql)
        except QueryError:
            return None

    def run(self, program: Program, definitions: Mapping[str, str], extra: Mapping[str, Relation]) -> Relation:
        """The result of a program that sees only the given definitions (name to SQL).

        `extra` holds constant relations that the program may read as well.
        """
        if callable(program):
            # Python programs must also see only the multiset, never the source order.
            visible = {}
            for name, sql in definitions.items():
                relation = self.query(sql)
                visible[name] = Relation(relation.columns, tuple(sorted(deepcopy(relation.rows), key=repr)))
            return _call(program, visible | dict(extra))

        # Direct Recipe instances bypass recipe_from_sql at proposal time.
        from detente.model.definitions import recipe_from_sql

        try:
            recipe_from_sql("", program, definitions.keys() | extra.keys())
        except ValueError as error:
            raise QueryError(str(error)) from error
        for name in self._tables.keys() - definitions.keys() - extra.keys():
            self._open().execute(f'DROP TABLE {self._offered}."{name}"')
            del self._tables[name]
        for name, sql in definitions.items():
            self._materialize(name, sql, self.query(sql))
        for name, relation in extra.items():
            self._materialize(name, repr(relation), relation)
        self._open().execute(f"CREATE SCHEMA IF NOT EXISTS {self._offered}")  # the program may read nothing
        return self._execute(self._offered, program)

    def _materialize(self, name: str, source: str, relation: Relation) -> None:
        if self._tables.get(name) == source:
            return
        cursor = self._open()
        cursor.execute(f"CREATE SCHEMA IF NOT EXISTS {self._offered}")
        target = f'{self._offered}."{name}"'
        if source in self._relations:
            self._use(self._base)
            # A definition denotes a bag. Break SQL sort ties such as +/-0 by
            # representation so rowid and tied window keys cannot reveal source order.
            source_sql = source.rstrip().removesuffix(";")
            cursor.execute(
                f"CREATE OR REPLACE TABLE {target} AS SELECT * FROM ({source_sql}\n) AS observed "
                "ORDER BY COLUMNS(*), CAST(COLUMNS(*) AS VARCHAR)"
            )
        else:
            columns = ", ".join(f'"{c}" {_type(relation, i)}' for i, c in enumerate(relation.columns))
            cursor.execute(f"CREATE OR REPLACE TABLE {target} ({columns})")
            _insert(cursor, target, relation.rows)
        self._tables[name] = source

    def _execute(self, schema: str, sql: str) -> Relation:
        cursor = self._open()
        self._use(schema)
        try:
            result = cursor.sql(sql)
            columns = tuple(result.columns)
            rows = _fetch_rows(result)
        except duckdb.Error as error:
            raise QueryError(str(error).splitlines()[0]) from error
        return Relation(columns, tuple(tuple(map(_clean, row)) for row in rows))

    def _use(self, schema: str) -> None:
        if self._current != schema:
            self._open().execute(f"SET schema = '{schema}'")
            self._current = schema

    def _open(self) -> duckdb.DuckDBPyConnection:
        if self._cursor is not None:
            return self._cursor
        cursor = _instance().cursor()
        cursor.execute(f"CREATE SCHEMA {self._base}")
        for table in self.schema.tables:
            columns = ", ".join(f'"{c.name}" {c.type}' for c in table.columns)
            cursor.execute(f'CREATE TABLE {self._base}."{table.name}" ({columns})')
            _insert(cursor, f'{self._base}."{table.name}"', self.rows[table.name])
        weakref.finalize(self, _drop, cursor, (self._base, self._offered))
        self._cursor = cursor
        return cursor


def _call(program: Callable, relations: dict[str, Relation]) -> Relation:
    try:
        result = program(relations)
    except Exception as error:  # a program of an agent may fail in any way
        raise QueryError(f"{type(error).__name__}: {error}") from error
    if not isinstance(result, Relation) or any(len(row) != len(result.columns) for row in result.rows):
        raise QueryError("a program has to return a relation with one value per column")
    return result


def _type(relation: Relation, column: int) -> str:
    values = [row[column] for row in relation.rows if row[column] is not None]
    if values and all(isinstance(v, int) for v in values):
        return "HUGEINT"
    return "DOUBLE" if values and all(isinstance(v, (int, float)) for v in values) else "VARCHAR"


def _insert(cursor: duckdb.DuckDBPyConnection, table: str, rows: Sequence[Row]) -> None:
    for start in range(0, len(rows), _BATCH):
        batch = rows[start : start + _BATCH]
        marks = ", ".join(f"({', '.join('?' * len(row))})" for row in batch)
        cursor.execute(f"INSERT INTO {table} VALUES {marks}", [value for row in batch for value in row])
