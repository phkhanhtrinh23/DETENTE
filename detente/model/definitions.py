"""Definitions of a semantic layer and recipes of agents."""

import functools
from collections.abc import Collection
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from detente.model.database import Program, Schema

QUESTIONS = "questions"  # the name under which a recipe reads the keys that its goal asks for

_CHANGING = {"random", "rand", "setseed", "getenv", "uuid", "gen_random_uuid", "now", "today", "getvariable", "nextval"}


_ORDER_SENSITIVE = {
    "first",
    "last",
    "arbitrary",
    "any_value",
    "array_agg",
    "list",
    "group_concat",
    "string_agg",
    "arg_min",
    "arg_max",
    "arg_min_null",
    "arg_max_null",
    "max_by",
    "min_by",
    "row_number",
    "first_value",
    "last_value",
    "nth_value",
    "lead",
    "lag",
    "ntile",
}


def _ordered(call: exp.Func) -> bool:
    if any(isinstance(child, exp.Order) for child in call.iter_expressions()):
        return True
    node = call.parent
    while isinstance(node, (exp.Filter, exp.IgnoreNulls, exp.RespectNulls)):
        node = node.parent
    return isinstance(node, exp.Window) and bool(node.args.get("order"))


@dataclass(frozen=True)
class Definition:
    """Anything that a query over the base tables defines and that agents may read."""

    name: str
    sql: str
    description: str = field(default="", compare=False)
    materialized: bool = True


@dataclass(frozen=True)
class Recipe:
    """A query or program of one goal over definitions that its agent sees."""

    goal: str
    program: Program
    reads: frozenset[str]


@functools.lru_cache(maxsize=4096)
def tables_read(sql: str) -> frozenset[str]:
    """The tables that a query reads. Raises if it is not one deterministic SELECT."""
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.SqlglotError as error:
        raise ValueError(f"cannot parse the query: {str(error).splitlines()[0]}") from error
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("only one SELECT is allowed")
    query = statements[0]
    for call in query.find_all(exp.Func):
        name = call.name if isinstance(call, exp.Anonymous) else call.sql_name()
        if name.lower() in _CHANGING or name.lower().startswith("current_"):
            raise ValueError(f"{name.lower()} depends on time or chance")
        if name.lower() in _ORDER_SENSITIVE and not _ordered(call):
            raise ValueError(f"{name.lower()} requires an explicit ORDER BY")
    for block in query.find_all(exp.Query):
        distinct = block.args.get("distinct")
        picks_rows = (
            block.args.get("limit")
            or block.args.get("offset")
            or (isinstance(distinct, exp.Distinct) and distinct.args.get("on"))
        )
        if picks_rows and not block.args.get("order"):
            raise ValueError("row selection requires an explicit ORDER BY")
    names = set()
    for table in query.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.args.get("db"):
            raise ValueError("a query names tables only, without a schema and without functions")
        if not _is_local(table):
            names.add(table.name)
    return frozenset(names)


def _fold(name: str) -> str:
    # DuckDB ignores the case of ASCII letters only.
    return "".join(c.lower() if c.isascii() else c for c in name)


def _is_local(table: exp.Table) -> bool:
    """Whether a name refers to a common table expression that is in scope there."""
    name, node = _fold(table.name), table
    while node.parent is not None:
        child, node = node, node.parent
        if isinstance(node, exp.With):
            # An expression sees those before it, and itself only if it is recursive.
            before = node.expressions[: child.index + bool(node.recursive)]
            if name in {_fold(cte.alias) for cte in before}:
                return True
            child, node = node, node.parent
        elif isinstance(node, exp.Query) and name in {_fold(cte.alias) for cte in node.ctes}:
            return True
    return False


def copied_table(definition: Definition, schema: Schema) -> str | None:
    """The base table that a definition offers unchanged, if any."""
    query = sqlglot.parse_one(definition.sql, read="duckdb")
    if not isinstance(query, exp.Select):
        return None
    if any(v for k, v in query.args.items() if k not in ("expressions", "from", "from_", "kind")):
        return None
    source = query.find(exp.Table)
    if source is None or source.name not in {t.name for t in schema.tables}:
        return None
    if any(v for k, v in source.args.items() if k not in ("this", "alias")):  # e.g., a sample or a pivot
        return None
    if not isinstance(source.parent, exp.From):
        return None
    names = [e.name for e in query.expressions if isinstance(e, exp.Column)]
    # A star with modifiers, such as EXCLUDE, is no copy.
    everything = query.expressions == [exp.Star()]
    complete = len(names) == len(query.expressions) and set(names) >= {
        c.name for c in schema.table(source.name).columns
    }
    return source.name if everything or complete else None


def recipe_from_sql(goal: str, sql: str, visible: Collection[str]) -> Recipe:
    """The recipe that a query describes. Raises if it reads anything that is not visible."""
    names = {_fold(name): name for name in visible}
    used = {_fold(t) for t in tables_read(sql)} - {QUESTIONS}
    unknown = sorted(used - names.keys())
    if unknown:
        raise ValueError(f"the recipe reads {unknown[0]!r}, which its agent does not see")
    return Recipe(goal, sql, frozenset(names[u] for u in used))
