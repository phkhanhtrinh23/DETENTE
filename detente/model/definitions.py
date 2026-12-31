"""Definitions of a semantic layer and recipes of agents."""

import functools
from collections.abc import Collection
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from detente.model.database import Program, Schema

QUESTIONS = "questions"  # the name under which a recipe reads the keys that its goal asks for


def _names(words: str) -> frozenset[str]:
    return frozenset(words.split())


# Only pure expressions in the supported analytical SQL subset are admitted.
_FUNCTIONS = _names(
    """
    and or xor abs acos asin atan atan2 ceil ceiling cos degrees exp floor ln log log2 log10 mod pi pow power radians
    round sign signbit sin sqrt tan trunc truncate
    count count_if sum avg min max median stddev stddev_pop stddev_samp variance var_pop var_samp
    cast try_cast case if coalesce nullif greatest least is_inf is_nan is_finite isfinite isnan isinf
    array array_value array_length array_size array_contains array_slice array_concat array_sort
    list_extract list_transform list_contains list_sort list_count list_sum len length
    map map_keys map_values map_entries map_extract map_extract_value struct struct_pack struct_extract row
    union_value union_extract union_tag variant_typeof variant_type variant_extract typeof
    concat concat_ws lower upper trim ltrim rtrim substring substr left right replace split str_split
    starts_with ends_with contains regexp_like regexp_matches regexp_replace
    date date_diff date_add date_sub date_trunc timestamp_trunc extract date_part year quarter month week
    day dayofmonth dayofweek dayofyear hour minute second epoch epoch_ns epoch_ms epoch_us make_date
    make_time make_timestamp make_timestamp_ns strftime strptime time_to_str str_to_time
    exists rank dense_rank
"""
)
_OPERATORS = _names(
    """
    select from table tablealias column identifier literal null boolean star alias aliases datatype datatypeparam
    where group having qualify distinct order ordered limit offset fetch fetchoptions sampleoptions
    join with cte union intersect except subquery paren tuple bracket slice lambda kwarg propertyeq
    structkwarg columndef var interval window windowspec filter withingroup ignorenulls respectnulls
    add sub mul div intdiv neg mod pow dpipe bitwiseand bitwiseor bitwisexor bitwisenot bitwiseleftshift
    bitwiserightshift and or not xor is eq neq nullsafeeq nullsafeneq gt gte lt lte between in like ilike
    escape grouping sets groupingsets rollup cube collate attimezone hexstring bytestring rawstring
"""
)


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
def _validated(sql: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """Validate syntax and prepare any data-dependent checks for ordering ties."""
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.SqlglotError as error:
        raise ValueError(f"cannot parse the query: {str(error).splitlines()[0]}") from error
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("only one SELECT is allowed")
    query = statements[0]
    checks = []
    for node in query.walk():
        if isinstance(node, exp.TableSample):
            raise ValueError("sampling is not deterministic")
        if isinstance(node, exp.Column) and node.name.lower() in {
            "current_schema",
            "current_catalog",
            "current_user",
            "session_user",
        }:
            raise ValueError("session-dependent expression")
        if not isinstance(node, exp.Func):
            if node.key not in _OPERATORS:
                raise ValueError(f"unsupported SQL operator: {node.key}")
            continue
        name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
        if name in _ORDER_SENSITIVE:
            if not _ordered(node):
                raise ValueError(f"{name} requires an explicit ORDER BY")
            checks.extend(_tie_checks(node))
        elif name not in _FUNCTIONS:
            raise ValueError(f"unsupported or volatile SQL function: {name}")
    for block in query.find_all(exp.Query):
        distinct = block.args.get("distinct")
        picks_rows = (
            block.args.get("limit")
            or block.args.get("offset")
            or (isinstance(distinct, exp.Distinct) and distinct.args.get("on"))
        )
        if picks_rows:
            order = block.args.get("order")
            if not order:
                raise ValueError("row selection requires an explicit ORDER BY")
            keys = [item.this for item in order.expressions]
            all_columns = any(isinstance(k, exp.Var) and k.name.upper() == "ALL" for k in keys)
            if not all_columns and (not block.expressions or any(e.unalias() not in keys for e in block.expressions)):
                raise ValueError("row selection must order by all projected expressions to break ties")
    names = set()
    for table in query.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.args.get("db"):
            raise ValueError("a query names tables only, without a schema and without functions")
        if not _is_local(table):
            names.add(table.name)
    return frozenset(names), tuple(checks)


def _tie_checks(call: exp.Func) -> list[str]:
    """For simple ordered aggregates/windows verify that the ordering keys are unique."""
    orders = [child for child in call.iter_expressions() if isinstance(child, exp.Order)]
    window = call.find_ancestor(exp.Window)
    if window and window.args.get("order"):
        orders.append(window.args["order"])
    block = call.find_ancestor(exp.Select)
    checks = []
    for order in orders:
        keys = [o.this for o in order.expressions]
        if order.this is not None and order.this in keys and len(list(call.iter_expressions())) == 1:
            continue
        if not block or not block.args.get("from_") or block.args.get("joins") or block.args.get("with_"):
            raise ValueError("cannot verify unique ordering keys in this query")
        source = block.args["from_"].this
        if not isinstance(source, exp.Table) or not all(isinstance(k, exp.Column) for k in keys):
            raise ValueError("use explicit column names to break ordering ties")
        if window:
            keys += window.args.get("partition_by") or []
        if block.args.get("group"):
            keys += block.args["group"].expressions
        group = ", ".join(k.sql(dialect="duckdb") for k in keys)
        checks.append(f"SELECT 1 FROM {source.sql(dialect='duckdb')} GROUP BY {group} HAVING count(*) > 1 LIMIT 1")
    return checks


def tables_read(sql: str) -> frozenset[str]:
    """The tables read by one supported SELECT."""
    return _validated(sql)[0]


def order_checks(sql: str) -> tuple[str, ...]:
    return _validated(sql)[1]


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
