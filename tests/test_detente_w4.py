"""Independent checks for DETENTE de8e0f2, Python 3.12 and DuckDB 2.0.1.

From the repository root run uv run python -m pytest -q test_detente_w4.py
The tests assert desired properties. Red tests are intentional on the audited commit.
If a type is excluded, adapt the relevant tests to check rejection at admission.
The policy checks at the end require a documented decision on supported inputs.
"""

import math

import pytest

from detente import Definition, Degree, NeedingGoal, Prices, Problem, Recipe
from detente.evidence import Pair
from detente.evidence.recipes import RecipeTests
from detente.evidence.search import _look_alike
from detente.evidence.sums import refute_or_solve
from detente.model.answers import as_answer, distance, least_error
from detente.model.database import Database, Relation
from detente.model.definitions import tables_read
from detente.model.sums import SumModel
from detente.programs import lower_bound, upper_bound
from detente.trace import SCHEMA, orders


def day(n):
    return orders((1, "Ann", n, 0))


def case(ref="SELECT count(*) FROM orders WHERE sale=1", relative=False, bound=0, defs=()):
    a, b = day(1), day(2)
    g = NeedingGoal("G", ref, (), (Degree(bound, 0), Degree(0, 10)), relative=relative)
    p = Problem(
        SCHEMA,
        a,
        (g,),
        (),
        {"company": frozenset({"G"})},
        Prices(lambda d: 1, lambda d, level: 0),
        defs,
        frozenset(),
        (),
    )
    pair = Pair("G", a, b)
    t = RecipeTests(p, 0, 0, 0)
    t.add_pair(pair)
    return p, g, pair, t


def bounds(p, g, pair, tests, sql):
    cat = {d.name: d for d in p.definitions}
    checked = tests.check_sql(g, sql, cat)
    assert checked and checked.degree == 0, checked
    lo = lower_bound(p, cat, [pair.fact(g, cat)])
    hi = upper_bound(p, cat, [checked], []).cost
    assert lo <= hi + 1e-9, (lo, hi)
    return lo, hi


# Every predicate below can distinguish the two observations in native SQL.
U = "union_value(x:=7)::union(x int,y int)"
V = "union_value(y:=7)::union(x int,y int)"
cases = [
    ("union", U, V, "union_tag(v)='x'"),
    ("variant", "1::int::variant", "1::bigint::variant", "variant_typeof(v)='INT32'"),
    ("variant_bool", "true::variant", "1::int::variant", "variant_typeof(v)='BOOL_TRUE'"),
    ("date", "DATE 'infinity'", "DATE '9999-12-31'", "isinf(v)"),
    ("time", "time '24:00:00'", "time '00:00:00'", "hour(v)=24"),
    ("timetz", "timetz '12:00:00+01'", "timetz '11:00:00+00'", "hour(v)=12"),
    ("timestamp_ns", "make_timestamp_ns(1)", "make_timestamp_ns(2)", "epoch_ns(v)=1"),
    ("interval", "interval '1 month'", "interval '30 days'", "month(v)=1"),
    ("zero", "-0.0::double", "0.0::double", "signbit(v)"),
    ("decimal", "1.000000000000000001", "1.000000000000000002", "v=1.000000000000000001"),
    ("null", "NULL::int", "0", "v IS NULL"),
    ("bigint", "9007199254740993", "9007199254740992", "v=9007199254740993"),
    ("list", "[1,2]", "[2,1]", "v[1]=1"),
    ("map_order", "map([1,2],[1,2])", "map([2,1],[2,1])", "map_keys(v)[1]=1"),
    ("blob", "'A'::blob", "'B'::blob", "v='A'::blob"),
    ("double", "1.0::double", "1.00000000000001::double", "v=1"),
]
wrappers = [
    ("scalar", "{}", "v"),
    ("list", "[{}]", "v[1]"),
    ("struct", "struct_pack(item:={})", "v.item"),
    ("map", "map([1],[{}])", "v[1]"),
    ("array", "array_value({})", "v[1]"),
]


@pytest.mark.parametrize("name,x,y,pred", cases, ids=[c[0] for c in cases])
@pytest.mark.parametrize("wrapper,fmt,access", wrappers, ids=[w[0] for w in wrappers])
def test_observation(name, x, y, pred, wrapper, fmt, access):
    import re

    expr = fmt.format(f"CASE WHEN sale=1 THEN {x} ELSE {y} END")
    d = Definition("sales", f"SELECT {expr} AS v FROM orders")
    p, g, pair, t = case(defs=(d,))
    pred = re.sub(r"\bv\b", access, pred)
    assert bounds(p, g, pair, t, f"SELECT count(*) FROM sales WHERE {pred}") == (1, 1)
    assert pair.told_apart_by(d)
    assert not _look_alike((pair.first, pair.second), [d], pair.first)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT uuidv4()",
        "SELECT uuidv7()",
        "SELECT * FROM orders USING SAMPLE 1 ROWS",
        "SELECT * FROM orders TABLESAMPLE reservoir(1 ROWS)",
        "SELECT random()",
        "SELECT now()",
        "SELECT first(sale) FROM orders",
    ],
)
def test_exclude_volatile_or_unordered(sql):
    with pytest.raises(ValueError):
        tables_read(sql)


def test_exact_mixed_precision():
    p, g, pair, t = case("SELECT 9007199254740992::BIGINT + sale::BIGINT - 1 FROM orders")
    opt = t.check_sql(g, "SELECT 9007199254740992::DOUBLE", {})
    assert opt is None or opt.degree == g.given_up


def test_opposite_large_values():
    p, g, pair, t = case("SELECT CASE WHEN sale=1 THEN 1e308 ELSE -1e308 END FROM orders", True, 1)
    # Zero has relative error exactly 1 on both databases.
    bounds(p, g, pair, t, "SELECT 0::double")


def test_same_sign_large_values():
    assert least_error({(): (1e308,)}, {(): (9e307,)}, True) == pytest.approx(1 / 19)


def test_lp_endpoint():
    m = SumModel((1.0,), (0.0,), (5e-8,), lambda x: day(float(x[0])))
    g = NeedingGoal("G", "SELECT sum(sale) FROM orders", (), (Degree(0, 0), Degree(0, 10)), relative=False, sums=m)
    solved = refute_or_solve(g, [], 0)
    if isinstance(solved, Recipe):
        for value in (0.0, 5e-8):
            assert g.degree_of(g.error(solved, {}, day(value))) == 0


def test_key_after_sql_conversion():
    d = Database(SCHEMA, {"orders": [(1, 1, "Ann", 1, 0), ("1", 1, "Bob", 2, 0)]})
    if d.legal():
        assert d.query("select count(distinct order_id) from orders").rows == ((2,),)


def test_cache_goal_change():
    from dataclasses import replace

    p, g, pair, t = case("SELECT 1")
    r = Recipe("G", "SELECT 1", frozenset())
    assert t.check(g, r, {}).degree == 0
    g2 = replace(g, reference="SELECT 2")
    assert g2.error(r, {}, p.today) == 1
    assert t.check(g2, r, {}).degree == g2.given_up


# Policy tests. A domain restriction or documented metric may resolve these.
def test_policy_keys_only():
    a = as_answer(Relation(("k",), ((1,),)), ("k",))
    b = as_answer(Relation(("k",), ((2,),)), ("k",))
    assert distance(a, b, False) > 0


def test_policy_nan_reflexive():
    a = {(): (math.nan,)}
    assert distance(a, a, False) == 0


def test_policy_zero_tolerance():
    _, g, _, _ = case()
    assert g.degree_of(1e-10) == g.given_up


def test_policy_tie_breaker():
    sql = "SELECT sale FROM orders ORDER BY month LIMIT 1"
    a = orders((1, "Ann", 1, 0), (1, "Bob", 2, 0))
    b = a.replace("orders", list(reversed(a.rows["orders"])))
    try:
        tables_read(sql)
    except ValueError:
        return
    assert a.query(sql) == b.query(sql)


def test_policy_nested_mutation():
    a = day(1)
    sql = "SELECT [sale] AS v FROM orders"
    x = a.query(sql)
    try:
        x.rows[0][0][0] = 100
    except TypeError:
        return
    assert a.query(sql).rows == (([1.0],),)
