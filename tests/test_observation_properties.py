"""Generated checks for observable inputs, recipe outputs and numerical decisions."""

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from detente import Column, Database, Definition, Degree, NeedingGoal, Recipe, Schema, Table
from detente.evidence import Pair
from detente.evidence.recipes import RecipeTests
from detente.example import shop_problem
from detente.model import distance, least_error
from detente.model.database import QueryError
from detente.trace import orders

_TAG = "CASE WHEN sale = 1 THEN 1::INT::VARIANT ELSE 1::BIGINT::VARIANT END"


@settings(max_examples=60, deadline=None)
@given(
    amounts=st.lists(st.integers(0, 40), min_size=1, max_size=7),
    divisor=st.integers(1, 8),
    wrapper=st.sampled_from(
        [
            ("{}", "v"),
            ("[{}, NULL]", "v[1]"),
            ("struct_pack(x := {})", "v.x"),
            ("map([1],[{}])", "v[1]"),
            ("array_value({})", "v[1]"),
        ]
    ),
    aggregate=st.sampled_from(["sum({})", "min({})", "count(distinct {})", "first({} order by {})"]),
)
def test_indistinguishable_views_have_identical_recipe_answers(amounts, divisor, wrapper, aggregate):
    # Change every sale, reverse insertion order and replace all customer names.
    a = orders(*[(1, "Ann", n, 0) for n in amounts])
    b = orders(*[(1, "Bob", n + divisor, 0) for n in reversed(amounts)])
    assert a.legal() and b.legal()
    template, access = wrapper
    expr = template.format(f"sale::integer % {divisor}")
    sql = f"SELECT {expr} AS v FROM orders"
    recipe = f"SELECT {aggregate.format(access, access)} AS answer FROM sales"
    assert not Pair("G", a, b).told_apart_by(Definition("sales", sql))
    assert a.run(recipe, {"sales": sql}, {}) == b.run(recipe, {"sales": sql}, {})
    assert a.run("SELECT rowid, v FROM sales", {"sales": sql}, {}) == b.run(
        "SELECT rowid, v FROM sales", {"sales": sql}, {}
    )


@settings(max_examples=100)
@given(
    a=st.floats(allow_nan=False, allow_infinity=False),
    b=st.integers(-(2**100), 2**100),
    shared=st.floats(allow_nan=False, allow_infinity=False),
    relative=st.booleans(),
)
def test_least_error_never_exceeds_error_of_a_common_answer(a, b, shared, relative):
    x, y, answer = ({(): (v,)} for v in (a, b, shared))
    assert least_error(x, y, relative) <= max(distance(answer, x, relative), distance(answer, y, relative))
    assert distance(x, y, False) == abs(Fraction(a) - b)


def test_exact_decimal_and_smallest_positive_float():
    assert distance({(): (Decimal("0.1"),)}, {(): (0.1,)}, False) == Fraction(0.1) - Fraction(1, 10)
    assert least_error({(): (0.0,)}, {(): (5e-324,)}, False) > 0


@pytest.mark.parametrize("template,access", [("{}", "v"), ("[{}]", "v[1]"), ("struct_pack(i:={})", "v.i")])
def test_equal_variant_payloads_do_not_leak_order_via_rowid(template, access):
    a, b = (orders((1, "Ann", x, 0), (1, "Bob", y, 0)) for x, y in ((1, 2), (2, 1)))
    sql = f"SELECT {template.format(_TAG)} AS v FROM orders"
    assert a.query(sql) == b.query(sql)
    recipe = f"SELECT rowid, variant_typeof({access}) FROM sales"
    assert a.run(recipe, {"sales": sql}, {}) == b.run(recipe, {"sales": sql}, {})


@pytest.mark.parametrize("expr", ["[1::HUGEINT]::VARIANT", "{'a':1}::VARIANT", "[[1]::VARIANT]", "[1::BIGNUM]"])
def test_unsupported_values_are_rejected_before_evidence(expr):
    with pytest.raises(QueryError, match="unsupported"):
        orders().query(f"SELECT {expr} AS v")


@pytest.mark.parametrize("expr", ["uuidv4()", "uuidv7()", "random()", "version()", "current_schema"])
def test_direct_queries_also_validate_determinism(expr):
    with pytest.raises(QueryError):
        orders().query(f"SELECT {expr}")


def test_ambiguous_order_keys_fail_on_the_actual_rows():
    day = orders((1, "Ann", 1, 0), (1, "Bob", 2, 0))
    with pytest.raises(QueryError, match="unique"):
        day.query("SELECT first(sale ORDER BY month) FROM orders")
    assert day.query("SELECT first(sale ORDER BY month, order_id) FROM orders").rows == ((1,),)
    assert day.query("SELECT sale FROM orders ORDER BY month, sale LIMIT 1").rows == ((1,),)


def test_typed_legality_and_failed_conversions():
    keys = Table("stores", (Column("id", "INTEGER", "key"),))
    amounts = Table(
        "sales",
        (Column("store", "INTEGER", "attribute", references="stores"), Column("n", "INTEGER", "amount", (0, 5))),
    )
    day = Database(Schema((keys, amounts)), {"stores": [("1",)], "sales": [(1, "5")]})
    assert day.legal()
    assert not day.replace("sales", [("2", "5")]).legal()
    assert not day.replace("sales", [(1, "6")]).legal()
    invalid = day.replace("stores", [("bad",)])
    assert not invalid.legal() and not invalid.legal()


def test_changed_metric_invalidates_cached_error():
    p = shop_problem()
    tests = RecipeTests(p, 0, 0, 0)
    goal = NeedingGoal("Finance", "SELECT 100", (), (Degree(0.1, 0), Degree(0, 1)), relative=True)
    recipe = Recipe(goal.name, "SELECT 99", frozenset())
    assert tests.check(goal, recipe, {}).degree == 0
    assert tests.check(replace(goal, relative=False), recipe, {}).degree == 1
