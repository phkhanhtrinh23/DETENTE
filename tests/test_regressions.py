from dataclasses import replace
from datetime import date, datetime

import pytest

from detente import (
    Definition,
    Degree,
    Detente,
    LanguageModelAgent,
    LanguageModelPlanner,
    NeedingGoal,
    Prices,
    Problem,
    Recipe,
    Reply,
    Settings,
)
from detente.baseline import compare_shop, reference_promotion
from detente.evidence import Pair
from detente.evidence.recipes import RecipeTests
from detente.evidence.search import _look_alike
from detente.example import BUYERS, CASE_A, CASE_B, CLAIMANTS, NET, RETURNED, ROUNDED, SCHEMA, shop_problem
from detente.model.database import QueryError
from detente.negotiation.agents import Question
from detente.programs import lower_bound, upper_bound
from detente.trace import ShopPairSearch, orders


@pytest.mark.parametrize(
    ("amounts", "definition", "reference", "recipe"),
    [
        (
            (1.0, 1.00000000000001),
            "SELECT sale FROM orders",
            "SELECT COUNT(*) FROM orders WHERE sale > 1",
            "SELECT COUNT(*) FROM sales WHERE sale > 1",
        ),
        (
            (1, 2),
            "SELECT make_timestamp_ns(CAST(sale AS BIGINT)) AS ts FROM orders",
            "SELECT sum(sale) FROM orders",
            "SELECT sum(epoch_ns(ts)) FROM sales",
        ),
        (
            (1, 2),
            "SELECT CASE WHEN sale = 1 THEN DATE 'infinity' ELSE DATE '9999-12-31' END AS d FROM orders",
            "SELECT count(*) FROM orders WHERE sale = 1",
            "SELECT count(*) FROM sales WHERE isinf(d)",
        ),
        (
            (12, 11),
            "SELECT CASE WHEN sale = 12 THEN TIMETZ '12:00:00+01' ELSE TIMETZ '11:00:00+00' END AS v FROM orders",
            "SELECT sale FROM orders",
            "SELECT hour(v) FROM sales",
        ),
        (
            (1, 2),
            "SELECT [sale, refund] AS amounts FROM orders",
            "SELECT sale FROM orders",
            "SELECT amounts[1] FROM sales",
        ),
        (
            (1, 2),
            "SELECT {'events': map(['start'], [[make_timestamp_ns(sale::BIGINT)]])} AS info FROM orders",
            "SELECT sale FROM orders",
            "SELECT epoch_ns(info.events['start'][1]) FROM sales",
        ),
    ],
    ids=["float_threshold", "timestamp_ns", "date_infinity", "timetz_offset", "list", "nested_timestamp"],
)
def test_sql_precision_bounds(amounts, definition, reference, recipe):
    a, b = (orders((1, "Ann", sale, 0)) for sale in amounts)
    assert a.legal() and b.legal()
    goal = NeedingGoal("count", reference, (), (Degree(0, 0), Degree(0, 10)), relative=False)
    sales = Definition("sales", definition)
    catalog = {"sales": sales}
    problem = Problem(
        SCHEMA,
        a,
        (goal,),
        (),
        {"company": frozenset({"count"})},
        Prices(lambda d: 1, lambda d, level: 0),
        (sales,),
        frozenset(),
        (),
    )
    pair = Pair("count", a, b)
    assert pair.told_apart_by(sales)
    assert not _look_alike((a, b), [sales], a)
    tests = RecipeTests(problem, 0, 0, 0)
    tests.add_pair(pair)
    checked = tests.check_sql(goal, recipe, catalog)
    assert checked.degree == 0
    assert all(goal.error(checked.recipe, catalog, d) == 0 for d in (a, b))
    lower = lower_bound(problem, catalog, [pair.fact(goal, catalog)])
    upper = upper_bound(problem, catalog, [checked], [])
    assert lower <= upper.cost + 1e-9
    assert lower == upper.cost == 1


@pytest.mark.parametrize("kind", ["DATE", "TIMESTAMP", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS", "TIMESTAMPTZ"])
def test_temporal_infinities_are_distinct(kind):
    day = orders()
    high = "2262-04-11" if kind == "TIMESTAMP_NS" else "9999-12-31"
    low = "1677-09-22" if kind == "TIMESTAMP_NS" else "0001-01-01"
    for infinity, finite in (("infinity", high), ("-infinity", low)):
        infinite_result = day.query(f"SELECT '{infinity}'::{kind} AS t")
        finite_result = day.query(f"SELECT '{finite}'::{kind} AS t")
        assert infinite_result != finite_result
        assert infinite_result.rows == ((infinity,),)


def test_timetz_preserves_local_time_offset_and_nulls():
    day = orders()
    local = day.query("SELECT TIMETZ '12:00:00.123456-03:30:12' AS v, NULL::TIMETZ AS missing")
    utc = day.query("SELECT TIMETZ '15:30:12.123456+00' AS v, NULL::TIMETZ AS missing")
    assert local.rows == (("12:00:00.123456-03:30:12", None),)
    assert len({local, utc}) == 2
    assert day.query("SELECT TIMETZ '12:00:00+01' AS v") == day.query("SELECT TIMETZ '12:00:00+01:00' AS v")


def test_finite_temporal_values_and_nulls_keep_their_types():
    result = orders().query(
        """SELECT DATE '9999-12-31' AS d, TIMESTAMP '9999-12-31 23:59:59.999999' AS t,
                  NULL::DATE AS missing, DATE '-infinity' AS "odd""name", 42 AS n"""
    )
    assert result.rows == ((date.max, datetime.max, None, "-infinity", 42),)


def test_snapshot():
    problem = shop_problem()
    assert problem.today is CASE_A and CASE_B.legal()
    seen = (NET, BUYERS, CLAIMANTS, ROUNDED)
    assert all(CASE_A.answer(d.sql) == CASE_B.answer(d.sql) for d in seen)
    assert [d.query(RETURNED.sql).rows[0][1] for d in (CASE_A, CASE_B)] == [85, 55]
    for day, safe in ((CASE_A, True), (CASE_B, False)):
        search = ShopPairSearch(replace(problem, today=day))
        assert search.stays_uncertain(problem.protections[0], (*seen, RETURNED), 0, ()) == safe


def test_budget_rejects_provider_overrun_and_counts_it():
    def complete(prompt, cap):
        assert cap == 1
        return Reply('{"recipes":["SELECT 1"]}', 1, 2000)

    agent = LanguageModelAgent(SCHEMA, complete, lambda p: 1)
    question = Question(shop_problem().need("Finance"), 0, (), (), ())
    agent._client.used = 23999
    assert agent.write_recipes(question) == [] and not agent._client.calls
    agent._client.used = 23998
    assert agent.write_recipes(question) == []
    assert agent._client.calls[0].rejected and agent._client.used == 25999


def test_shared_budget_and_disclosure():
    p = shop_problem()
    p = replace(p, needs=tuple(replace(g, disclosed=i < 2) for i, g in enumerate(p.needs)))

    def complete(prompt, cap):
        if "Propose a few" in prompt:
            assert p.needs[0].reference in prompt and p.needs[2].reference not in prompt
            assert cap == 9
            return Reply("{}", 1, 9)
        return Reply("{}", 1, 1)

    agents = {g.name: LanguageModelAgent(SCHEMA, complete, lambda p: 1, 5) for g in p.needs}
    planner = LanguageModelPlanner(SCHEMA, complete, lambda p: 1)
    out = Detente(p, agents, planner, Settings(rounds=2, random_databases=0), ShopPairSearch(p)).run()
    assert out.agent_tokens == {"Finance": 5, "Marketing": 5, "Support": 2, "Fraud": 2}
    assert out.group_tokens == 14 and not any(out.overshoot.values())
    assert sorted(c.operation for c in out.usage) == ["counter_offer", "counter_offer", "planner"]


@pytest.mark.parametrize("stored", [True, False])
def test_promotion_only_disclosed_and_prices_both_modes(stored):
    p = shop_problem()
    p = replace(
        p,
        needs=(replace(p.needs[0], disclosed=True), *p.needs[1:]),
        prices=replace(
            p.prices, refresh=lambda d: 1 if d.materialized == stored and d.name.startswith("reference") else 100
        ),
    )
    out = reference_promotion(p, Settings(random_databases=0), ShopPairSearch(p))
    candidates = [d for d in out.memories.catalog.values() if d.name.startswith("reference")]
    assert len(candidates) == 2 and {d.sql for d in candidates} == {p.needs[0].reference}
    assert all(out.memories.catalog[name].materialized == stored for name, _ in out.best.placement)
    assert out.best.placement and out.group_tokens == 0


def test_bound_violation_stops_before_release(monkeypatch):
    p = shop_problem()
    loop = Detente(p, {}, settings=Settings(rounds=1, random_databases=0), search=ShopPairSearch(p))
    monkeypatch.setattr("detente.negotiation.loop.lower_bound", lambda *args: 32)
    with pytest.raises(RuntimeError, match="Inconsistent bounds"):
        loop.run()


def test_signed_zero_observations():
    day = orders()
    assert day.query("SELECT -0.0::DOUBLE AS x") != day.query("SELECT 0.0::DOUBLE AS x")


@pytest.mark.parametrize("stored", [True, False])
def test_shop_refresh_prices_computations(stored):
    p = shop_problem()
    for sql in (
        p.need("Finance").reference,
        'SELECT "month" AS m, SUM("sale" - "refund") AS val FROM "orders" GROUP BY m',
        "SELECT o.month, SUM(o.sale - o.refund) AS total FROM orders AS o GROUP BY o.month",
    ):
        renamed = Definition("other", sql, materialized=stored)
        assert p.prices.refresh(renamed) == p.prices.refresh(NET) == 1
    assert p.prices.refresh(Definition("net", p.need("Marketing").reference)) == 4
    assert p.prices.refresh(Definition("renamed", "SELECT * FROM orders", materialized=stored)) == 22


def test_disclosed_shop_comparison():
    costs = {row["method"]: (row["upper"], row["released_cost"]) for row in compare_shop() if row["disclosed"]}
    assert costs == {"DETENTE (shop example)": (17, 17), "Reference SQL Promotion": (27, 27)}


def test_source_order_cannot_refute_the_lower_bound():
    a, b = (orders((1, "Ann", x, 0), (1, "Bob", y, 0)) for x, y in ((1, 2), (2, 1)))
    sales = Definition("sales", "SELECT sale FROM orders ORDER BY order_id")
    catalog = {"sales": sales}
    goal = NeedingGoal(
        "initial", "SELECT first(sale ORDER BY order_id) FROM orders", (), (Degree(0, 0), Degree(0, 10)), relative=False
    )
    p = Problem(
        SCHEMA,
        a,
        (goal,),
        (),
        {"company": frozenset({goal.name})},
        Prices(lambda d: 1, lambda d, level: 0),
        (sales,),
        frozenset(),
        (),
    )
    pair = Pair(goal.name, a, b)
    assert not pair.told_apart_by(sales)
    assert _look_alike((a, b), [sales], a)
    tests = RecipeTests(p, 0, 0, 0)
    tests.add_pair(pair)
    sql = "SELECT first(sale) FROM sales"
    assert tests.check_sql(goal, sql, catalog) is None
    assert tests.check(goal, Recipe(goal.name, sql, frozenset(catalog)), catalog).degree == goal.given_up
    ordered = tests.check_sql(goal, "SELECT first(sale ORDER BY sale) FROM sales", catalog)
    assert ordered.degree == goal.given_up
    lower = lower_bound(p, catalog, [pair.fact(goal, catalog)])
    upper = upper_bound(p, catalog, [], [])
    assert lower <= upper.cost + 1e-9
    assert lower == upper.cost == 10

    # With the order key exposed the same pair becomes distinguishable.
    keyed = Definition("sales", "SELECT order_id, sale FROM orders")
    assert pair.told_apart_by(keyed)
    keyed_catalog = {"sales": keyed}
    checked = tests.check_sql(goal, "SELECT first(sale ORDER BY order_id) FROM sales", keyed_catalog)
    assert checked.degree == 0
    lower = lower_bound(p, keyed_catalog, [pair.fact(goal, keyed_catalog)])
    upper = upper_bound(p, keyed_catalog, [checked], [])
    assert lower == upper.cost == 1

    for day in (a, b):
        offered = {"sales": sales.sql}
        assert day.run("SELECT sale FROM sales ORDER BY rowid", offered, {}).rows == ((1,), (2,))
        assert day.run(lambda view: view["sales"], offered, {}).rows == ((1,), (2,))
        assert day.run("SELECT first(sale ORDER BY sale DESC) FROM sales", offered, {}).rows == ((2,),)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT first(sale) FROM sales",
        "SELECT last(sale) FROM sales",
        "SELECT list(sale) FROM sales",
        "SELECT any_value(sale) FROM sales",
        "SELECT row_number() OVER () FROM sales",
        "SELECT sale FROM sales LIMIT 1",
        "SELECT * FROM (SELECT sale FROM sales LIMIT 1) t ORDER BY sale",
    ],
)
def test_direct_run_rejects_implicit_order(sql):
    with pytest.raises(QueryError, match="ORDER BY"):
        CASE_A.run(sql, {"sales": "SELECT sale FROM orders ORDER BY order_id"}, {})


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("[1,2]", "[2,1]"),
        ("[1,1,2]", "[1,2]"),
        ("[NULL]::INT[]", "[]::INT[]"),
        ("NULL::INT[]", "[NULL]::INT[]"),
        ("[0.0::DOUBLE]", "[-0.0::DOUBLE]"),
        ("[DATE 'infinity']::DATE[1]", "[DATE '9999-12-31']::DATE[1]"),
        ("{'x':[1,NULL]}", "{'x':[NULL,1]}"),
        ("{'x':[1]}", "{'y':[1]}"),
        ("map(['a','b'],[1,2])", "map(['b','a'],[2,1])"),
        ("row(1,make_timestamp_ns(1))", "row(1,make_timestamp_ns(2))"),
    ],
)
def test_nested_observations(first, second):
    a, b = orders(), orders()
    same = a.query(f"SELECT {first} AS v")
    copy = b.query(f"SELECT {first} AS v")
    assert same == copy and hash(same) == hash(copy)
    assert len({same, copy, b.query(f"SELECT {second} AS v")}) == 2


def test_nested_rows_form_a_multiset():
    day = orders((1, "Ann", 1, 0), (1, "Bob", 2, 0), (1, "Cy", 2, 0))
    sql = "SELECT [sale,refund] AS amounts FROM orders"
    assert day.query(sql) == day.query(sql + " ORDER BY sale DESC")
    assert day.query(sql) != day.query("SELECT DISTINCT [sale,refund] AS amounts FROM orders")


def test_temporal_map_keys_survive_python_conversion():
    day = orders()
    sql = "SELECT map([TIMETZ '12:00:00+01',TIMETZ '11:00:00+00'], [1,2]) AS v"
    assert day.query(sql).rows == (({"12:00:00+01": 1, "11:00:00+00": 2},),)


def test_nested_answer_keys_and_mutable_python_inputs():
    day = orders((1, "Ann", 1, 0))
    sql = "SELECT [customer] AS id, {'amounts':[sale, refund]} AS v FROM orders"
    goal = NeedingGoal("amounts", sql, ("id",), (Degree(0, 0), Degree(0, 10)))
    recipe = Recipe("amounts", "SELECT * FROM sales", frozenset({"sales"}))
    assert goal.error(recipe, {"sales": Definition("sales", sql)}, day) == 0

    def mutate(view):
        view["sales"].rows[0][1]["amounts"].clear()
        return view["sales"]

    day.run(mutate, {"sales": sql}, {})
    assert day.query(sql).rows[0][1]["amounts"] == [1, 0]
