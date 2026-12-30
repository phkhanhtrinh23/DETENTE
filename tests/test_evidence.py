from dataclasses import replace

import numpy as np
import pytest

from detente.evidence import Leak, Pair, PairSearch, RecipeTests, SafeView
from detente.evidence.edits import EDITS, generator, random_database
from detente.evidence.protection import check_protection
from detente.evidence.sums import refute_or_solve, value_range
from detente.example import BUYERS, NET, ORDERS, RECIPES, RETURNED, ROUNDED, SCHEMA, shop_problem
from detente.model import Column, Database, Definition, Degree, NeedingGoal, ProtectingGoal, Recipe, Schema, Table
from detente.model.sums import SumColumn, SumModel
from detente.trace import PAIRS, orders

CATALOG = {d.name: d for d in (ORDERS, NET, RETURNED, BUYERS, ROUNDED)}


@pytest.fixture(scope="module")
def problem():
    return shop_problem()


def test_random_databases_are_legal_and_repeatable():
    databases = [random_database(SCHEMA, 5, (0, k)) for k in range(20)]
    assert all(d.legal() for d in databases)
    assert databases[3].rows == random_database(SCHEMA, 5, (0, 3)).rows


@pytest.mark.parametrize("edit", EDITS)
def test_edits_keep_keys_unique(edit):
    start, rng = orders((1, "Ann", 100, 20), (2, "Bob", 60, 10)), generator(1)
    for _ in range(20):
        rows = edit(start, rng).rows["orders"]
        assert len({row[0] for row in rows}) == len(rows)


def test_a_found_pair_looks_the_same_but_needs_different_answers(problem):
    goal = problem.need("Marketing")
    pair = PairSearch(problem).refute(goal, [NET], 0, seed=(1,), thorough=True)
    assert pair.first.legal() and pair.second.legal()
    assert not pair.told_apart_by(NET)
    assert goal.right_answer(pair.first) != goal.right_answer(pair.second)


def test_a_definition_that_fails_on_one_side_tells_a_pair_apart():
    number = Definition("number", "SELECT CAST(customer AS INTEGER) AS id FROM orders")
    filled, empty = orders((1, "Ann", 100, 20)), orders()
    assert Pair("g", filled, empty).told_apart_by(number)
    assert not Pair("g", filled, filled).told_apart_by(number)


def test_no_pair_against_a_sufficient_definition(problem):
    assert PairSearch(problem, short=60).refute(problem.need("Finance"), [NET], 0, seed=(1,)) is None


@pytest.mark.parametrize("day", ["today", "a recent day"])
def test_real_values_are_not_shared(day):
    base, secret = shop_problem(), orders((1, "Ann", 97, 13))
    problem = replace(base, today=secret) if day == "today" else replace(base, recent_days=(secret,))
    pair = PairSearch(problem, starts=0).refute(problem.need("Finance"), [], 0, (1,), thorough=True, failed_on=secret)
    shown = {value for side in (pair.first, pair.second) for row in side.rows["orders"] for value in row}
    assert not pair.shareable or not shown & {97, 13}


def test_sharpening_leaves_fewer_definitions_that_tell_a_pair_apart(problem):
    goal, pair = problem.need("Finance"), Pair("Finance", *PAIRS["Fraud"][0])
    sharp = PairSearch(problem).sharpen_pair(goal, pair, CATALOG, seed=(1,))
    before, after = (p.fact(goal, CATALOG) for p in (pair, sharp))
    assert after.show < before.show
    assert after.degree >= before.degree


def test_a_recipe_moves_to_the_degree_that_it_reaches(problem):
    tests, fraud = RecipeTests(problem, 10, 5, 0), problem.need("Fraud")
    checked = tests.check(fraud, Recipe("Fraud", RECIPES["Fraud"], frozenset({"rounded"})), CATALOG)
    assert checked.degree == 1
    assert tests.check_sql(fraud, "SELECT customer, 1 / 0 AS value FROM nothing", CATALOG) is None


def test_orders_leak_and_rounded_refunds_do_not(problem):
    privacy, search = problem.protections[0], PairSearch(problem)
    leak = check_protection(search, privacy, CATALOG, frozenset({"orders", "net"}), 0, (1,))
    assert leak == Leak("Privacy", frozenset({"orders"}), 1)
    safe = check_protection(search, privacy, CATALOG, frozenset({"net", "returned", "rounded"}), 0, (1,))
    assert isinstance(safe, SafeView)


def _refund_model(goal_weights):
    # One month with two amounts, sales and refunds, where refunds are at most a tenth of the sales.
    return SumModel(
        weights=goal_weights,
        lowest=(0, 0),
        highest=(100, 100),
        matrix=np.array([[-0.1, 1.0]]),
        limits=np.array([0.0]),
        columns={NET: SumColumn("net", (1, -1)), RETURNED: SumColumn("returned", (0, 1))},
        database=lambda x: Database(SCHEMA, {"orders": [(1, 1, "Ann", x[0], x[1])]}),
    )


def _sales_goal(bound):
    reference = "SELECT month, sum(sale) AS value FROM orders GROUP BY month"
    return NeedingGoal("Sales", reference, ("month",), (Degree(bound, 0), Degree(0, 9)), sums=_refund_model((1, 0)))


def test_linear_programs_refute_a_sum():
    goal = _sales_goal(0.05)
    first, second = refute_or_solve(goal, [NET], 0)
    assert first[0] - first[1] == pytest.approx(second[0] - second[1])
    model = goal.sums
    assert goal.least_error(model.database(first), model.database(second)) > 0.05


def test_linear_programs_show_a_recipe_for_a_sum():
    goal = _sales_goal(0.06)
    recipe = refute_or_solve(goal, [NET], 0)
    assert recipe.reads == {"net"}
    for sale, refund in [(100, 10), (100, 0), (40, 3), (7, 0.5)]:
        assert goal.error(recipe, CATALOG, orders((1, "Ann", sale, refund))) <= 0.06 + 1e-9


def test_the_range_of_a_protected_sum():
    model = SumModel(
        weights=(1, 0),
        lowest=(0, 0),
        highest=(100, 100),
        offered={RETURNED: np.array([[1, 1]])},
        today=(60, 60),
        database=lambda x: orders((1, "Ann", 100, x[0]), (1, "Bob", 100, x[1])),
    )
    goal = ProtectingGoal(
        "P",
        "SELECT sum(refund) FROM orders WHERE customer = 'Ann'",
        frozenset(),
        (Degree(10, 0), Degree(0, 6)),
        sums=model,
    )
    least, largest = value_range(goal, [RETURNED])
    assert (least[0], largest[0]) == pytest.approx((20, 100))


def test_a_changed_definition_is_no_longer_described_as_a_sum():
    gross = Definition("net", "SELECT month, sum(sale) AS net FROM orders GROUP BY month")
    assert not isinstance(refute_or_solve(_sales_goal(0.06), [gross], 0), Recipe)


def test_a_constant_sum_needs_no_definition():
    model = SumModel(weights=(1,), lowest=(10,), highest=(10,), database=lambda x: orders((1, "Ann", x[0], 0)))
    degrees = (Degree(0, 0), Degree(0, 9))
    goal = NeedingGoal("Fixed", "SELECT sum(sale) AS value FROM orders", (), degrees, relative=False, sums=model)
    recipe = refute_or_solve(goal, [], 0)
    assert goal.error(recipe, {}, orders((1, "Ann", 10, 0))) == 0


def test_sums_need_finite_bounds():
    with pytest.raises(ValueError, match="finite"):
        SumModel(weights=(1,), lowest=(0,), highest=(float("inf"),), database=lambda x: orders())


def test_what_the_audience_knows_is_added_to_what_it_sees(problem):
    known = replace(problem.protections[0], known=(ORDERS,))
    leak = check_protection(PairSearch(problem), known, CATALOG, frozenset({"net"}), 0, (1,))
    assert leak == Leak("Privacy", frozenset(), 1)  # nothing in the layer can be hidden to help


def test_edits_follow_references():
    shops = Table("shops", (Column("id", "INTEGER", "key"),))
    link = Column("shop", "INTEGER", "attribute", references="shops")
    sales = Table("sales", (Column("id", "INTEGER", "key"), link, Column("x", "DOUBLE", "amount", (0, 9))))
    start = Database(Schema((shops, sales)), {"shops": [(1,), (2,)], "sales": [(1, 1, 4.0)]})
    rng = generator(3)
    for edit in EDITS:
        changed = [edit(start, rng) for _ in range(20)]
        assert any(d is None or d.legal() for d in changed)
