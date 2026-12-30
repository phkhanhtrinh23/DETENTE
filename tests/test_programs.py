import pytest

from detente.evidence import CheckedRecipe, Fact, Pair, SafeView
from detente.example import BUYERS, CLAIMANTS, NET, ORDERS, RECIPES, RETURNED, ROUNDED, shop_problem
from detente.model import Recipe
from detente.programs import lower_bound, net_worth, shares, upper_bound, worth_of_facts
from detente.programs.release import cost
from detente.trace import PAIRS

CATALOG = {d.name: d for d in (ORDERS, NET, RETURNED, BUYERS, CLAIMANTS, ROUNDED)}
READS = {
    "Finance": {"net"},
    "Marketing": {"net", "returned", "buyers"},
    "Support": {"returned", "claimants"},
    "Fraud": {"rounded"},
}


@pytest.fixture(scope="module")
def problem():
    return shop_problem()


@pytest.fixture(scope="module")
def options(problem):
    today = [CheckedRecipe(r, 0) for r in problem.recipes]
    new = [CheckedRecipe(Recipe(g, RECIPES[g], frozenset(READS[g])), int(g == "Fraud")) for g in RECIPES]
    return today + new


SAFE = [SafeView("Privacy", frozenset(CATALOG) - {"orders"}, 0)]


def test_today_and_the_best_layers(problem, options):
    assert upper_bound(problem, {"orders": ORDERS}, options, []).cost == pytest.approx(31)
    best = upper_bound(problem, CATALOG, options, SAFE)
    assert best.cost == pytest.approx(17)
    assert best.degrees == {"Finance": 0, "Marketing": 0, "Support": 0, "Fraud": 1, "Privacy": 0}
    assert ("returned", "company") in best.placement and ("net", "Sales") in best.placement


def test_one_agent_alone_cannot_drop_the_orders(problem):
    placement = problem.placement | {("net", "Finance")}
    degrees = {**dict.fromkeys(RECIPES, 0), "Privacy": 1}
    assert cost(problem, CATALOG, placement, degrees, {}) == pytest.approx(34)


def test_no_facts_cost_nothing(problem):
    assert lower_bound(problem, CATALOG, []) == pytest.approx(0)


def test_worth_and_shares_of_the_first_pairs(problem):
    pairs = [Pair(name, *found[0]) for name, found in PAIRS.items()]
    today = {"orders": ORDERS}
    leak = Fact("Privacy", frozenset(), frozenset({"orders"}), 1)
    facts = [p.fact(problem.need(p.goal), today) for p in pairs] + [leak]
    relaxed, worths = worth_of_facts(problem, today, facts)
    assert relaxed == pytest.approx(31)
    divided = shares(problem, facts, worths)
    assert sum(divided.values()) == pytest.approx(relaxed)
    assert net_worth(problem, NET, pairs, worths) == pytest.approx(sum(worths[: len(pairs)]) - 4)
