from dataclasses import replace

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
    Reply,
    Settings,
)
from detente.baseline import reference_promotion
from detente.evidence import Pair
from detente.evidence.recipes import RecipeTests
from detente.evidence.search import _look_alike
from detente.example import BUYERS, CASE_A, CASE_B, CLAIMANTS, NET, RETURNED, ROUNDED, SCHEMA, shop_problem
from detente.negotiation.agents import Question
from detente.programs import lower_bound, upper_bound
from detente.trace import ScriptedSearch, orders


def test_sql_threshold_bounds():
    a, b = (orders((1, "Ann", sale, 0)) for sale in (1.0, 1.00000000000001))
    assert a.legal() and b.legal()
    goal = NeedingGoal(
        "count", "SELECT COUNT(*) FROM orders WHERE sale > 1", (), (Degree(0, 0), Degree(0, 10)), relative=False
    )
    sales = Definition("sales", "SELECT sale FROM orders")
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
    checked = tests.check_sql(goal, "SELECT COUNT(*) FROM sales WHERE sale > 1", catalog)
    assert checked.degree == 0
    assert all(goal.error(checked.recipe, catalog, d) == 0 for d in (a, b))
    lower = lower_bound(problem, catalog, [pair.fact(goal, catalog)])
    upper = upper_bound(problem, catalog, [checked], [])
    assert lower <= upper.cost + 1e-9
    assert lower == upper.cost == 1


def test_snapshot():
    problem = shop_problem()
    assert problem.today is CASE_A and CASE_B.legal()
    seen = (NET, BUYERS, CLAIMANTS, ROUNDED)
    assert all(CASE_A.answer(d.sql) == CASE_B.answer(d.sql) for d in seen)
    assert [d.query(RETURNED.sql).rows[0][1] for d in (CASE_A, CASE_B)] == [85, 55]
    for day, safe in ((CASE_A, True), (CASE_B, False)):
        search = ScriptedSearch(replace(problem, today=day))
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
    out = Detente(p, agents, planner, Settings(rounds=2, random_databases=0), ScriptedSearch(p)).run()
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
    out = reference_promotion(p, Settings(random_databases=0), ScriptedSearch(p))
    candidates = [d for d in out.memories.catalog.values() if d.name.startswith("reference")]
    assert len(candidates) == 2 and {d.sql for d in candidates} == {p.needs[0].reference}
    assert all(out.memories.catalog[name].materialized == stored for name, _ in out.best.placement)
    assert out.best.placement and out.group_tokens == 0


def test_bound_violation_stops_before_release(monkeypatch):
    p = shop_problem()
    loop = Detente(p, {}, settings=Settings(rounds=1, random_databases=0), search=ScriptedSearch(p))
    monkeypatch.setattr("detente.negotiation.loop.lower_bound", lambda *args: 32)
    with pytest.raises(RuntimeError, match="Inconsistent bounds"):
        loop.run()


def test_signed_zero_observations():
    day = orders()
    assert day.query("SELECT -0.0::DOUBLE AS x") != day.query("SELECT 0.0::DOUBLE AS x")
