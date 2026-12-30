from dataclasses import replace

import pytest

from detente import Detente, LanguageModelAgent, LanguageModelPlanner, Plan, Reply, Settings
from detente.evidence import Doubt, SafeView
from detente.example import (
    BUYERS,
    CLAIMANTS,
    NET,
    RECIPES,
    RETURNED,
    ROUNDED,
    SCHEMA,
    ScriptedAgent,
    scripted_agents,
    shop_problem,
)
from detente.model import Definition, Degree
from detente.negotiation.agents import PlanView, Question
from detente.negotiation.switching import definition_changed, failures, language_model_changed
from detente.trace import ScriptedSearch, orders, paper_trace

QUICK = Settings(random_databases=10, random_rows=5)


@pytest.fixture(scope="module")
def outcome():
    return paper_trace()


def test_the_loop_settles_the_running_example(outcome):
    assert [r.offers for r in outcome.rounds] == [("net",), ("buyers", "claimants", "rounded"), ("returned",), ()]
    assert outcome.rounds[2].target.placement == {
        ("net", "Sales"),
        ("buyers", "Sales"),
        ("rounded", "Service"),
        ("claimants", "Service"),
    }
    assert outcome.rounds[3].target.placement == outcome.rounds[2].target.placement | {("returned", "company")}
    assert [r.lower for r in outcome.rounds] == pytest.approx([0, 4, 12, 17])
    assert [r.upper for r in outcome.rounds] == pytest.approx([31, 31, 31, 17])
    assert outcome.lower == pytest.approx(outcome.in_use.cost) == pytest.approx(17)
    assert outcome.in_use.degrees["Fraud"] == 1
    assert sum(outcome.shares.values()) == pytest.approx(17)


def test_no_goal_or_recipe_of_others_is_shown():
    seen = []

    class Watching:
        def write_recipes(self, question):
            return []

        def counter_offers(self, view):
            seen.append(view)
            return []

    problem = shop_problem()
    agents = {g.name: Watching() for g in problem.needs}
    Detente(problem, agents, settings=Settings(rounds=2, random_databases=2), search=ScriptedSearch(problem)).run()
    assert {view.goal.name for view in seen} == set(agents)


def test_a_complete_plan_settles_disclosed_goals():
    base = shop_problem()
    problem = replace(base, needs=tuple(replace(g, disclosed=True) for g in base.needs))

    class Planned:
        def plan(self, view):
            assert len(view.needs) == 4
            return Plan([NET, RETURNED, BUYERS, CLAIMANTS, ROUNDED], RECIPES)

    result = Detente(problem, scripted_agents(), Planned(), QUICK, ScriptedSearch(problem)).run()
    assert result.rounds[-1].upper == pytest.approx(17)


def test_a_release_waits_while_a_recipe_fails_on_a_recent_day():
    refunds = [(1, name, 100, 90) for name in ("Ann", "Bob")]
    base = shop_problem()
    # Off by up to 20 if no refunds are above 80, as in all tests, but by 25 on the recent day.
    capped = (
        "SELECT customer, coalesce(least(refunds, 40), 0) + 20 AS value "
        "FROM questions LEFT JOIN rounded USING (customer)"
    )
    problem = replace(base, recent_days=(orders(*refunds),))
    agents = scripted_agents() | {"Fraud": ScriptedAgent(capped, [None, ROUNDED])}
    result = Detente(problem, agents, settings=QUICK, search=ScriptedSearch(problem)).run()
    assert not any(r.released for r in result.rounds if r.upper < 18)
    assert failures(result.memories, result.in_use) == []


def test_a_changed_definition_opens_only_the_goals_that_read_it():
    problem = shop_problem()
    memories = Detente(problem, scripted_agents(), settings=QUICK, search=ScriptedSearch(problem)).run().memories
    pairs = list(memories.pairs)
    gross = Definition("net", "SELECT month, sum(sale) AS net FROM orders GROUP BY month")
    assert definition_changed(memories, gross) == ["Finance", "Marketing"]
    assert memories.pairs == pairs
    assert not any("net" in view.definitions for view in memories.safe)
    language_model_changed(memories)
    assert not [d for d in memories.doubts if not d.protecting]


def test_language_model_agent_reads_json_and_stops_at_its_limit():
    prompts = []

    def complete(prompt, cap):
        assert cap == (100 if not prompts else 40)
        prompts.append(prompt)
        return Reply(
            "not json" if len(prompts) == 1 else 'Here: {"recipes": ["SELECT month, net FROM net"]}',
            20,
            40 if len(prompts) == 1 else 20,
        )

    agent = LanguageModelAgent(SCHEMA, complete, lambda prompt: 20, token_limit=120)
    question = Question(shop_problem().need("Finance"), 0, (NET,), (), ())
    assert agent.write_recipes(question) == ["SELECT month, net FROM net"]
    assert agent.write_recipes(question) == []
    assert len(prompts) == 2 and NET.sql in prompts[0]


def test_language_model_planner_ignores_malformed_parts():
    definitions = '[{"name": "net", "sql": "SELECT 1"}, {"name": "a b", "sql": "x"}, 3]'
    text = f'{{"definitions": {definitions}, "recipes": {{"Finance": 1}}}}'
    problem = shop_problem()

    def complete(prompt, cap):
        return Reply(text, 1, 2)

    planner = LanguageModelPlanner(SCHEMA, complete, len)
    planner.bind({"Finance": LanguageModelAgent(SCHEMA, complete, len)})
    release = Detente(problem, {}, settings=QUICK, search=ScriptedSearch(problem)).in_use
    plan = planner.plan(
        PlanView(
            (replace(problem.needs[0], disclosed=True),),
            problem.protections,
            {"orders": problem.definitions[0]},
            release,
            (),
        )
    )
    assert [d.name for d in plan.definitions] == ["net"] and plan.recipes == {}


def test_today_is_the_first_layer_in_use():
    problem = shop_problem()
    loop = Detente(problem, {}, settings=QUICK, search=ScriptedSearch(problem))
    assert loop.in_use.cost == pytest.approx(31)
    assert orders().legal()


def test_today_reaches_a_weaker_protection():
    base = shop_problem()
    # The hand-made pair has a least error of 14.5, which is enough for the second degree only.
    weaker = replace(base.protections[0], degrees=(Degree(200, 0), Degree(10, 1), Degree(0, 6)))
    problem = replace(base, protections=(weaker,), placement=frozenset())
    assert Detente(problem, {}, settings=QUICK, search=ScriptedSearch(problem)).in_use.degrees["Privacy"] == 1


def test_agents_see_no_recipes_of_others():
    problem, seen = shop_problem(), []

    class Curious(ScriptedAgent):
        def counter_offers(self, view):
            seen.append((view.goal.name, set(view.best.recipes) | set(view.best_without_detail.recipes)))
            return super().counter_offers(view)

    agents = {name: Curious(RECIPES[name], [NET]) for name in RECIPES}
    Detente(problem, agents, settings=replace(QUICK, rounds=3), search=ScriptedSearch(problem)).run()
    assert seen and all(names <= {goal} for goal, names in seen)


def test_an_invisible_recipe_does_not_serve_a_goal_today():
    base = shop_problem()
    problem = replace(base, placement=frozenset())
    in_use = Detente(problem, {}, settings=QUICK, search=ScriptedSearch(problem)).in_use
    assert not in_use.recipes and in_use.degrees["Finance"] == 1


def test_the_expensive_definition_is_one_of_the_layer():
    base = shop_problem()
    unused = Definition("unused", "SELECT count(*) AS n FROM orders")
    prices = replace(base.prices, refresh=lambda d: 99.0 if d.name == "unused" else base.prices.refresh(d))
    problem = replace(base, prices=prices, definitions=(*base.definitions, unused))
    loop = Detente(problem, {}, settings=QUICK, search=ScriptedSearch(problem))
    assert loop._detail() == ("orders",)


def test_a_recipe_that_breaks_on_a_recent_day_only_delays_the_release():
    base = shop_problem()
    problem = replace(base, recent_days=(orders((1, "Ann", 97, 0)),))
    broken = (
        "SELECT month, CAST(CASE WHEN net = 97 THEN 'bad' ELSE CAST(net AS VARCHAR) END AS DOUBLE) AS value FROM net"
    )
    agents = scripted_agents() | {"Finance": ScriptedAgent(broken, [NET])}
    result = Detente(problem, agents, settings=QUICK, search=ScriptedSearch(problem)).run()
    assert failures(result.memories, result.in_use) == []
    assert "bad" not in str([r.recipe.program for r in result.memories.recipes])


def test_a_safe_view_answers_the_doubts_about_it():
    problem = shop_problem()
    memories = Detente(problem, {}, settings=QUICK, search=ScriptedSearch(problem)).memories
    memories.add_verdict(Doubt("Privacy", frozenset({"net"}), 0, protecting=True))
    memories.add_verdict(SafeView("Privacy", frozenset({"net", "returned"}), 0))
    assert not memories.doubts
