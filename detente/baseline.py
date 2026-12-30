"""Reference SQL Promotion under the same catalog, testing and release rules."""

from detente.model import Definition, Problem
from detente.negotiation import Detente, Settings


class _Passive:
    def write_recipes(self, question):
        return ()

    def counter_offers(self, view):
        return ()


def reference_promotion(problem: Problem, settings: Settings | None = None, search=None):
    """Offer disclosed references in both storage modes. Prices determine which pays."""
    loop = Detente(problem, {g.name: _Passive() for g in problem.needs}, settings=settings, search=search)
    memory = loop.memories
    names = {name.lower() for name in memory.catalog}
    for index, goal in enumerate(problem.needs):
        if not goal.disclosed:
            continue
        for mode in ("virtual", "stored"):
            name = f"reference_{index}_{mode}"
            while name.lower() in names:
                name += "_"
            names.add(name)
            definition = Definition(name, goal.reference, materialized=mode == "stored")
            if error := memory.add_definition(definition):
                raise ValueError(error)
            checked = memory.tests.check_sql(goal, f"SELECT * FROM {name}", memory.catalog)
            if checked is None:
                raise ValueError(f"Invalid promotion for {goal.name}")
            memory.add_recipe(checked)
    return loop.run()


def compare_shop():
    """Run both methods with the same evidence, seed, disclosure and prices."""
    from dataclasses import replace

    from detente.example import scripted_agents, shop_problem
    from detente.trace import ScriptedSearch

    settings = Settings(random_databases=10, random_rows=5)
    base = shop_problem()
    for disclosed in (False, True):
        problem = replace(
            base,
            needs=tuple(replace(g, disclosed=disclosed) for g in base.needs),
            protections=tuple(replace(g, disclosed=disclosed) for g in base.protections),
        )
        methods = {
            "scripted DETENTE": Detente(
                problem, scripted_agents(), settings=settings, search=ScriptedSearch(problem)
            ).run(),
            "Reference SQL Promotion": reference_promotion(problem, settings, ScriptedSearch(problem)),
        }
        for method, outcome in methods.items():
            yield {
                "method": method,
                "disclosed": disclosed,
                "lower": outcome.lower,
                "upper": outcome.best.cost,
                "released_cost": outcome.in_use.cost,
                **outcome.token_report(),
            }


if __name__ == "__main__":
    import json

    print(json.dumps(list(compare_shop()), indent=2))
