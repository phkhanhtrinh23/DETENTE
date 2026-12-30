"""Database pairs and negotiation steps for the Table 3 example."""

from dataclasses import replace

from detente import Detente, Settings
from detente.evidence import Pair
from detente.example import CASE_A, CASE_B, SCHEMA, shop_agents, shop_problem
from detente.model import Database
from detente.programs.release import cost


def orders(*rows):
    """A database of the example from (month, customer, sale, refund) tuples."""
    return Database(SCHEMA, {"orders": [(k + 1, *row) for k, row in enumerate(rows)]})


def _two(first, second):
    return orders(*first), orders(*second)


PAIRS = {
    "Finance": [_two([(1, "Ann", 100, 0)], [(1, "Ann", 90, 0)])],
    "Marketing": [
        _two([(1, "Ann", 100, 0)], [(1, "Ann", 90, 0)]),
        _two([(1, "Ann", 100, 0)], [(1, "Ann", 50, 0), (1, "Bob", 50, 0)]),
        (CASE_A, CASE_B),
    ],
    "Support": [
        _two([(1, "Ann", 100, 20)], [(1, "Ann", 100, 0)]),
        _two([(1, "Ann", 100, 20), (1, "Bob", 100, 0)], [(1, "Ann", 100, 10), (1, "Bob", 100, 10)]),
        (CASE_A, CASE_B),
    ],
    "Fraud": [
        _two([(1, "Ann", 100, 80)], []),
        _two([(1, "Ann", 100, 80), (1, "Bob", 100, 10)], [(1, "Ann", 100, 10), (1, "Bob", 100, 80)]),
        (CASE_A, orders((1, "Ann", 100, 46), (1, "Bob", 60, 39), (1, "Cy", 50, 0))),
    ],
}
PRIVACY = PAIRS["Fraud"][-1]


class ShopPairSearch:
    """Check the database pairs listed for each goal and return the first counterexample."""

    def __init__(self, problem):
        self.problem = problem

    def refute(self, goal, seen, degree, seed, thorough=False, failed_on=None):
        for first, second in PAIRS[goal.name]:
            pair = Pair(goal.name, first, second)
            alike = not any(pair.told_apart_by(d) for d in seen)
            if alike and goal.degree_of(goal.least_error(first, second)) > degree:
                return pair
        return None

    def stays_uncertain(self, goal, seen, degree, seed):
        today = self.problem.today
        alike = all(d.answer(o.sql) == today.answer(o.sql) for d in PRIVACY for o in seen)
        return alike and goal.protects(goal.least_error(*PRIVACY), degree)

    def sharpen_pair(self, goal, pair, catalog, seed):
        return pair


class DefinitionsOnly:
    """Offers definitions without their recipes, as in the table of the paper."""

    def __init__(self, agent):
        self.write_recipes = agent.write_recipes
        self._offers = agent.counter_offers

    def counter_offers(self, view):
        return [replace(offer, recipe=None) for offer in self._offers(view)]


class _PaperLoop(Detente):
    def _target(self):
        """Break equal-cost ties in favor of domain levels when all facts still hold."""
        chosen = super()._target()
        domains = {"Finance": "Sales", "Marketing": "Sales", "Support": "Service", "Fraud": "Service"}
        placement = frozenset((name, domains.get(level, level)) for name, level in chosen.placement)
        if cost(self.problem, self.memories.catalog, placement, chosen.degrees, {}) != chosen.cost:
            return chosen
        goals = {g.name: g for g in (*self.problem.needs, *self.problem.protections)}
        for fact in self.memories.constraints():
            seen = self.problem.seen(placement, goals[fact.goal])
            if chosen.degrees[fact.goal] < fact.degree and not (seen & fact.show or fact.hide - seen):
                return chosen
        return replace(chosen, placement=placement)


def paper_trace():
    problem = shop_problem()
    agents = {name: DefinitionsOnly(agent) for name, agent in shop_agents().items()}
    return _PaperLoop(
        problem, agents, settings=Settings(random_databases=10, random_rows=5), search=ShopPairSearch(problem)
    ).run()
