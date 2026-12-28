"""Hand-made pairs of the running example, in place of a search."""

from detente.evidence import Pair
from detente.example import SCHEMA
from detente.model import Database


def orders(*rows):
    """A database of the example from (month, customer, sale, refund) tuples."""
    return Database(SCHEMA, {"orders": [(k + 1, *row) for k, row in enumerate(rows)]})


def _two(first, second):
    return orders(*first), orders(*second)


PAIRS = {
    "Finance": [_two([(1, "Ann", 100, 0)], [(1, "Ann", 90, 0)])],
    "Marketing": [
        _two([(1, "Ann", 100, 0)], [(1, "Ann", 90, 0)]),
        _two([(1, "Ann", 100, 20)], [(1, "Ann", 90, 10)]),
        _two([(1, "Ann", 100, 0)], [(1, "Ann", 50, 0), (1, "Bob", 50, 0)]),
    ],
    "Support": [
        _two([(1, "Ann", 100, 20)], [(1, "Ann", 100, 10)]),
        _two([(1, "Ann", 100, 20)], [(1, "Ann", 90, 10)]),
        _two([(1, "Ann", 100, 20), (1, "Bob", 100, 0)], [(1, "Ann", 100, 10), (1, "Bob", 100, 10)]),
    ],
    "Fraud": [
        _two([(1, "Ann", 100, 80)], []),
        _two([(1, "Ann", 100, 80), (1, "Bob", 100, 10)], [(1, "Ann", 100, 10), (1, "Bob", 100, 80)]),
        _two([(1, "Ann", 100, 39), (1, "Bob", 100, 1)], [(1, "Ann", 100, 1), (1, "Bob", 100, 39)]),
    ],
}
PRIVACY = _two([(1, "Ann", 100, 45), (1, "Bob", 100, 75)], [(1, "Ann", 100, 75), (1, "Bob", 100, 45)])


class ScriptedSearch:
    """Returns the first hand-made pair that answers a question."""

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
