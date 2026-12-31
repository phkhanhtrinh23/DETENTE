"""Tests of recipes on today's data, random legal databases, and the pairs of their goals."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from detente.evidence.edits import random_database
from detente.evidence.facts import Pair
from detente.model import Database, Definition, NeedingGoal, Problem, Recipe
from detente.model.database import observation_key
from detente.model.definitions import recipe_from_sql


@dataclass(frozen=True)
class CheckedRecipe:
    """A recipe with the strictest degree that it passes. `failed_on` is a database on which it
    exceeds the next stricter degree, and `problem` says what is wrong if it cannot run."""

    recipe: Recipe
    degree: int
    failed_on: Database | None = None
    problem: str = ""


class RecipeTests:
    """The databases on which every recipe of a goal is run."""

    def __init__(self, problem: Problem, random_databases: int, rows: int, seed: int):
        self._problem = problem
        self._common = [problem.today]
        self._common += [random_database(problem.schema, rows, (seed, k)) for k in range(random_databases)]
        self._pairs: dict[str, list[Pair]] = {g.name: [] for g in problem.needs}
        self._days: dict[str, list[Database]] = {g.name: [] for g in problem.needs}
        self._errors: dict[tuple, float | Fraction | str] = {}

    def add_pair(self, pair: Pair) -> None:
        self._pairs[pair.goal].append(pair)

    def add_day(self, goal: str, day: Database) -> None:
        """Adds a day of the last period on which a recipe of the goal failed."""
        self._days[goal].append(day)

    def databases(self, goal: str) -> Iterable[Database]:
        yield from self._common
        yield from self._days[goal]
        for pair in self._pairs[goal]:
            yield from (pair.first, pair.second)

    def check(self, goal: NeedingGoal, recipe: Recipe, definitions: Mapping[str, Definition]) -> CheckedRecipe:
        """The strictest degree at which the recipe passes all tests."""
        degree, failed_on = 0, None
        for database in self.databases(goal.name):
            error = self._error(goal, recipe, definitions, database)
            if isinstance(error, str):
                return CheckedRecipe(recipe, goal.given_up, database, error)
            reached = goal.degree_of(error)
            if reached > degree:
                degree, failed_on = reached, database
                if degree == goal.given_up:
                    break
        return CheckedRecipe(recipe, degree, failed_on, _explain(degree, goal))

    def degree_on(
        self, goal: NeedingGoal, recipe: Recipe, definitions: Mapping[str, Definition], database: Database
    ) -> int:
        """The strictest degree that the recipe reaches on one database."""
        error = self._error(goal, recipe, definitions, database)
        return goal.given_up if isinstance(error, str) else goal.degree_of(error)

    def _error(
        self, goal: NeedingGoal, recipe: Recipe, definitions: Mapping[str, Definition], database: Database
    ) -> float | Fraction | str:
        """The error of a recipe, or why it cannot run. Known errors are not computed again."""
        read = frozenset((name, definitions[name].sql) for name in recipe.reads)
        # The same goal name may be reused with a new reference, metric or question set.
        spec = (goal.reference, goal.keys, goal.relative, observation_key(goal.questions))
        key = (spec, recipe, read, database)
        if key not in self._errors:
            try:
                self._errors[key] = goal.error(recipe, definitions, database)
            except ValueError as reason:
                self._errors[key] = str(reason)
        return self._errors[key]

    def check_sql(self, goal: NeedingGoal, sql: str, definitions: Mapping[str, Definition]) -> CheckedRecipe | None:
        """The same for a query of an agent; none if it reads what the agent does not see."""
        try:
            return self.check(goal, recipe_from_sql(goal.name, sql, definitions), definitions)
        except ValueError:
            return None


def _explain(degree: int, goal: NeedingGoal) -> str:
    if degree == 0:
        return ""
    bound = goal.degrees[degree - 1].bound
    return f"the error exceeds {bound:g} on a legal database" if math.isfinite(bound) else ""
