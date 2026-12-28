"""The memories of all agents, and the facts and options that follow from them."""

from collections.abc import Collection

from detente.evidence.facts import Doubt, Fact, Leak, Pair, SafeView
from detente.evidence.recipes import CheckedRecipe, RecipeTests
from detente.model import Database, Definition, Problem
from detente.model.definitions import tables_read


class Memories:
    """Recipes and pairs of all agents, with the catalog, leaks, doubts, and safe views.

    Facts are derived from pairs whenever they are needed, so they stay right when the catalog
    grows or a definition changes.
    """

    def __init__(self, problem: Problem, tests: RecipeTests):
        self.problem = problem
        self.tests = tests
        self.catalog: dict[str, Definition] = {d.name: d for d in problem.definitions}
        self.recipes: list[CheckedRecipe] = []
        self.pairs: list[Pair] = []
        self.leaks: set[Leak] = set()
        self.doubts: set[Doubt] = set()
        self.safe: list[SafeView] = []

    def facts(self) -> list[Fact]:
        """One fact per pair, in the order of `pairs`, followed by those of the leaks."""
        of_pairs = [p.fact(self.problem.need(p.goal), self.catalog) for p in self.pairs]
        return of_pairs + [leak.fact() for leak in sorted(self.leaks, key=repr)]

    def constraints(self) -> list[Fact]:
        """The facts together with the doubts, as the target has to obey both."""
        return self.facts() + [d.fact(self.catalog) for d in sorted(self.doubts, key=repr)]

    def add_definition(self, definition: Definition) -> str | None:
        """Adds a definition to the catalog, or returns what is wrong with it."""
        known = {name.lower(): d for name, d in self.catalog.items()}.get(definition.name.lower())
        if known is not None:
            return None if known.sql == definition.sql else f"the name {definition.name!r} is taken"
        try:
            unknown = tables_read(definition.sql) - {t.name for t in self.problem.schema.tables}
            if unknown:
                return f"{definition.name!r} reads the unknown table {sorted(unknown)[0]!r}"
            self.problem.today.query(definition.sql)
        except ValueError as error:
            return f"{definition.name!r}: {error}"
        self.catalog[definition.name] = definition
        return None

    def add_recipe(self, checked: CheckedRecipe) -> None:
        """Keeps a recipe that reaches some degree, and deletes the doubts that it answers."""
        goal = self.problem.need(checked.recipe.goal)
        known = any(r.recipe == checked.recipe for r in self.recipes)
        if known or checked.degree == goal.given_up:
            return
        self.recipes.append(checked)
        self.doubts = {
            d
            for d in self.doubts
            if d.goal != goal.name or checked.degree > d.degree or not checked.recipe.reads <= d.seen
        }

    def add_pair(self, pair: Pair) -> None:
        """Stores a pair, and runs all recipes of its goal on it."""
        self.pairs.append(pair)
        self.tests.add_pair(pair)
        self.retest(pair.goal)

    def add_day(self, goal: str, day: Database) -> None:
        """Adds a day on which a recipe failed to the tests of its goal."""
        self.tests.add_day(goal, day)
        self.retest(goal)

    def retest(self, goal: str, reading: str | None = None) -> None:
        """Runs the recipes of a goal again, and moves or drops those that now fail."""
        kept = []
        for checked in self.recipes:
            recipe = checked.recipe
            if recipe.goal == goal and (reading is None or reading in recipe.reads):
                need = self.problem.need(goal)
                checked = self.tests.check(need, recipe, self.catalog)
                if checked.degree == need.given_up:
                    continue
            kept.append(checked)
        self.recipes = kept

    def reaches(self, goal: str, seen: Collection[str], degree: int) -> bool:
        """Whether a recipe in memory reaches the degree with the definitions seen."""
        seen = frozenset(seen)
        return any(r.recipe.goal == goal and r.degree <= degree and r.recipe.reads <= seen for r in self.recipes)

    def protects(self, goal: str, seen: Collection[str], degree: int) -> bool:
        """Whether the audience may see these definitions, as part of a view shown to be safe."""
        seen = frozenset(seen)
        return any(v.goal == goal and v.degree <= degree and seen <= v.definitions for v in self.safe)

    def add_verdict(self, verdict: SafeView | Leak | Doubt) -> None:
        """Stores the outcome of a check of a protecting goal."""
        if isinstance(verdict, SafeView):
            self.safe.append(verdict)
            self.doubts = {
                d
                for d in self.doubts
                if d.goal != verdict.goal or d.degree < verdict.degree or not d.seen <= verdict.definitions
            }
        elif isinstance(verdict, Leak):
            self.leaks.add(verdict)
        else:
            self.doubts.add(verdict)
