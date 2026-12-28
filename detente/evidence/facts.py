"""Pairs, leaks and doubts, and the facts that they impose on the layers."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from detente.model import Database, Definition, NeedingGoal


@dataclass(frozen=True)
class Fact:
    """Show a definition of `show`, hide one of `hide`, or weaken the goal at least to `degree`."""

    goal: str
    show: frozenset[str]
    hide: frozenset[str]
    degree: int


@dataclass(frozen=True, eq=False)
class Pair:
    """Two databases that a target cannot tell apart, but whose right answers are far apart.

    `shareable` is false if the pair may hold values of the company's data, so that only the
    resulting fact may leave the owner of the data.
    """

    goal: str
    first: Database
    second: Database
    shareable: bool = True

    def told_apart_by(self, definition: Definition) -> bool:
        return self.first.answer(definition.sql) != self.second.answer(definition.sql)

    def fact(self, goal: NeedingGoal, catalog: Mapping[str, Definition]) -> Fact:
        """The fact that the pair imposes with the definitions known now."""
        show = frozenset(name for name, d in catalog.items() if self.told_apart_by(d))
        return Fact(self.goal, show, frozenset(), goal.degree_of(goal.least_error(self.first, self.second)))


@dataclass(frozen=True)
class Leak:
    """Definitions from which an audience can compute a protected value too closely.

    `degree` is the first degree that tolerates the leak.
    """

    goal: str
    definitions: frozenset[str]
    degree: int

    def fact(self) -> Fact:
        return Fact(self.goal, frozenset(), self.definitions, self.degree)


@dataclass(frozen=True)
class Doubt:
    """A question that nobody could settle: can a goal hold at `degree` if its readers see `seen`?

    A doubt keeps the question from being asked again, but never counts as evidence.
    """

    goal: str
    seen: frozenset[str]
    degree: int
    protecting: bool

    def fact(self, catalog: Iterable[str]) -> Fact:
        if self.protecting:
            return Fact(self.goal, frozenset(), self.seen, self.degree + 1)
        return Fact(self.goal, frozenset(catalog) - self.seen, frozenset(), self.degree + 1)


@dataclass(frozen=True)
class SafeView:
    """Definitions that an audience may see together, since a pair shows the value stays uncertain."""

    goal: str
    definitions: frozenset[str]
    degree: int
