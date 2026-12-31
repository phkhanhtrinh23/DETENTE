"""Goals with their degrees and losses."""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from detente.model.answers import Answer, as_answer, distance, least_error
from detente.model.database import Database, Relation
from detente.model.definitions import QUESTIONS, Definition, Recipe

if TYPE_CHECKING:
    from detente.model.sums import SumModel


def within_bound(error: float | Fraction, bound: float | Fraction) -> bool:
    """Goal thresholds use no solver slack, including for exact answers."""
    return error <= bound


@dataclass(frozen=True)
class Degree:
    """A bound that a goal accepts, and the loss of its owner if the goal is set to it.

    The bound is an accepted error for a needing goal, and the uncertainty `t` for a
    protecting one. In the last degree of a goal, which gives it up, the bound is ignored.
    """

    bound: float
    loss: float


def _check_degrees(name: str, degrees: tuple[Degree, ...]) -> None:
    losses = [d.loss for d in degrees]
    if len(degrees) < 2 or losses[0] != 0 or losses != sorted(losses):
        raise ValueError(f"goal {name!r} needs two or more degrees, with losses that start at 0 and do not fall")


@dataclass(frozen=True)
class NeedingGoal:
    """A goal that asks for the answers to a family of questions.

    `reference` is the approved query over the base tables. Its `keys` identify a row, and
    `questions` optionally lists the keys that are asked, which a recipe may read as a table.
    """

    name: str
    reference: str
    keys: tuple[str, ...]
    degrees: tuple[Degree, ...]
    relative: bool = True
    questions: tuple[tuple[Any, ...], ...] = ()
    description: str = ""
    disclosed: bool = False
    sums: "SumModel | None" = None

    def __post_init__(self) -> None:
        _check_degrees(self.name, self.degrees)

    @property
    def given_up(self) -> int:
        return len(self.degrees) - 1

    def right_answer(self, database: Database) -> Answer:
        return as_answer(database.query(self.reference), self.keys)

    def error(self, recipe: Recipe, definitions: dict[str, Definition], database: Database) -> float | Fraction:
        """The error of a recipe on one database. Raises if the recipe cannot run."""
        offered = {name: definitions[name].sql for name in recipe.reads}
        extra = {QUESTIONS: Relation(self.keys, self.questions)} if self.questions else {}
        given = as_answer(database.run(recipe.program, offered, extra), self.keys)
        return distance(given, self.right_answer(database), self.relative)

    def least_error(self, first: Database, second: Database) -> float | Fraction:
        return least_error(self.right_answer(first), self.right_answer(second), self.relative)

    def degree_of(self, error: float | Fraction) -> int:
        """The first degree that tolerates an error."""
        kept = range(self.given_up)
        return next((r for r in kept if within_bound(error, self.degrees[r].bound)), self.given_up)


@dataclass(frozen=True)
class ProtectingGoal:
    """A goal that keeps a value uncertain for an audience that may pool what it sees.

    `value` is a query over the base tables that returns one number. The bounds of the
    degrees fall along the list. `known` holds what the audience knows whatever the layer
    offers, e.g., definitions whose earlier answers it may have copied.
    """

    name: str
    value: str
    audience: frozenset[str]
    degrees: tuple[Degree, ...]
    known: tuple[Definition, ...] = ()
    relative: bool = False
    description: str = ""
    disclosed: bool = False
    sums: "SumModel | None" = None

    def __post_init__(self) -> None:
        _check_degrees(self.name, self.degrees)

    @property
    def given_up(self) -> int:
        return len(self.degrees) - 1

    def least_error(self, first: Database, second: Database) -> float | Fraction:
        values = [as_answer(d.query(self.value), ()) for d in (first, second)]
        return least_error(values[0], values[1], self.relative)

    def protects(self, error: float | Fraction, degree: int) -> bool:
        """Whether a pair with this least error leaves the value uncertain enough."""
        return degree == self.given_up or not within_bound(error, self.degrees[degree].bound)
