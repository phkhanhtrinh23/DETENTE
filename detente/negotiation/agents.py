"""What the loop asks of agents, and what it shows them."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from detente.evidence.facts import Pair
from detente.model import Definition, NeedingGoal, ProtectingGoal, Recipe
from detente.programs import Release


@dataclass(frozen=True)
class Question:
    """Can the goal be reached at `degree` with the visible definitions?"""

    goal: NeedingGoal
    degree: int
    visible: tuple[Definition, ...]
    recipes: tuple[Recipe, ...]
    pairs: tuple[Pair, ...]


@dataclass(frozen=True)
class Proposal:
    """A definition that no solution uses yet, with its net worth when it was proposed."""

    definition: Definition
    net_worth: float


@dataclass(frozen=True)
class OfferView:
    """What an agent sees before a counter-offer. Recipes and goals of others are not shown."""

    goal: NeedingGoal
    catalog: Mapping[str, Definition]
    best: Release
    best_without_detail: Release
    pairs: tuple[tuple[Pair, float], ...]
    proposals: tuple[Proposal, ...]


@dataclass(frozen=True)
class PlanView:
    """What the planner sees: disclosed goals, the cheapest layers, and errors of its last plan."""

    needs: tuple[NeedingGoal, ...]
    protections: tuple[ProtectingGoal, ...]
    catalog: Mapping[str, Definition]
    best: Release
    errors: tuple[str, ...]


@dataclass(frozen=True)
class Offer:
    """A new definition, and optionally a recipe of the proposing agent that reads it."""

    definition: Definition
    recipe: str | None = None


@dataclass(frozen=True)
class Plan:
    """Definitions, and a recipe for every goal (name to SQL)."""

    definitions: Sequence[Definition] = ()
    recipes: Mapping[str, str] = field(default_factory=dict)


class Agent(Protocol):
    """The data agent of one needing goal."""

    def write_recipes(self, question: Question) -> Sequence[str]:
        """Queries over the visible definitions that may reach the goal, or none."""

    def counter_offers(self, view: OfferView) -> Sequence[Offer]:
        """New definitions, or extensions of those of others."""


class Planner(Protocol):
    """Proposes complete plans for all disclosed goals."""

    def plan(self, view: PlanView) -> Plan:
        """Definitions and a recipe for every disclosed goal."""
