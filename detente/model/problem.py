"""The problem: goals, levels, prices, and the layers in use today."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from detente.model.database import Database, Schema
from detente.model.definitions import Definition, Recipe
from detente.model.goals import NeedingGoal, ProtectingGoal

Placement = frozenset[tuple[str, str]]  # (definition, level): the definition is offered at the level


@dataclass(frozen=True)
class Prices:
    """Costs per period: of refreshing a definition, offering it at a level, and a recipe."""

    refresh: Callable[[Definition], float]
    offer: Callable[[Definition, str], float]
    recipe: Callable[[Recipe], float] = lambda recipe: 0.0


@dataclass(frozen=True)
class Problem:
    """Layers and memories under conflicting goals.

    Every needing goal has its own agent of the same name. `levels` maps a level to its
    agents and has to contain the level of all agents and every single agent.
    """

    schema: Schema
    today: Database
    needs: tuple[NeedingGoal, ...]
    protections: tuple[ProtectingGoal, ...]
    levels: Mapping[str, frozenset[str]]
    prices: Prices
    definitions: tuple[Definition, ...]
    placement: Placement
    recipes: tuple[Recipe, ...]
    recent_days: tuple[Database, ...] = field(default=())

    def __post_init__(self) -> None:
        agents = {g.name for g in self.needs}
        names = agents | {g.name for g in self.protections}
        if len(names) < len(self.needs) + len(self.protections):
            raise ValueError("two goals have the same name")
        for wanted in [frozenset(agents), *(frozenset([a]) for a in agents)]:
            if wanted not in self.levels.values():
                raise ValueError(f"no level holds exactly {sorted(wanted)}")
        for goal in self.protections:
            if not goal.audience <= agents:
                raise ValueError(f"the audience of {goal.name!r} contains an unknown agent")
        if not self.today.legal():
            raise ValueError("today's database violates a key, a range, a reference, or a constraint of the schema")

    def need(self, name: str) -> NeedingGoal:
        return next(g for g in self.needs if g.name == name)

    def readers(self, goal: NeedingGoal | ProtectingGoal) -> frozenset[str]:
        """The agents whose view matters to a goal: its own agent, or its audience."""
        return goal.audience if isinstance(goal, ProtectingGoal) else frozenset([goal.name])

    def levels_of(self, goal: NeedingGoal | ProtectingGoal) -> list[str]:
        """The levels at which a definition is seen by a reader of the goal."""
        return [v for v, agents in self.levels.items() if agents & self.readers(goal)]

    def seen(self, placement: Placement, goal: NeedingGoal | ProtectingGoal) -> frozenset[str]:
        """The definitions of the layer that the readers of a goal see together."""
        levels = set(self.levels_of(goal))
        return frozenset(name for name, level in placement if level in levels)
