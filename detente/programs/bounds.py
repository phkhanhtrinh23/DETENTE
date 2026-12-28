"""`Lower` bounds the least cost, and `Target` proposes the next layers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from detente.evidence.facts import Fact
from detente.model import Definition, Placement, Problem, ProtectingGoal
from detente.programs.linear import LinearProgram

TIME_LIMIT = 60.0  # seconds per program


@dataclass(frozen=True)
class Target:
    """Layers and one degree per goal, with a lower bound on the cost of this choice."""

    placement: Placement
    degrees: Mapping[str, int]
    cost: float


def lower_bound(problem: Problem, catalog: Mapping[str, Definition], facts: Sequence[Fact]) -> float:
    """The bound L: no recipes over the catalog can serve the goals for less."""
    return target(problem, catalog, facts).cost


def target(problem: Problem, catalog: Mapping[str, Definition], facts: Sequence[Fact]) -> Target:
    """The cheapest layers and degrees that agree with all facts, where doubts count as facts."""
    program, _ = _program(problem, catalog, facts)
    for goal in (*problem.needs, *problem.protections):
        degrees = range(len(goal.degrees))
        program.at_least([(("degree", goal.name, r), 1) for r in degrees], 1)
    chosen, bound = program.solve_whole(TIME_LIMIT)
    placement = frozenset(name[1:] for name in chosen if name[0] == "offer")
    degrees = {
        goal.name: max(r for r in range(len(goal.degrees)) if ("degree", goal.name, r) in chosen)
        for goal in (*problem.needs, *problem.protections)
    }
    return Target(placement, degrees, bound)


def worth_of_facts(
    problem: Problem, catalog: Mapping[str, Definition], facts: Sequence[Fact]
) -> tuple[float, list[float]]:
    """The value L' of the linear relaxation of `Lower`, and the worth of every fact in it."""
    # That every goal has one degree need not be demanded, since its first degree is free.
    program, rows = _program(problem, catalog, facts)
    value, duals = program.solve_relaxed()
    return value, [float(duals[row]) for row in rows]


def _program(
    problem: Problem, catalog: Mapping[str, Definition], facts: Sequence[Fact]
) -> tuple[LinearProgram, list[int]]:
    """The program of `Lower`, and the numbers of the constraints that hold the facts."""
    program = LinearProgram()
    goals = {g.name: g for g in (*problem.needs, *problem.protections)}
    add_placement(program, problem, catalog)
    for goal in goals.values():
        for r, degree in enumerate(goal.degrees):
            program.variable(("degree", goal.name, r), degree.loss)
        for name in catalog:
            program.variable(("sees", goal.name, name))
            _link(program, problem, goal, name)
    rows = []
    for fact in facts:
        last = len(goals[fact.goal].degrees)
        shown = [(("sees", fact.goal, o), 1) for o in fact.show if o in catalog]
        hidden = [(("sees", fact.goal, o), -1) for o in fact.hide]
        weaker = [(("degree", fact.goal, r), 1) for r in range(fact.degree, last)]
        rows.append(program.at_least([*shown, *hidden, *weaker], 1 - len(hidden)))
    return program, rows


def add_placement(program: LinearProgram, problem: Problem, catalog: Mapping[str, Definition]) -> None:
    """Variables for refreshed definitions and for the levels at which they are offered."""
    for name, definition in catalog.items():
        program.variable(("refresh", name), problem.prices.refresh(definition))
        for level in problem.levels:
            program.variable(("offer", name, level), problem.prices.offer(definition, level))
            program.at_least([(("refresh", name), 1), (("offer", name, level), -1)], 0)


def _link(program: LinearProgram, problem: Problem, goal, name: str) -> None:
    """Connects what the readers of a goal see with what is offered."""
    levels = problem.levels_of(goal)
    sees, refresh = ("sees", goal.name, name), ("refresh", name)
    if isinstance(goal, ProtectingGoal):
        for level in levels:
            program.at_least([(sees, 1), (("offer", name, level), -1)], 0)
        if len(levels) == len(problem.levels):
            program.at_least([(sees, 1), (refresh, -1)], 0)
    else:
        program.at_least([*((("offer", name, level), 1) for level in levels), (sees, -1)], 0)
        # Implied for whole numbers, but it makes the relaxation tighter.
        program.at_least([(refresh, 1), (sees, -1)], 0)
