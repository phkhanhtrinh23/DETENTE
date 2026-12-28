"""What a new definition may save, and how the owners can divide the cost."""

from collections.abc import Sequence

from detente.evidence.facts import Fact, Pair
from detente.model import Definition, Problem
from detente.programs.bounds import TIME_LIMIT
from detente.programs.linear import LinearProgram


def net_worth(problem: Problem, definition: Definition, pairs: Sequence[Pair], worths: Sequence[float]) -> float:
    """The worth of the pairs that a new definition tells apart, less its costs, at its best levels.

    `worths` holds the worth of the fact of every pair. The result is 0 if no levels pay off.
    """
    program = LinearProgram()
    program.variable("refresh", problem.prices.refresh(definition))
    for level in problem.levels:
        program.variable(("offer", level), problem.prices.offer(definition, level))
        program.at_least([("refresh", 1), (("offer", level), -1)], 0)
    resolved = [k for k, (p, w) in enumerate(zip(pairs, worths, strict=False)) if w > 0 and p.told_apart_by(definition)]
    for k in resolved:
        program.variable(("resolved", k), -worths[k])
        shown = [(("offer", level), 1) for level in problem.levels_of(problem.need(pairs[k].goal))]
        program.at_least([*shown, (("resolved", k), -1)], 0)
    _, least = program.solve_whole(TIME_LIMIT)
    return max(0.0, -least)


def shares(problem: Problem, facts: Sequence[Fact], worths: Sequence[float]) -> dict[str, float]:
    """The share of every goal: the total worth of its pairs. Leaks do not add to it."""
    total = {g.name: 0.0 for g in (*problem.needs, *problem.protections)}
    for fact, worth in zip(facts, worths, strict=True):
        if not fact.hide:
            total[fact.goal] += worth
    return total
