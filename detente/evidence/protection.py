"""Checks of protecting goals: a pair keeps a value uncertain, a leak gives it away."""

from collections.abc import Collection, Hashable, Mapping

from detente.evidence.facts import Doubt, Leak, SafeView
from detente.evidence.search import PairSearch
from detente.evidence.sums import certified_range, value_range
from detente.model import Definition, Problem, ProtectingGoal, least_error
from detente.model.definitions import copied_table, tables_read


def known_leak(problem: Problem, goal: ProtectingGoal, seen: Collection[Definition]) -> Leak | None:
    """A proved leak from some of the definitions, if one is known without a search.

    A program computes the value if all tables that it depends on are offered unchanged. For
    sums, linear programs give the exact range that the offered answers leave.
    """
    copies = {copied_table(d, problem.schema): d for d in seen}
    needed = tables_read(goal.value)
    if needed <= copies.keys():
        return _leak(goal, [copies[t] for t in needed], goal.given_up)
    return _leak_of_sums(goal, seen)


def _leak(goal: ProtectingGoal, used: Collection[Definition], degree: int) -> Leak:
    # Hiding what the audience knows anyway does not help.
    return Leak(goal.name, frozenset(d.name for d in used if d not in goal.known), degree)


def check_protection(
    search: PairSearch,
    goal: ProtectingGoal,
    catalog: Mapping[str, Definition],
    names: frozenset[str],
    degree: int,
    seed: Hashable,
) -> SafeView | Leak | Doubt:
    """Whether the value stays uncertain at `degree` if the audience sees the named definitions."""
    seen = [*goal.known, *(catalog[name] for name in sorted(names) if catalog[name] not in goal.known)]
    leak = known_leak(search.problem, goal, seen)
    if leak is not None and leak.degree > degree:
        return leak
    if _sums_protect(search, goal, seen, degree) or search.stays_uncertain(goal, seen, degree, seed):
        return SafeView(goal.name, names, degree)
    return Doubt(goal.name, names, degree, protecting=True)


def _tolerating_degree(goal: ProtectingGoal, seen: Collection[Definition]) -> int:
    """The first degree that the range of the value satisfies, or 0 if the range is unknown."""
    ends = certified_range(goal, seen)
    if ends is None:
        return 0
    # The programs work with real amounts. Whole amounts can only have a smaller range.
    least, largest = ({(): (value,)} for value in ends)
    error = least_error(least, largest, goal.relative)
    return next(r for r in range(goal.given_up + 1) if goal.protects(error, r))


def _leak_of_sums(goal: ProtectingGoal, seen: Collection[Definition]) -> Leak | None:
    if goal.sums is None:
        return None
    used = [d for d in seen if d in (goal.sums.offered or {})]
    degree = _tolerating_degree(goal, used)
    if degree == 0:
        return None
    # The fewer definitions a leak needs, the more its fact says.
    for definition in list(used):
        rest = [d for d in used if d != definition]
        if _tolerating_degree(goal, rest) >= degree:
            used = rest
    return _leak(goal, used, degree)


def _sums_protect(search: PairSearch, goal: ProtectingGoal, seen: Collection[Definition], degree: int) -> bool:
    ends = value_range(goal, seen)
    if ends is None:
        return False
    today = search.problem.today
    first, second = (goal.sums.database(x) for x in ends)
    alike = all(
        (reference := today.answer(o.sql)) is not None and first.answer(o.sql) == second.answer(o.sql) == reference
        for o in seen
    )
    legal = first.legal() and second.legal()
    return legal and alike and goal.protects(goal.least_error(first, second), degree)
