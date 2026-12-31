"""Linear programs that settle questions about sums (paper: Sums)."""

from collections.abc import Collection, Mapping
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from detente.model import Definition, NeedingGoal, ProtectingGoal, Recipe, Relation
from detente.model.goals import within_bound
from detente.model.sums import SumColumn, SumModel

# Numerical feasibility is only a filter on candidates. It never relaxes a goal.
_FEASIBILITY = 1e-9


def _rational(value) -> Fraction:
    # A Fraction holding numpy integers would still overflow in intermediate products.
    return Fraction(value.item() if isinstance(value, np.generic) else value)


def _minimum(objective, bounds, matrix, limits, equalities, values):
    """Return a primal candidate and a verified lower bound on the minimum.

    Any nonpositive multipliers for <= constraints and unrestricted multipliers
    for equalities give a lower bound. Minimize the remaining linear expression
    over the box exactly, even when the solver's dual residual is nonzero.
    """
    costs = [_rational(c) for c in objective]
    try:
        result = linprog(
            np.asarray(costs, dtype=float),
            A_ub=matrix,
            b_ub=limits,
            A_eq=equalities,
            b_eq=values,
            bounds=bounds,
            options={"primal_feasibility_tolerance": _FEASIBILITY, "dual_feasibility_tolerance": _FEASIBILITY},
        )
    except (OverflowError, ValueError):
        return None
    if not result.success or not np.isfinite(result.x).all():
        return None
    if any(np.min(part.residual, initial=0) < -_FEASIBILITY for part in (result.lower, result.upper, result.ineqlin)):
        return None
    if np.max(np.abs(result.eqlin.residual), initial=0) > _FEASIBILITY:
        return None

    residual = costs.copy()
    offset = _rational(0)
    for rows, rhs, dual, inequality in (
        (matrix, limits, result.ineqlin.marginals, True),
        (equalities, values, result.eqlin.marginals, False),
    ):
        if rows is None:
            continue
        if not np.isfinite(dual).all():
            return None
        for row, limit, weight in zip(rows, rhs, dual, strict=True):
            multiplier = _rational(min(0.0, weight) if inequality else weight)
            offset += multiplier * _rational(limit)
            for i, coefficient in enumerate(row):
                residual[i] -= multiplier * _rational(coefficient)

    def certificate(scale):
        # Scaling the dual preserves multiplier signs. Nearby scales can
        # avoid loss of a tight bound when a reduced cost rounds below zero.
        total = scale * offset
        for c, r, (lo, hi) in zip(costs, residual, bounds, strict=True):
            reduced = c + scale * (r - c)
            total += reduced * _rational(lo if reduced >= 0 else hi)
        return total

    step = Fraction(1, 10**9)
    lower = max(certificate(scale) for scale in (1, 1 - step, 1 + step))
    return result.x, lower


def refute_or_solve(goal: NeedingGoal, seen: Collection[Definition], degree: int) -> np.ndarray | Recipe | None:
    """Two vectors of amounts that refute `degree`, or a recipe that reaches it.

    The vectors, as the rows of an array, are a pair for the definitions in `seen` that the
    model of the goal describes. Returns none if the goal has no such model, if a linear
    program fails, or if a sum with a relative error may be negative.
    """
    model = goal.sums
    if model is None:
        return None
    if goal.relative and _may_be_negative(model):
        return None
    known = {d.name: model.columns[d] for d in seen if d in (model.columns or {})}
    views = np.array([c.weights for c in known.values()]).reshape(len(known), len(model.weights))
    bound = _rational(goal.degrees[degree].bound)
    low, high, limit = (1 + bound, 1 - bound, 0) if goal.relative else (1, 1, 2 * bound)
    costs = [factor * _rational(w) for factor in (low, -high) for w in model.weights]
    solved = _minimum(
        costs,
        list(zip(model.lowest, model.highest, strict=True)) * 2,
        _twice(model),
        None if model.matrix is None else np.tile(model.limits, 2),
        np.hstack([views, -views]) if known else None,
        np.zeros(len(known)) if known else None,
    )
    if solved is None:
        return None
    candidate, lower = solved
    value = sum(c * _rational(x) for c, x in zip(costs, candidate, strict=True))
    if not within_bound(-value, limit):
        # The caller rechecks legality, observations and error on the actual databases.
        return candidate.reshape(2, -1)
    if not within_bound(-lower, limit):
        return None
    return Recipe(goal.name, _range_program(goal, model, known, bound), frozenset(known))


def value_range(goal: ProtectingGoal, seen: Collection[Definition]) -> tuple[np.ndarray, np.ndarray] | None:
    """Legal amounts with the least and the largest protected value that agree with today's answers.

    Only definitions that the model describes are used, so for others the range may be smaller.
    """
    ends = _protection_extremes(goal, seen)
    return None if ends is None else (ends[0][0], ends[1][0])


def certified_range(goal: ProtectingGoal, seen: Collection[Definition]) -> tuple[Fraction, Fraction] | None:
    """An outer interval for leak checks. The two primal points alone give an inner interval."""
    ends = _protection_extremes(goal, seen)
    if ends is None or ends[0][1] > -ends[1][1]:
        return None
    return ends[0][1], -ends[1][1]


def _protection_extremes(goal, seen):
    model = goal.sums
    if model is None:
        return None
    views = [np.atleast_2d(model.offered[d]) for d in seen if d in (model.offered or {})]
    matrix = np.vstack(views) if views else None
    offered = (
        None
        if matrix is None
        else [sum(_rational(c) * _rational(x) for c, x in zip(row, model.today, strict=True)) for row in matrix]
    )
    ends = [_extreme(model, sign, matrix, offered) for sign in (1, -1)]
    return None if ends[0] is None or ends[1] is None else ends


def _may_be_negative(model: SumModel) -> bool:
    least = _extreme(model, 1, None, None)
    return least is None or least[1] < 0


def _extreme(model, sign, matrix, offered):
    return _minimum(
        [sign * _rational(w) for w in model.weights],
        list(zip(model.lowest, model.highest, strict=True)),
        model.matrix,
        model.limits,
        matrix,
        offered,
    )


def _twice(model: SumModel) -> np.ndarray | None:
    if model.matrix is None:
        return None
    zero = np.zeros_like(model.matrix)
    return np.block([[model.matrix, zero], [zero, model.matrix]])


def _range_program(goal: NeedingGoal, model: SumModel, columns: Mapping[str, SumColumn], bound: Fraction):
    """A program that answers every key by a value that suits all right answers still possible."""

    def program(relations: Mapping[str, Relation]) -> Relation:
        offered: dict[tuple, dict[str, float]] = {}
        for name, described in columns.items():
            relation = relations[name]
            at = [relation.columns.index(k) for k in goal.keys]
            value = relation.columns.index(described.column)
            for row in relation.rows:
                offered.setdefault(tuple(row[i] for i in at), {})[name] = row[value] or 0.0
        asked = [()] if not goal.keys else goal.questions
        for key in asked:
            offered.setdefault(tuple(key), {})
        rows = [(*key, _answer(goal, model, columns, sums, bound)) for key, sums in offered.items()]
        return Relation((*goal.keys, "value"), tuple(rows))

    return program


def _answer(
    goal: NeedingGoal, model: SumModel, columns: Mapping[str, SumColumn], sums: dict[str, float], bound: Fraction
) -> Fraction:
    matrix = np.array([c.weights for c in columns.values()]) if columns else None
    values = [sums.get(name, 0.0) for name in columns] if columns else None
    ends = [_extreme(model, sign, matrix, values) for sign in (1, -1)]
    if ends[0] is None or ends[1] is None:
        raise ValueError("no certified sum range")
    least, largest = ends[0][1], -ends[1][1]
    if least > largest or (goal.relative and least < 0):
        raise ValueError("invalid sum range")
    answer = (1 + bound) * least if goal.relative else (least + largest) / 2
    for endpoint in (least, largest):
        if not within_bound(abs(answer - endpoint), bound * (endpoint if goal.relative else 1)):
            raise ValueError("sum range exceeds the goal bound")
    return answer
