"""Linear programs that settle questions about sums (paper: Sums)."""

from collections.abc import Collection, Mapping

import numpy as np
from scipy.optimize import linprog

from detente.model import Definition, NeedingGoal, ProtectingGoal, Recipe, Relation
from detente.model.sums import SumColumn, SumModel

_SLACK = 1e-7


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
    bound, weights = goal.degrees[degree].bound, np.array(model.weights)
    low, high, limit = (1 + bound, 1 - bound, 0.0) if goal.relative else (1.0, 1.0, 2 * bound)
    # Largest violation of the degree over two legal vectors with the same offered answers.
    result = linprog(
        np.concatenate([low * weights, -high * weights]),
        A_ub=_twice(model),
        b_ub=None if model.matrix is None else np.tile(model.limits, 2),
        A_eq=np.hstack([views, -views]) if known else None,
        b_eq=np.zeros(len(known)) if known else None,
        bounds=list(zip(model.lowest, model.highest, strict=True)) * 2,
    )
    if result.status != 0:
        return None
    if -result.fun > limit + _SLACK:
        return result.x.reshape(2, -1)
    return Recipe(goal.name, _range_program(goal, model, known, bound), frozenset(known))


def value_range(goal: ProtectingGoal, seen: Collection[Definition]) -> tuple[np.ndarray, np.ndarray] | None:
    """Legal amounts with the least and the largest protected value that agree with today's answers.

    Only definitions that the model describes are used, so for others the range may be smaller.
    """
    model = goal.sums
    if model is None:
        return None
    views = [np.atleast_2d(model.offered[d]) for d in seen if d in (model.offered or {})]
    matrix = np.vstack(views) if views else None
    offered = None if matrix is None else matrix @ np.array(model.today)
    ends = [_extreme(model, sign, matrix, offered) for sign in (1, -1)]
    return None if ends[0] is None or ends[1] is None else (ends[0], ends[1])


def _may_be_negative(model: SumModel) -> bool:
    least = _extreme(model, 1, None, None)
    return least is None or float(np.dot(model.weights, least)) < -_SLACK


def _extreme(model: SumModel, sign: int, matrix: np.ndarray | None, offered: np.ndarray | None) -> np.ndarray | None:
    result = linprog(
        sign * np.array(model.weights),
        A_ub=model.matrix,
        b_ub=model.limits,
        A_eq=matrix,
        b_eq=offered,
        bounds=list(zip(model.lowest, model.highest, strict=True)),
    )
    return result.x if result.status == 0 else None


def _twice(model: SumModel) -> np.ndarray | None:
    if model.matrix is None:
        return None
    zero = np.zeros_like(model.matrix)
    return np.block([[model.matrix, zero], [zero, model.matrix]])


def _range_program(goal: NeedingGoal, model: SumModel, columns: Mapping[str, SumColumn], bound: float):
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
    goal: NeedingGoal, model: SumModel, columns: Mapping[str, SumColumn], sums: dict[str, float], bound: float
) -> float | None:
    matrix = np.array([c.weights for c in columns.values()]) if columns else None
    values = np.array([sums.get(name, 0.0) for name in columns]) if columns else None
    ends = [_extreme(model, sign, matrix, values) for sign in (1, -1)]
    if ends[0] is None or ends[1] is None:
        return None
    least, largest = (float(np.dot(model.weights, x)) for x in ends)
    return (1 + bound) * least if goal.relative else (least + largest) / 2
