"""Distances between answers, and the least error of two right answers."""

import math
from collections.abc import Sequence
from numbers import Real
from typing import Any

from detente.model.database import Relation, observation_key

Answer = dict[tuple[Any, ...], tuple[Any, ...]]


def _cell(value: Any) -> Any:
    # Scalar numbers retain the goal's error metric. Nested cells compare exactly.
    return observation_key(value) if isinstance(value, (list, tuple, dict)) else value


def as_answer(relation: Relation, keys: Sequence[str]) -> Answer:
    """The rows of a relation by their keys. Other columns hold the values, in order."""
    columns = [c.lower() for c in relation.columns]
    missing = [k for k in keys if k.lower() not in columns]
    if missing:
        raise ValueError(f"the answer has no column {missing[0]!r}")
    at = [columns.index(k.lower()) for k in keys]
    rest = [i for i in range(len(columns)) if i not in at]
    answer = {tuple(_cell(row[i]) for i in at): tuple(_cell(row[i]) for i in rest) for row in relation.rows}
    if len(answer) < len(relation.rows):
        raise ValueError("the answer has several rows for one key")
    return answer


def distance(given: Answer, right: Answer, relative: bool) -> float:
    """The error of a given answer: the largest one over all cells."""
    return _largest(given, right, lambda g, r: _cell_error(g, r, relative))


def least_error(first: Answer, second: Answer, relative: bool) -> float:
    """How well a single answer can serve two databases with these right answers."""
    return _largest(first, second, lambda a, b: _cell_least_error(a, b, relative))


def _largest(first: Answer, second: Answer, error) -> float:
    worst = 0.0
    for key in first.keys() | second.keys():
        a, b = first.get(key), second.get(key)
        width = len(a if a is not None else b)
        a, b = a or (None,) * width, b or (None,) * width
        if len(a) != len(b):
            return math.inf
        for x, y in zip(a, b, strict=True):
            cell = error(x, y)
            worst = max(worst, math.inf if math.isnan(cell) else cell)
    return worst


def _pair(a: Any, b: Any) -> tuple[Any, Any]:
    # A missing row or value counts as zero next to a number, and as empty text next to a text.
    empty = 0.0 if isinstance(a, Real) or isinstance(b, Real) else ""
    return (empty if a is None else a), (empty if b is None else b)


def _cell_error(given: Any, right: Any, relative: bool) -> float:
    given, right = _pair(given, right)
    if given == right:
        return 0.0
    if not (isinstance(given, Real) and isinstance(right, Real)):
        return math.inf
    if not relative:
        return abs(given - right)
    return abs(given - right) / abs(right) if right else math.inf


def _cell_least_error(a: Any, b: Any, relative: bool) -> float:
    a, b = _pair(a, b)
    if a == b:
        return 0.0
    if not (isinstance(a, Real) and isinstance(b, Real)):
        return math.inf
    return abs(a - b) / ((abs(a) + abs(b)) if relative else 2)
