"""Distances between answers, and the least error of two right answers."""

import math
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Real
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


def distance(given: Answer, right: Answer, relative: bool) -> float | Fraction:
    """The error of a given answer: the largest one over all cells."""
    return _largest(given, right, lambda g, r: _compare(g, r, relative, shared=False))


def least_error(first: Answer, second: Answer, relative: bool) -> float | Fraction:
    """How well a single answer can serve two databases with these right answers."""
    return _largest(first, second, lambda a, b: _compare(a, b, relative, shared=True))


def _largest(first: Answer, second: Answer, error) -> float | Fraction:
    worst = 0.0
    for key in first.keys() | second.keys():
        a, b = first.get(key), second.get(key)
        width = len(a if a is not None else b)
        if width == 0 and (a is None or b is None):
            return math.inf  # a key-only answer denotes a set
        a, b = a if a is not None else (None,) * width, b if b is not None else (None,) * width
        if len(a) != len(b):
            return math.inf
        for x, y in zip(a, b, strict=True):
            worst = max(worst, error(x, y))
    return worst


def _exact(value: Any) -> Any:
    """Keep finite values exact even when one operand is a DOUBLE and the other an integer."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, (Real, Decimal)):
        if isinstance(value, float) and not math.isfinite(value):
            return value
        if isinstance(value, Decimal) and not value.is_finite():
            return float(value)
        return Fraction(value)
    return value


def _compare(a: Any, b: Any, relative: bool, shared: bool) -> float | Fraction:
    a, b = _exact(a), _exact(b)
    # Missing values retain the numeric zero / empty text convention.
    empty = Fraction(0) if isinstance(a, Real) or isinstance(b, Real) else ""
    a, b = (empty if a is None else a), (empty if b is None else b)
    if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
        return 0.0
    if not isinstance(a, Fraction) or not isinstance(b, Fraction):
        return math.inf
    if not relative:
        return abs(a - b) / (2 if shared else 1)
    denominator = abs(a) + abs(b) if shared else abs(b)
    return abs(a - b) / denominator if denominator else math.inf
