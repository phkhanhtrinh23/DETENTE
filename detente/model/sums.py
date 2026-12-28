"""Linear descriptions of goals and definitions that are sums."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from detente.model.database import Database
from detente.model.definitions import Definition


@dataclass(frozen=True)
class SumColumn:
    """The column of a definition that holds a sum, and the weight of every amount in it."""

    column: str
    weights: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class SumModel:
    """A goal and definitions as weighted sums of the same real amounts.

    For a needing goal, the amounts are those of one key of its answer, and definitions have
    one row per key. For a protecting goal, they are all amounts of today's data, whose values
    `today` gives, and every definition lists its rows in `offered`. Legal amounts satisfy
    `matrix @ x <= limits` and lie between `lowest` and `highest`. `database` builds a
    database with given amounts, so that a pair can be checked by running it.

    All amounts need finite bounds, and recipes are proved for amounts within them. A goal with
    keys that no visible definition shows needs `questions`.
    Definitions are described one by one. After a definition has changed, its old description no
    longer applies, and the linear programs ignore it.
    """

    weights: tuple[float, ...]
    lowest: tuple[float, ...]
    highest: tuple[float, ...]
    database: Callable[[Sequence[float]], Database]
    columns: Mapping[Definition, SumColumn] | None = None
    offered: Mapping[Definition, np.ndarray] | None = None
    today: tuple[float, ...] | None = None
    matrix: np.ndarray | None = None
    limits: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not np.isfinite([*self.lowest, *self.highest]).all():
            raise ValueError("all amounts of a sum need finite bounds")
