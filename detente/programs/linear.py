"""A small builder for linear and integer programs with named variables."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix


class SolverError(RuntimeError):
    """A program that the solver could not finish."""


@dataclass
class LinearProgram:
    """Minimizes a cost over variables that are at least 0, under constraints `sum >= bound`."""

    costs: list[float] = field(default_factory=list)
    _index: dict[Hashable, int] = field(default_factory=dict)
    _entries: list[tuple[int, int, float]] = field(default_factory=list)
    _bounds: list[float] = field(default_factory=list)

    def variable(self, name: Hashable, cost: float = 0.0) -> None:
        self._index[name] = len(self.costs)
        self.costs.append(cost)

    def at_least(self, terms: Iterable[tuple[Hashable, float]], bound: float) -> int:
        """Adds a constraint and returns its number."""
        number = len(self._bounds)
        self._entries += [(number, self._index[name], weight) for name, weight in terms]
        self._bounds.append(bound)
        return number

    def _matrix(self) -> csr_matrix:
        rows, columns, weights = zip(*self._entries, strict=True) if self._entries else ((), (), ())
        return csr_matrix((weights, (rows, columns)), shape=(len(self._bounds), len(self.costs)))

    def solve_whole(self, time_limit: float) -> tuple[set[Hashable], float]:
        """The names of the variables that are 1 in a best 0-1 solution, and a lower bound on its cost."""
        constraints = LinearConstraint(self._matrix(), np.array(self._bounds), np.inf) if self._bounds else ()
        result = milp(
            self.costs,
            constraints=constraints,
            integrality=np.ones(len(self.costs)),
            bounds=Bounds(0, 1),
            options={"time_limit": time_limit, "mip_rel_gap": 0.0},
        )
        if result.x is None:
            raise SolverError(result.message)
        return {name for name, i in self._index.items() if result.x[i] > 0.5}, float(result.mip_dual_bound)

    def solve_relaxed(self) -> tuple[float, np.ndarray]:
        """The value of the linear relaxation, and the dual value of every constraint."""
        matrix = -self._matrix() if self._bounds else None
        result = linprog(self.costs, A_ub=matrix, b_ub=-np.array(self._bounds) if self._bounds else None)
        if result.status != 0:
            raise SolverError(result.message)
        duals = -result.ineqlin.marginals if self._bounds else np.zeros(0)
        return float(result.fun), np.maximum(duals, 0.0)
