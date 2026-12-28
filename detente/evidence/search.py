"""Best-first search for pairs, and sharpening of the pairs that it finds."""

import heapq
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from detente.evidence.edits import EDITS, generator, invent_values, random_database
from detente.evidence.facts import Pair
from detente.model import Database, Definition, NeedingGoal, Problem, ProtectingGoal

_KEPT = 64  # candidates that stay in the queue, and attempts to invent values

Sides = tuple[Database, Database]


@dataclass(frozen=True)
class PairSearch:
    """Searches for two legal databases that look the same but need different answers.

    `short` and `long` are the numbers of candidates of the short and the long search, and
    `sharpen` is the number per definition when a pair is sharpened. A search starts from `starts`
    random databases with at most `rows` rows per table.
    """

    problem: Problem
    short: int = 200
    long: int = 4000
    sharpen: int = 40
    rows: int = 4
    starts: int = 8

    def refute(
        self,
        goal: NeedingGoal,
        seen: Collection[Definition],
        degree: int,
        seed: Hashable,
        thorough: bool = False,
        failed_on: Database | None = None,
    ) -> Pair | None:
        """A pair that refutes `degree` for an agent that sees `seen`, or none if no pair is found.

        The search is short unless it is `thorough`. `failed_on` is a database on which a recipe
        failed, from which the search then starts as well.
        """
        rng = generator(seed)
        starts = [random_database(self.problem.schema, self.rows, (seed, k)) for k in range(self.starts)]
        if failed_on is not None:
            starts.insert(0, failed_on)

        def refutes(sides: Sides) -> bool:
            return goal.degree_of(goal.least_error(*sides)) > degree

        candidates = self.long if thorough else self.short
        found = self._search(starts, seen, None, goal.least_error, refutes, candidates, rng)
        if found is None:
            return None
        start, sides = found
        if any(start.rows == real.rows for real in (self.problem.today, *self.problem.recent_days)):
            return self._without_real_values(goal, sides, seen, refutes, rng)
        return Pair(goal.name, *sides)

    def stays_uncertain(self, goal: ProtectingGoal, seen: Collection[Definition], degree: int, seed: Hashable) -> bool:
        """Whether a pair that looks like today's data to the audience protects the value at `degree`."""
        today = self.problem.today

        def protects(sides: Sides) -> bool:
            return goal.protects(goal.least_error(*sides), degree)

        rng = generator(seed)
        return self._search([today], seen, today, goal.least_error, protects, self.long, rng) is not None

    def sharpen_pair(self, goal: NeedingGoal, pair: Pair, catalog: Mapping[str, Definition], seed: Hashable) -> Pair:
        """Replaces a pair until fewer definitions tell it apart, cheapest first, while it refutes as much."""
        rng = generator(seed)
        degree = goal.degree_of(goal.least_error(pair.first, pair.second))

        def refutes_as_much(sides: Sides) -> bool:
            return goal.degree_of(goal.least_error(*sides)) >= degree

        apart = [d for d in catalog.values() if pair.told_apart_by(d)]
        for definition in sorted(apart, key=self.problem.prices.refresh):
            alike = [d for d in catalog.values() if not pair.told_apart_by(d)]
            if definition in alike:
                continue
            # Most edits fail at the new definition, so it is compared first.
            starts, hidden = [pair.first, pair.second], [definition, *alike]
            found = self._search(starts, hidden, None, goal.least_error, refutes_as_much, self.sharpen, rng)
            if found:
                pair = Pair(pair.goal, *found[1], shareable=pair.shareable)
        return pair

    def _search(
        self,
        starts: Sequence[Database],
        seen: Collection[Definition],
        like: Database | None,
        error: Callable[[Database, Database], float],
        enough: Callable[[Sides], bool],
        candidates: int,
        rng: np.random.Generator,
    ) -> tuple[Database, Sides] | None:
        """The first candidate that is enough, with the database from which it was derived."""
        queue = [(0.0, k, start, (start, start)) for k, start in enumerate(starts)]
        for number in range(len(starts), len(starts) + candidates):
            # Every other edit starts from the best candidate, the rest from any that is kept.
            _, _, start, sides = queue[0 if number % 2 else rng.integers(len(queue))]
            edited = _edit(*sides, rng)
            if edited is None or not _look_alike(edited, seen, like):
                continue
            if enough(edited):
                return start, edited
            heapq.heappush(queue, (-error(*edited), number, start, edited))
            if len(queue) > 2 * _KEPT:
                queue = heapq.nsmallest(_KEPT, queue)
        return None

    def _without_real_values(
        self,
        goal: NeedingGoal,
        sides: Sides,
        seen: Collection[Definition],
        refutes: Callable[[Sides], bool],
        rng: np.random.Generator,
    ) -> Pair:
        for _ in range(_KEPT):
            invented = invent_values(*sides, rng)
            if invented and _look_alike(invented, seen, None) and refutes(invented):
                return Pair(goal.name, *invented)
        return Pair(goal.name, *sides, shareable=False)


def _look_alike(sides: Sides, definitions: Collection[Definition], like: Database | None) -> bool:
    """Whether both databases are legal and the definitions agree on them (and on `like`, if given)."""
    first, second = sides
    others = (second,) if like is None else (first, second)
    for definition in definitions:
        answer = (like or first).answer(definition.sql)
        if answer is None or not all(d.answer(definition.sql) == answer for d in others):
            return False
    return first.legal() and second.legal()


def _edit(first: Database, second: Database, rng: np.random.Generator) -> Sides | None:
    """One to three random edits of one or both databases."""
    sides = [first, second]
    for _ in range(int(rng.integers(1, 4))):
        side, edit = int(rng.integers(2)), EDITS[rng.integers(len(EDITS))]
        changed = edit(sides[side], rng)
        if changed is None:
            return None
        sides[side] = changed
    return sides[0], sides[1]
