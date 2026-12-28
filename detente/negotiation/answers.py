"""Reach or refute: every goal answers whether it can hold under a target."""

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

from detente.evidence.facts import Doubt, Pair
from detente.evidence.protection import check_protection
from detente.evidence.search import PairSearch
from detente.evidence.sums import refute_or_solve
from detente.model import NeedingGoal, Problem, Recipe
from detente.negotiation.agents import Agent, Question
from detente.negotiation.memory import Memories
from detente.programs import Target


class Answerer:
    """Settles the questions of a target, with a call to an agent only as the last resort."""

    def __init__(self, problem: Problem, memories: Memories, search: PairSearch, agents: Mapping[str, Agent]):
        self._problem = problem
        self._memories = memories
        self._search = search
        self._agents = agents

    def answer(self, target: Target, seed: tuple) -> dict[str, str]:
        """How every goal that the target keeps was settled: by a recipe, a pair, or a doubt."""
        outcome: dict[str, str] = {}
        open_questions: list[Question] = []
        for k, goal in enumerate(self._problem.needs):
            degree = target.degrees[goal.name]
            if degree == goal.given_up:
                continue
            seen = self._problem.seen(target.placement, goal)
            if self._memories.reaches(goal.name, seen, degree):
                outcome[goal.name] = "recipe"
                continue
            settled = self._search_briefly(goal, seen, degree, (*seed, k))
            if settled:
                outcome[goal.name] = settled
            else:
                open_questions.append(self._question(goal, seen, degree))
        for question, queries in zip(open_questions, self._ask(open_questions), strict=True):
            outcome[question.goal.name] = self._judge(question, queries, seed)
        for k, goal in enumerate(self._problem.protections):
            degree = target.degrees[goal.name]
            if degree != goal.given_up:
                seen = self._problem.seen(target.placement, goal)
                outcome[goal.name] = self._protect(goal, seen, degree, (*seed, k))
        return outcome

    def _search_briefly(self, goal: NeedingGoal, seen: frozenset[str], degree: int, seed: tuple) -> str | None:
        catalog = self._memories.catalog
        visible = [catalog[name] for name in sorted(seen)]
        solved = refute_or_solve(goal, visible, degree)
        if isinstance(solved, Recipe):
            checked = self._memories.tests.check(goal, solved, catalog)
            self._memories.add_recipe(checked)
            if checked.degree <= degree:
                return "recipe"
        elif solved is not None:
            pair = Pair(goal.name, *(goal.sums.database(x) for x in solved))
            if self._refutes(pair, goal, seen, degree):
                return self._store(goal, pair, seed)
        pair = self._search.refute(goal, visible, degree, seed)
        return self._store(goal, pair, seed) if pair else None

    def _refutes(self, pair: Pair, goal: NeedingGoal, seen: frozenset[str], degree: int) -> bool:
        # Amounts of a linear program may have to be rounded, so the pair is checked by running it.
        legal = pair.first.legal() and pair.second.legal()
        alike = not any(pair.told_apart_by(self._memories.catalog[name]) for name in seen)
        return legal and alike and goal.degree_of(goal.least_error(pair.first, pair.second)) > degree

    def _store(self, goal: NeedingGoal, pair: Pair, seed: tuple) -> str:
        self._memories.add_pair(self._search.sharpen_pair(goal, pair, self._memories.catalog, seed))
        return "pair"

    def _question(self, goal: NeedingGoal, seen: frozenset[str], degree: int) -> Question:
        visible = tuple(self._memories.catalog[name] for name in sorted(seen))
        recipes = tuple(r.recipe for r in self._memories.recipes if r.recipe.goal == goal.name)
        pairs = tuple(p for p in self._memories.pairs if p.goal == goal.name)
        return Question(goal, degree, visible, recipes, pairs)

    def _ask(self, questions: Sequence[Question]) -> list[Sequence[str]]:
        if not questions:
            return []
        with ThreadPoolExecutor(len(questions)) as pool:
            return list(pool.map(lambda q: self._agents[q.goal.name].write_recipes(q), questions))

    def _judge(self, question: Question, queries: Sequence[str], seed: tuple) -> str:
        """Checks the recipes of an agent, and searches longer for a pair if all fail."""
        goal, degree = question.goal, question.degree
        visible = {d.name: d for d in question.visible}
        failed_on = None
        for sql in queries:
            checked = self._memories.tests.check_sql(goal, sql, visible)
            if checked is None:
                continue
            self._memories.add_recipe(checked)
            if checked.degree <= degree:
                return "recipe"
            failed_on = checked.failed_on
        pair = self._search.refute(goal, question.visible, degree, seed, thorough=True, failed_on=failed_on)
        if pair:
            return self._store(goal, pair, seed)
        self._memories.add_verdict(Doubt(goal.name, frozenset(visible), degree, protecting=False))
        return "doubt"

    def _protect(self, goal, seen: frozenset[str], degree: int, seed: tuple) -> str:
        if self._memories.protects(goal.name, seen, degree):
            return "pair"
        verdict = check_protection(self._search, goal, self._memories.catalog, seen, degree, seed)
        self._memories.add_verdict(verdict)
        return {"SafeView": "pair", "Leak": "leak", "Doubt": "doubt"}[type(verdict).__name__]
