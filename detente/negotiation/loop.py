"""The loop of DETENTE (paper: Algorithm 1)."""

import logging
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from detente.evidence.protection import check_protection
from detente.evidence.recipes import RecipeTests
from detente.evidence.search import PairSearch
from detente.model import Problem
from detente.negotiation.agents import Agent, OfferView, Planner, PlanView, Proposal
from detente.negotiation.answers import Answerer
from detente.negotiation.language_model import LanguageModelAgent, LanguageModelPlanner, Usage
from detente.negotiation.memory import Memories
from detente.negotiation.switching import failures, reopen
from detente.programs import Release, Target, lower_bound, net_worth, shares, target, upper_bound, worth_of_facts
from detente.programs.release import cost

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """Limits of the loop. Costs are in the unit of the prices."""

    least_gain: float = 2.0
    rounds: int = 8
    patience: int = 3  # rounds without a fall of either solution before the loop stops
    random_databases: int = 100
    random_rows: int = 8
    seed: int = 0


@dataclass(frozen=True)
class Round:
    """What happened in one round. `lower` is for the catalog at its start."""

    number: int
    target: Target
    lower: float
    upper: float
    upper_without_detail: float
    answers: Mapping[str, str]
    offers: tuple[str, ...]
    released: bool


@dataclass(frozen=True)
class Outcome:
    """The layers and recipes in use at the end, with the bounds on their cost."""

    in_use: Release
    best: Release
    lower: float
    shares: Mapping[str, float]
    memories: Memories
    rounds: tuple[Round, ...]
    usage: tuple[Usage, ...]
    agent_tokens: Mapping[str, int]
    overshoot: Mapping[str, int]

    @property
    def group_tokens(self):
        return sum(call.total for call in self.usage)

    def token_report(self):
        """JSON-ready usage for a single method and group, including rejected calls."""
        return {
            "group_tokens": self.group_tokens,
            "agent_tokens": dict(self.agent_tokens),
            "overshoot": dict(self.overshoot),
            "calls": [asdict(c) for c in self.usage],
        }


def _check_bounds(lower: float, upper: Release):
    if not lower <= upper.cost + 1e-9:
        raise RuntimeError(f"Inconsistent bounds: lower {lower}, upper {upper.cost}")


class Detente:
    """Lets layers and memories evolve together until no change pays off."""

    def __init__(
        self,
        problem: Problem,
        agents: Mapping[str, Agent],
        planner: Planner | None = None,
        settings: Settings | None = None,
        search: PairSearch | None = None,
    ):
        self.problem = problem
        self.settings = settings or Settings()
        tests = RecipeTests(problem, self.settings.random_databases, self.settings.random_rows, self.settings.seed)
        self.memories = Memories(problem, tests)
        self._agents = agents
        self._planner = planner
        clients = [a for a in agents.values() if isinstance(a, LanguageModelAgent)]
        if len({id(a) for a in clients}) != len(clients) or any(a._client.calls or a._client.used for a in clients):
            raise ValueError("use a fresh language model agent per goal and run")
        if isinstance(planner, LanguageModelPlanner):
            if planner._client.calls:
                raise ValueError("use a fresh planner per run")
            planner.bind(agents)
        self._search = search or PairSearch(problem)
        self._answerer = Answerer(problem, self.memories, self._search, agents)
        self._answered: set[tuple[str, frozenset[str], int]] = set()
        self._plan_errors: tuple[str, ...] = ()
        self._proposed: dict[str, Proposal] = {}
        self.in_use = self._today()

    def run(self) -> Outcome:
        """Runs rounds until all agents reach the target, nothing improves, or the limit is hit."""
        rounds: list[Round] = []
        least, still = [self.in_use.cost, float("inf")], 0
        best = self.in_use
        for number in range(1, self.settings.rounds + 1):
            seed = (self.settings.seed, number)
            self._add_plan(best, seed)
            lower = lower_bound(self.problem, self.memories.catalog, self.memories.facts())
            proposed = self._target()
            answers = self._answerer.answer(proposed, seed)
            self._remember_answers(proposed, answers)
            best = self._upper(lower)
            released, failed = self._release(best, seed)
            if failed:
                best = self._upper(lower)
            without = self._upper(lower, without_detail=True)
            fallen = best.cost < least[0] - 1e-6 or without.cost < least[1] - 1e-6
            least = [min(least[0], best.cost), min(least[1], without.cost)]
            still = 0 if fallen else still + 1
            reached = not failed and self._all_reach(answers)
            done = reached or still >= self.settings.patience or number == self.settings.rounds
            offers = () if done else self._counter_offers(best, without)
            rounds.append(Round(number, proposed, lower, best.cost, without.cost, answers, offers, released))
            _log.info("round %d: L %.2f, U %.2f, U' %.2f", number, lower, best.cost, without.cost)
            if done:
                break
        return self._outcome(best, rounds)

    def _target(self):
        return target(self.problem, self.memories.catalog, self.memories.constraints())

    def _today(self) -> Release:
        """Today's layers with their cost, after today's recipes and protections were checked."""
        memories, problem = self.memories, self.problem
        for recipe in problem.recipes:
            memories.add_recipe(memories.tests.check(problem.need(recipe.goal), recipe, memories.catalog))
        degrees = {g.name: g.given_up for g in (*problem.needs, *problem.protections)}
        recipes = {}
        for checked in memories.recipes:
            name = checked.recipe.goal
            visible = problem.seen(problem.placement, problem.need(name))
            if checked.degree < degrees[name] and checked.recipe.reads <= visible:
                degrees[name], recipes[name] = checked.degree, checked.recipe
        for k, goal in enumerate(problem.protections):
            seen = problem.seen(problem.placement, goal)
            seed = (self.settings.seed, 0, k)
            for degree in range(goal.given_up):
                memories.add_verdict(check_protection(self._search, goal, memories.catalog, seen, degree, seed))
                if memories.protects(goal.name, seen, degree):
                    degrees[goal.name] = degree
                    break
        price = cost(problem, memories.catalog, problem.placement, degrees, recipes)
        return Release(problem.placement, degrees, recipes, price)

    def _upper(self, lower, without_detail: bool = False) -> Release:
        memories = self.memories
        without = self._detail() if without_detail else ()
        upper = upper_bound(self.problem, memories.catalog, memories.recipes, memories.safe, without)
        _check_bounds(lower, upper)
        # Newly discovered pairs and leaks must also agree before pricing offers.
        if not without_detail:
            _check_bounds(lower_bound(self.problem, memories.catalog, memories.facts()), upper)
        return upper

    def _detail(self) -> tuple[str, ...]:
        """The most expensive definition of today's layers, if they have any."""
        prices, total = self.problem.prices, {}
        for name, level in self.problem.placement:
            definition = self.memories.catalog[name]
            total[name] = total.get(name, prices.refresh(definition)) + prices.offer(definition, level)
        return (max(sorted(total), key=total.get),) if total else ()

    def _add_plan(self, best: Release, seed: tuple) -> None:
        """Adds the definitions and recipes of a complete plan for all disclosed goals."""
        needs = tuple(g for g in self.problem.needs if g.disclosed)
        if self._planner is None or not needs:
            return
        memories = self.memories
        protections = tuple(g for g in self.problem.protections if g.disclosed)
        shown = best.with_recipes_of({g.name for g in needs})
        plan = self._planner.plan(PlanView(needs, protections, dict(memories.catalog), shown, self._plan_errors))
        errors = [e for d in plan.definitions if (e := memories.add_definition(d))]
        reads: dict[str, frozenset[str]] = {}
        for goal in needs:
            sql = plan.recipes.get(goal.name)
            checked = memories.tests.check_sql(goal, sql, memories.catalog) if sql else None
            if checked is None:
                errors.append(f"{goal.name}: no recipe over known definitions")
                continue
            reads[goal.name] = checked.recipe.reads
            memories.add_recipe(checked)
            if checked.degree > 0:
                errors.append(f"{goal.name}: {checked.problem or 'the recipe fails'}")
        for k, goal in enumerate(protections):
            seen = frozenset().union(*(reads.get(agent, frozenset()) for agent in goal.audience))
            if not memories.protects(goal.name, seen, 0):
                verdict = check_protection(self._search, goal, memories.catalog, seen, 0, (*seed, k))
                memories.add_verdict(verdict)
                if not memories.protects(goal.name, seen, 0):
                    errors.append(f"{goal.name}: the value may be computed from {sorted(seen)}")
        self._plan_errors = tuple(errors)

    def _all_reach(self, answers: Mapping[str, str]) -> bool:
        """Whether every kept goal holds: a needing one by a recipe, a protecting one by a pair."""
        needs = {g.name for g in self.problem.needs}
        return all(a == ("recipe" if goal in needs else "pair") for goal, a in answers.items())

    def _remember_answers(self, proposed: Target, answers: Mapping[str, str]) -> None:
        for goal in self.problem.needs:
            if answers.get(goal.name) == "recipe":
                seen = self.problem.seen(proposed.placement, goal)
                self._answered.add((goal.name, seen, proposed.degrees[goal.name]))

    def _release(self, best: Release, seed: tuple) -> tuple[bool, bool]:
        """Switches to the cheapest layers if they pay off and pass side by side."""
        if best.cost > self.in_use.cost - self.settings.least_gain:
            return False, False
        failed = failures(self.memories, best)
        for goal, day in failed:
            reopen(self.memories, self._search, self._answered, goal, day, seed)
        if failed:
            return False, True
        self.in_use = best
        return True, False

    def _counter_offers(self, best: Release, without: Release) -> tuple[str, ...]:
        """Asks the agents whose offers can lower the bound, and adds what they propose."""
        memories, pairs = self.memories, list(self.memories.pairs)
        _, worths = worth_of_facts(self.problem, memories.catalog, memories.facts())
        ranked = sorted(zip(pairs, worths, strict=False), key=lambda pair: -pair[1])
        shown = tuple((p, w) for p, w in ranked if p.shareable)
        used = {name for release in (best, without) for name, _ in release.placement}
        waiting = tuple(p for name, p in self._proposed.items() if name not in used)
        owners = {p.goal for p, w in ranked if w > 1e-9}
        asked = [g for g in self.problem.needs if g.name in owners or without.degrees[g.name] > 0]
        views = [
            OfferView(
                g,
                dict(memories.catalog),
                best.with_recipes_of({g.name}),
                without.with_recipes_of({g.name}),
                shown,
                waiting,
            )
            for g in asked
        ]
        if not views:
            return ()
        with ThreadPoolExecutor(len(views)) as pool:
            replies = list(pool.map(lambda v: self._agents[v.goal.name].counter_offers(v), views))
        new = []
        for goal, offers in zip(asked, replies, strict=True):
            for offer in offers:
                name = offer.definition.name
                fresh = name not in memories.catalog
                if memories.add_definition(offer.definition) is not None:
                    continue
                if fresh:
                    worth = net_worth(self.problem, offer.definition, pairs, worths)
                    self._proposed[name] = Proposal(offer.definition, worth)
                    new.append(name)
                if offer.recipe:
                    checked = memories.tests.check_sql(goal, offer.recipe, memories.catalog)
                    if checked:
                        memories.add_recipe(checked)
        return tuple(new)

    def _outcome(self, best: Release, rounds: list[Round]) -> Outcome:
        facts = self.memories.facts()
        lower = lower_bound(self.problem, self.memories.catalog, facts)
        _check_bounds(lower, best)
        _, worths = worth_of_facts(self.problem, self.memories.catalog, facts)
        divided = shares(self.problem, facts, worths)
        clients = {name: a._client for name, a in self._agents.items() if isinstance(a, LanguageModelAgent)}
        calls = [call for c in clients.values() for call in c.calls]
        if isinstance(self._planner, LanguageModelPlanner):
            calls.extend(self._planner._client.calls)
        used = {name: c.used for name, c in clients.items()}
        excess = {name: max(0, c.used - c.token_limit) for name, c in clients.items()}
        return Outcome(self.in_use, best, lower, divided, self.memories, tuple(rounds), tuple(calls), used, excess)
