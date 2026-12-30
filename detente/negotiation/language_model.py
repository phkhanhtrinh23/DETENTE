"""Agents and a planner that ask a language model for SQL."""

import json
import re
import threading
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

from detente.evidence.facts import Pair
from detente.model import Database, Definition, NeedingGoal, Schema
from detente.model.definitions import QUESTIONS
from detente.negotiation.agents import Offer, OfferView, Plan, PlanView, Question
from detente.programs import Release

_PAIRS_SHOWN = 8


@dataclass(frozen=True)
class Reply:
    """The text of a language model, and the tokens read and written for it."""

    text: str
    input_tokens: int
    output_tokens: int

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.input_tokens, self.output_tokens)):
            raise ValueError("invalid token usage")

    @property
    def tokens(self):
        return self.input_tokens + self.output_tokens


Complete = Callable[[str, int], Reply]


@dataclass(frozen=True)
class Usage:
    operation: str
    attempt: int
    input_tokens: int
    output_tokens: int
    output_limit: int
    charges: dict[str, int]
    rejected: bool

    @property
    def total(self):
        return self.input_tokens + self.output_tokens


@dataclass
class _Client:
    complete: Complete
    count_tokens: Callable[[str], int]
    token_limit: int
    used: int = 0
    calls: list[Usage] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def ask(self, prompt, operation, accounts):
        # Hold all participating accounts through completion, in a stable order.
        if not accounts:
            return {}
        if len({id(a) for a in accounts.values()}) != len(accounts):
            raise ValueError("each agent needs its own token account")
        with ExitStack() as locks:
            for account in sorted(accounts.values(), key=id):
                locks.enter_context(account.lock)
            inputs = self.count_tokens(prompt)
            if type(inputs) is not int or inputs < 0:
                raise ValueError("invalid input count")
            for attempt in (1, 2):
                remaining = min(a.token_limit - a.used for a in accounts.values())
                cap = remaining * len(accounts) - inputs
                if cap <= 0:
                    return {}
                reply = self.complete(prompt, cap)
                share, extra = divmod(reply.tokens, len(accounts))
                charges = {name: share + int(i < extra) for i, name in enumerate(sorted(accounts))}
                rejected = reply.input_tokens > inputs or reply.output_tokens > cap
                for name, account in accounts.items():
                    account.used += charges[name]
                self.calls.append(
                    Usage(operation, attempt, reply.input_tokens, reply.output_tokens, cap, charges, rejected)
                )
                if rejected:
                    return {}
                parsed = _parse(reply.text)
                if parsed is not None:
                    return parsed
        return {}


class LanguageModelAgent:
    """The data agent of one goal. `complete` sends a prompt to any language model."""

    def __init__(
        self, schema: Schema, complete: Complete, count_tokens: Callable[[str], int], token_limit: int = 24_000
    ):
        self._schema = schema
        if type(token_limit) is not int or token_limit < 0:
            raise ValueError("token_limit must be a nonnegative integer")
        self._client = _Client(complete, count_tokens, token_limit)

    def write_recipes(self, question: Question) -> list[str]:
        """Queries over the visible definitions that may reach the goal."""
        bound = question.goal.degrees[question.degree].bound
        parts = [
            _describe_goal(question.goal),
            "You may read only these definitions:\n" + _describe_definitions(question.visible),
            _describe_own_pairs(question),
            f"Write a DuckDB query whose {_error_name(question.goal)} is at most {bound:g} on every legal "
            "database. If no query over these definitions can do this, reply with an empty list.",
            'Reply with JSON: {"recipes": ["SELECT ..."]}',
        ]
        reply = self._client.ask("\n\n".join(p for p in parts if p), "recipe", {question.goal.name: self._client})
        return [sql for sql in _list(reply, "recipes") if isinstance(sql, str)]

    def counter_offers(self, view: OfferView) -> list[Offer]:
        """One or two definitions that tell pairs apart and cost less than the pairs are worth."""
        pairs = "\n".join(
            f"Worth {worth:.2f}, goal {pair.goal}:\n{_describe_pair(pair)}" for pair, worth in view.pairs[:_PAIRS_SHOWN]
        )
        proposals = "\n".join(
            f"- {p.definition.name} (net worth {p.net_worth:.2f}): {p.definition.sql}" for p in view.proposals
        )
        parts = [
            _describe_schema(self._schema),
            _describe_goal(view.goal),
            "Cheapest layers so far:\n" + _describe_release(view.best, view.catalog),
            "Cheapest layers without today's most expensive definition:\n"
            + _describe_release(view.best_without_detail, view.catalog),
            f"Open proposals:\n{proposals}" if proposals else "",
            "Pairs of small databases whose right answers differ. Some definition that the agent of the goal "
            f"reads has to tell each pair apart:\n{pairs}"
            if pairs
            else "",
            "Make one or two counter-offers. An offer is a definition over the base tables, new or extending "
            "one above, that tells pairs apart and costs less than these are worth together. Give your own "
            "recipe over definitions with each offer.",
            'Reply with JSON: {"offers": [{"name": "...", "sql": "SELECT ...", "recipe": "SELECT ..."}]}',
        ]
        reply = self._client.ask("\n\n".join(p for p in parts if p), "counter_offer", {view.goal.name: self._client})
        return [
            Offer(definition, offer.get("recipe") if isinstance(offer.get("recipe"), str) else None)
            for offer in _list(reply, "offers")
            if (definition := _definition(offer))
        ]


class LanguageModelPlanner:
    """Writes a complete plan for all goals that their teams disclose."""

    def __init__(self, schema: Schema, complete: Complete, count_tokens: Callable[[str], int]):
        self._schema = schema
        self._client = _Client(complete, count_tokens, 0)
        self._accounts = {}

    def bind(self, agents):
        self._accounts = {
            name: agent._client for name, agent in agents.items() if isinstance(agent, LanguageModelAgent)
        }

    def plan(self, view: PlanView) -> Plan:
        """Definitions, and a recipe over them for every goal."""
        if any(g.disclosed and g.name not in self._accounts for g in view.needs):
            raise ValueError("bind the planner to a language model agent for each disclosed goal")
        protected = "\n".join(
            f"- {g.name}: {g.description or g.value}; hidden from {', '.join(sorted(g.audience))}"
            for g in view.protections
            if g.disclosed
        )
        parts = [
            _describe_schema(self._schema),
            "\n\n".join(_describe_goal(g) for g in view.needs if g.disclosed),
            f"Values that must stay uncertain:\n{protected}" if protected else "",
            "Cheapest layers so far:\n" + _describe_release(view.best, view.catalog),
            "Errors of your last plan:\n" + "\n".join(f"- {e}" for e in view.errors) if view.errors else "",
            "Propose a few small definitions over the base tables that several goals can share, and one recipe "
            "per goal that reads only definitions. Together they should cost less than the layers above.",
            'Reply with JSON: {"definitions": [{"name": "...", "sql": "SELECT ..."}], '
            '"recipes": {"goal": "SELECT ..."}}',
        ]
        reply = self._client.ask(
            "\n\n".join(p for p in parts if p),
            "planner",
            {g.name: self._accounts[g.name] for g in view.needs if g.disclosed},
        )
        definitions = [d for item in _list(reply, "definitions") if (d := _definition(item))]
        recipes = reply.get("recipes")
        recipes = recipes if isinstance(recipes, dict) else {}
        return Plan(definitions, {goal: sql for goal, sql in recipes.items() if isinstance(sql, str)})


def _parse(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is None:
        return None
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _list(reply: dict[str, Any], key: str) -> list[Any]:
    value = reply.get(key)
    return value if isinstance(value, list) else []


def _definition(item: Any) -> Definition | None:
    if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ("name", "sql")):
        return None
    return Definition(item["name"], item["sql"]) if re.fullmatch(r"[A-Za-z_]\w*", item["name"]) else None


def _error_name(goal: NeedingGoal) -> str:
    return "relative error" if goal.relative else "absolute error"


def _describe_goal(goal: NeedingGoal) -> str:
    questions = f"\nThe keys asked for are in the table `{QUESTIONS}`." if goal.questions else ""
    return (
        f"Goal {goal.name}: {goal.description}\nRight answer on the base tables:\n{goal.reference}\n"
        f"Rows are identified by: {', '.join(goal.keys) or 'none, there is one row'}{questions}"
    )


def _describe_schema(schema: Schema) -> str:
    tables = [f"- {t.name}({', '.join(f'{c.name} {c.type}' for c in t.columns)})" for t in schema.tables]
    rules = [f"- never: {c.name}" for c in schema.constraints]
    return "\n".join(["Base tables:", *tables, *(["Rules:", *rules] if rules else [])])


def _describe_definitions(definitions: Iterable[Definition]) -> str:
    return "\n".join(f"- {d.name}: {d.sql}" for d in definitions) or "- none"


def _describe_release(release: Release, catalog) -> str:
    offered = [f"- {name} at level {level}: {catalog[name].sql}" for name, level in sorted(release.placement)]
    return "\n".join([f"Total cost {release.cost:.2f}", *offered])


def _describe_own_pairs(question: Question) -> str:
    names = [p for p in question.pairs if any(p.told_apart_by(d) for d in question.visible)]
    if not names:
        return ""
    goal = question.goal
    texts = [
        f"{_describe_pair(p)}\nRight answers: A {goal.right_answer(p.first)}, B {goal.right_answer(p.second)}"
        for p in names[-_PAIRS_SHOWN:]
    ]
    return "Your query has to tell these databases apart:\n" + "\n".join(texts)


def _describe_pair(pair: Pair) -> str:
    return f"A: {_describe_database(pair.first)}\nB: {_describe_database(pair.second)}"


def _describe_database(database: Database) -> str:
    return "; ".join(f"{name} = {[list(row) for row in rows]}" for name, rows in database.rows.items())
