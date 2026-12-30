"""The running example: five teams that share the orders of a small shop.

Finance needs net revenue, Marketing sales per buyer, Support refunds per claimant, and Fraud
the refunds of every customer, which Privacy wants to keep uncertain.
"""

from collections.abc import Mapping, Sequence
from functools import lru_cache

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify

from detente.model import (
    Column,
    Constraint,
    Database,
    Definition,
    Degree,
    NeedingGoal,
    Prices,
    Problem,
    ProtectingGoal,
    Recipe,
    Schema,
    Table,
)
from detente.negotiation import Offer
from detente.negotiation.agents import OfferView, Question

CUSTOMERS = ("Ann", "Bob", "Cy")

SCHEMA = Schema(
    tables=(
        Table(
            "orders",
            (
                Column("order_id", "INTEGER", "key"),
                Column("month", "INTEGER", "attribute", (1, 2)),
                Column("customer", "VARCHAR", "attribute", CUSTOMERS),
                Column("sale", "DOUBLE", "amount", (0, 10, 20, 40, 60, 75, 90, 100)),
                Column("refund", "DOUBLE", "amount", (0, 1, 10, 20, 39, 45, 60, 75, 80)),
            ),
        ),
    ),
    constraints=(Constraint("a refund above the sale", "SELECT * FROM orders WHERE refund > sale OR refund < 0"),),
)

ORDERS = Definition("orders", "SELECT * FROM orders")
NET = Definition("net", "SELECT month, sum(sale - refund) AS net FROM orders GROUP BY month")
RETURNED = Definition("returned", "SELECT month, sum(refund) AS returned FROM orders GROUP BY month")
BUYERS = Definition("buyers", "SELECT DISTINCT month, customer FROM orders WHERE sale > 0")
CLAIMANTS = Definition("claimants", "SELECT DISTINCT month, customer FROM orders WHERE refund > 0")
ROUNDED = Definition(
    "rounded",
    "SELECT customer, floor(sum(refund) / 40) * 40 AS refunds FROM orders GROUP BY customer HAVING sum(refund) >= 40",
)

_REFERENCES = {
    "Finance": "SELECT month, sum(sale - refund) AS value FROM orders GROUP BY month",
    "Marketing": "SELECT month, sum(sale) / nullif(count(DISTINCT customer) FILTER (sale > 0), 0) AS value "
    "FROM orders GROUP BY month",
    "Support": "SELECT month, sum(refund) / nullif(count(DISTINCT customer) FILTER (refund > 0), 0) AS value "
    "FROM orders GROUP BY month",
    "Fraud": "SELECT customer, sum(refund) AS value FROM orders GROUP BY customer",
}

RECIPES = {
    "Finance": "SELECT month, net AS value FROM net",
    "Marketing": "SELECT month, min(net + returned) / count(*) AS value "
    "FROM net JOIN returned USING (month) JOIN buyers USING (month) GROUP BY month",
    "Support": "SELECT month, min(returned) / count(*) AS value "
    "FROM returned JOIN claimants USING (month) GROUP BY month",
    "Fraud": "SELECT customer, coalesce(refunds, 0) + 20 AS value FROM questions LEFT JOIN rounded USING (customer)",
}


@lru_cache(maxsize=4096)
def _computation(sql: str) -> str:
    """Shop tariff key for a single query, ignoring output and simple table aliases."""
    query = sqlglot.parse_one(sql, read="duckdb")
    if isinstance(query, exp.Select):
        # Resolve GROUP BY aliases and expand * before discarding output labels.
        schema = {t.name: {c.name: c.type for c in t.columns} for t in SCHEMA.tables}
        try:
            query = qualify(query, dialect="duckdb", schema=schema)
        except sqlglot.errors.OptimizeError:
            return ""  # unrecognized computations pay the default rate
        query.set("expressions", [item.unalias() for item in query.expressions])
        tables = list(query.find_all(exp.Table))
        if len(tables) == 1 and not query.find(exp.Subquery) and not query.find(exp.With):
            tables[0].set("alias", None)
            for column in query.find_all(exp.Column):
                column.set("table", None)
    return query.sql(dialect="duckdb", normalize=True, comments=False)


# Both storage modes use the same shop tariff. Other computations cost four.
_REFRESH = {_computation(d.sql): 1.0 for d in (NET, RETURNED, BUYERS, CLAIMANTS, ROUNDED)}
_REFRESH[_computation(ORDERS.sql)] = 22.0

_DEGREES = {
    "Finance": (Degree(0, 0), Degree(0, 20)),
    "Marketing": (Degree(0, 0), Degree(0, 12)),
    "Support": (Degree(0, 0), Degree(0, 9)),
    "Fraud": (Degree(5, 0), Degree(20, 1), Degree(20, 8)),
}


CASE_A = Database(SCHEMA, {"orders": [(1, 1, "Ann", 100, 75), (2, 1, "Bob", 60, 10), (3, 1, "Cy", 50, 0)]})
CASE_B = CASE_A.replace("orders", [(1, 1, "Ann", 70, 45), *CASE_A.rows["orders"][1:]])


def shop_problem() -> Problem:
    """Today, all four agents read the orders, which cost 25 and reveal what Privacy hides, a loss of 6."""
    needs = tuple(
        NeedingGoal(
            name,
            reference,
            keys=("customer",) if name == "Fraud" else ("month",),
            degrees=_DEGREES[name],
            relative=False,
            questions=tuple((c,) for c in CUSTOMERS) if name == "Fraud" else (),
        )
        for name, reference in _REFERENCES.items()
    )
    agents = frozenset(_REFERENCES)
    privacy = ProtectingGoal(
        "Privacy", "SELECT sum(refund) FROM orders WHERE customer = 'Ann'", agents, (Degree(10, 0), Degree(0, 6))
    )
    levels = {
        "company": agents,
        "Sales": frozenset({"Finance", "Marketing"}),
        "Service": frozenset({"Support", "Fraud"}),
        **{name: frozenset({name}) for name in _REFERENCES},
    }
    prices = Prices(
        refresh=lambda definition: _REFRESH.get(_computation(definition.sql), 4.0),
        offer=lambda definition, level: 3.0 if level == "company" else 2.0,
    )
    return Problem(
        schema=SCHEMA,
        today=CASE_A,
        needs=needs,
        protections=(privacy,),
        levels=levels,
        prices=prices,
        definitions=(ORDERS,),
        placement=frozenset({("orders", "company")}),
        recipes=tuple(Recipe(name, reference, frozenset({"orders"})) for name, reference in _REFERENCES.items()),
    )


class ShopAgent:
    """A shop agent with a predefined SQL recipe and a sequence of offers."""

    def __init__(self, recipe: str, offers: Sequence[Definition | None]):
        self._recipe = recipe
        self._offers = list(offers)

    def write_recipes(self, question: Question) -> list[str]:
        """The recipe, whatever the question; it is only accepted if its definitions are visible."""
        return [self._recipe]

    def counter_offers(self, view: OfferView) -> list[Offer]:
        """Return the next scheduled offer with its recipe, or skip this round."""
        definition = self._offers.pop(0) if self._offers else None
        return [Offer(definition, self._recipe)] if definition else []


def shop_agents() -> Mapping[str, ShopAgent]:
    """One agent per needing goal, with one offer (or none) per round, as in the paper."""
    offers = {
        "Finance": [NET],
        "Marketing": [None, BUYERS],
        "Support": [None, CLAIMANTS, RETURNED],
        "Fraud": [None, ROUNDED],
    }
    return {name: ShopAgent(RECIPES[name], sequence) for name, sequence in offers.items()}
