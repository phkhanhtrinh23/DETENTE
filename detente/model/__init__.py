"""Domain types: databases, definitions, goals, levels, and prices."""

from detente.model.answers import Answer, distance, least_error
from detente.model.database import Column, Constraint, Database, Relation, Schema, Table
from detente.model.definitions import Definition, Recipe, tables_read
from detente.model.goals import Degree, NeedingGoal, ProtectingGoal
from detente.model.problem import Placement, Prices, Problem

__all__ = [
    "Answer",
    "Column",
    "Constraint",
    "Database",
    "Definition",
    "Degree",
    "NeedingGoal",
    "Placement",
    "Prices",
    "Problem",
    "ProtectingGoal",
    "Recipe",
    "Relation",
    "Schema",
    "Table",
    "distance",
    "least_error",
    "tables_read",
]
