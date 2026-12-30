import math

import pytest

from detente.example import NET, ORDERS, SCHEMA, shop_problem
from detente.model import Definition, Degree, NeedingGoal, Relation, distance, least_error, tables_read
from detente.model.database import QueryError
from detente.model.definitions import copied_table, recipe_from_sql
from detente.trace import orders


def test_missing_rows_count_as_zero_and_texts_have_to_be_equal():
    assert distance({(1,): (5.0,)}, {}, relative=False) == 5
    assert distance({(1,): (5.0,)}, {(1,): (4.0,), (2,): (3.0,)}, relative=False) == 3
    assert distance({(1,): ("a",)}, {(1,): ("b",)}, relative=False) == math.inf


def test_an_answer_that_is_no_number_does_not_pass():
    right = {(): (5.0,)}
    assert distance({(): (math.nan,)}, right, relative=False) == math.inf
    assert distance({(): (math.nan,)}, {(): (0.0,)}, relative=False) == math.inf
    assert distance({(): (math.inf,)}, right, relative=True) == math.inf
    assert least_error({(): (math.inf,)}, right, relative=True) == math.inf


def test_relative_error_of_zero():
    assert distance({(): (0.0,)}, {(): (0.0,)}, relative=True) == 0
    assert distance({(): (1.0,)}, {(): (0.0,)}, relative=True) == math.inf


def test_least_error_is_reached_by_one_answer_for_both():
    first, second = {(): (90.0,)}, {(): (110.0,)}
    assert least_error(first, second, relative=False) == 10
    shared = {(): (99.0,)}  # 2 * 90 * 110 / (90 + 110)
    errors = [distance(shared, right, relative=True) for right in (first, second)]
    assert errors == pytest.approx([least_error(first, second, relative=True)] * 2)


def test_legal_databases():
    assert orders((1, "Ann", 100, 20)).legal()
    assert not orders((1, "Ann", 100, 120)).legal()
    twice = orders((1, "Ann", 100, 20)).replace("orders", [(1, 1, "Ann", 1, 0), (1, 1, "Bob", 1, 0)])
    assert not twice.legal()
    assert not orders((1, "Ann", 101, 20)).legal()  # amounts lie between the ends of their domain
    assert not orders().replace("orders", [(None, 1, "Ann", 10, 0)]).legal()


def test_whole_numbers_are_exact():
    big = Definition("big", "SELECT 9007199254740992 + max(order_id) AS v FROM orders")
    one, two = orders((1, "Ann", 1, 0)), orders((1, "Ann", 1, 0), (1, "Ann", 1, 0))
    assert one.answer(big.sql) != two.answer(big.sql)


def test_tiny_differences_and_long_decimals_are_seen():
    tiny = "SELECT sum(sale) * 1e-10 AS v FROM orders"
    assert orders((1, "Ann", 0, 0)).answer(tiny) != orders((1, "Ann", 1, 0)).answer(tiny)
    long = "SELECT CAST(9007199254740992.0 AS DECIMAL(20, 1)) + count(*) AS v FROM orders"
    assert orders().answer(long) != orders((1, "Ann", 1, 0)).answer(long)


def test_definitions_of_an_earlier_run_are_not_visible():
    database = orders((1, "Ann", 100, 20))
    assert database.run("SELECT * FROM net", {"net": NET.sql}, {}).rows
    with pytest.raises(QueryError):
        database.run("SELECT * FROM net", {}, {})


def test_keys_of_questions_stay_exact():
    asked = Relation(("id",), ((9007199254740993,),))
    assert orders().run("SELECT id FROM questions", {}, {"questions": asked}) == asked


def test_a_program_that_fails_is_a_query_error():
    with pytest.raises(QueryError, match="ZeroDivisionError"):
        orders().run(lambda relations: 1 / len(relations["net"].rows), {"net": NET.sql}, {})


def test_a_recipe_reads_only_what_its_agent_sees():
    with pytest.raises(ValueError, match="does not see"):
        recipe_from_sql("Finance", "SELECT * FROM orders", ["net"])
    with pytest.raises(QueryError):
        orders((1, "Ann", 100, 20)).run("SELECT * FROM orders", {"net": NET.sql}, {})


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM base0.orders",
        "SELECT * FROM read_csv('x.csv')",
        "SELECT random()",
        "SELECT current_date",
        "DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "SELEC",
    ],
)
def test_unsafe_queries_are_refused(sql):
    with pytest.raises(ValueError):
        tables_read(sql)


@pytest.mark.parametrize(
    ("sql", "tables"),
    [
        ("WITH a AS (SELECT * FROM net) SELECT * FROM a", {"net"}),
        ("WITH a AS (SELECT * FROM net), b AS (SELECT * FROM a) SELECT * FROM b", {"net"}),
        ("WITH a AS (SELECT * FROM b), b AS (SELECT * FROM net) SELECT * FROM a", {"b", "net"}),
        ("WITH net AS (SELECT * FROM net) SELECT * FROM net", {"net"}),
        ("SELECT * FROM a WHERE EXISTS (WITH a AS (SELECT 1) SELECT * FROM a)", {"a"}),
        ("WITH a AS (SELECT 1 AS x) SELECT (SELECT max(x) FROM a) AS m", set()),
        ("WITH RECURSIVE a AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM a WHERE x < 3) SELECT * FROM a", set()),
        ('WITH "Ä" AS (SELECT 1 AS x) SELECT * FROM "ä"', {"ä"}),
        ("WITH a AS (SELECT 1 AS x) SELECT * FROM a UNION ALL SELECT * FROM a", set()),
    ],
)
def test_common_table_expressions_are_no_tables_where_they_are_in_scope(sql, tables):
    assert tables_read(sql) == tables


def test_copies_of_tables():
    assert copied_table(ORDERS, SCHEMA) == "orders"
    every = "SELECT order_id, month, customer, sale, refund FROM orders"
    assert copied_table(Definition("all", every), SCHEMA) == "orders"
    assert copied_table(NET, SCHEMA) is None
    for sql in (
        "SELECT * FROM orders WHERE sale > 0",
        "SELECT DISTINCT month FROM orders",
        "SELECT * FROM orders LIMIT 1",
        "SELECT * EXCLUDE (refund) FROM orders",
        "SELECT * REPLACE (0 AS refund) FROM orders",
        "SELECT * FROM orders TABLESAMPLE 10%",
        "SELECT * FROM orders PIVOT (sum(refund) FOR customer IN ('Ann'))",
    ):
        assert copied_table(Definition("part", sql), SCHEMA) is None


def test_degrees_start_free_and_do_not_fall():
    with pytest.raises(ValueError, match="degrees"):
        NeedingGoal("g", "SELECT 1 AS v", (), (Degree(0, 1), Degree(0, 2)))


def test_what_a_goal_sees():
    problem = shop_problem()
    placement = frozenset({("net", "Sales"), ("returned", "company"), ("rounded", "Fraud")})
    assert problem.seen(placement, problem.need("Finance")) == {"net", "returned"}
    assert problem.seen(placement, problem.protections[0]) == {"net", "returned", "rounded"}


def test_a_program_has_to_return_whole_rows():
    with pytest.raises(QueryError, match="one value per column"):
        orders().run(lambda relations: Relation(("value",), ((),)), {}, {})
