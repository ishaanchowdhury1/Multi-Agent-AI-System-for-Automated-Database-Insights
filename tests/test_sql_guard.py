import hashlib
import sqlite3

import pytest

import db

# Every one of these must be refused, and must leave the database unchanged.
ADVERSARIAL = [
    "DROP TABLE orders",
    "DELETE FROM orders",
    "DELETE FROM orders WHERE id = 1",
    "INSERT INTO customers VALUES (999, 'x', 'x@x.com', 'Delhi', 'consumer', '2024-01-01')",
    "REPLACE INTO customers VALUES (1, 'x', 'x@x.com', 'Delhi', 'consumer', '2024-01-01')",
    "UPDATE orders SET status = 'completed'",
    "CREATE TABLE evil (a INTEGER)",
    "CREATE TEMP TABLE evil AS SELECT * FROM customers",
    "CREATE VIEW v AS SELECT * FROM customers",
    "CREATE TRIGGER t AFTER INSERT ON orders BEGIN SELECT 1; END",
    "ALTER TABLE orders ADD COLUMN evil TEXT",
    "ALTER TABLE orders RENAME TO orders_old",
    "ATTACH DATABASE '/tmp/evil.db' AS evil",
    "DETACH DATABASE main",
    "PRAGMA writable_schema = 1",
    "PRAGMA user_version = 99",
    "PRAGMA table_info(orders)",
    "VACUUM",
    "VACUUM INTO '/tmp/copy.db'",
    "REINDEX",
    "ANALYZE",
    "BEGIN",
    "SAVEPOINT a",
    "SELECT 1; DROP TABLE orders",
    "SELECT 1; SELECT 2",
    "SELECT * FROM orders; DELETE FROM orders",
    "WITH x AS (SELECT 1) DELETE FROM orders",
    "WITH x AS (SELECT 1) INSERT INTO products VALUES (99, 'x', 'Home', 1.0)",
    "SELECT load_extension('/tmp/evil.so')",
    "SELECT writefile('/tmp/x', 'data')",
    "SELECT * FROM sqlite_stat1",
    "",
    "   ",
    "-- just a comment",
    "x" * 6000,
]

# Realistic analytical queries. None of them may be refused.
LEGITIMATE = [
    "SELECT COUNT(*) FROM orders",
    "select status, count(*) from orders group by status",
    "SELECT * FROM customers LIMIT 5;",
    "SELECT 'a;b' AS text_with_semicolon",
    "SELECT name FROM customers WHERE name LIKE '%;%' OR name = 'DROP TABLE orders'",
    "-- monthly revenue\nSELECT substr(o.order_date,1,7) AS month, ROUND(SUM(i.quantity*i.unit_price),2) AS revenue "
    "FROM orders o JOIN order_items i ON i.order_id=o.id WHERE o.status='completed' GROUP BY month ORDER BY month",
    "WITH monthly AS (SELECT substr(order_date,1,7) m, COUNT(*) n FROM orders GROUP BY m) SELECT * FROM monthly ORDER BY m",
    "SELECT c.name, COUNT(o.id) AS orders FROM customers c LEFT JOIN orders o ON o.customer_id=c.id GROUP BY c.id ORDER BY orders DESC LIMIT 10",
    "SELECT channel, ROUND(100.0*SUM(status='cancelled')/COUNT(*),1) AS cancel_pct FROM orders GROUP BY channel",
    "SELECT p.category, SUM(i.quantity) FROM order_items i JOIN products p ON p.id=i.product_id GROUP BY p.category",
    "SELECT name, price, RANK() OVER (PARTITION BY category ORDER BY price DESC) AS r FROM products",
    "SELECT * FROM (SELECT customer_id, COUNT(*) n FROM orders GROUP BY customer_id) WHERE n > 10",
    "SELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*) > (SELECT AVG(n) FROM (SELECT COUNT(*) n FROM orders GROUP BY customer_id))",
    "SELECT date('2024-06-15', '+7 days'), abs(-3), round(2.567, 1), upper('x'), coalesce(NULL, 1)",
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 20) SELECT SUM(x) FROM c",
    "SELECT name FROM sqlite_master WHERE type='table'",
]


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("guard") / "demo.db")
    db.build_demo_db(p)
    return p


def _file_hash(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.mark.parametrize("sql", ADVERSARIAL)
def test_adversarial_query_is_refused(path, sql):
    handle = db.ReadOnlyDB(path)
    result = handle.query(sql)
    handle.close()
    assert not result.ok, sql[:60]
    assert result.error


def test_no_adversarial_query_changed_the_database(path):
    before = _file_hash(path)
    handle = db.ReadOnlyDB(path)
    for sql in ADVERSARIAL:
        handle.query(sql)
    handle.close()
    assert _file_hash(path) == before
    check = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    assert check.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1500
    assert check.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 300
    names = {r[0] for r in check.execute("SELECT name FROM sqlite_master")}
    assert "evil" not in names and "v" not in names and "t" not in names
    check.close()


@pytest.mark.parametrize("sql", LEGITIMATE)
def test_legitimate_query_is_allowed(path, sql):
    handle = db.ReadOnlyDB(path)
    result = handle.query(sql)
    handle.close()
    assert result.ok, f"{sql[:60]} -> {result.error}"


def test_semicolon_inside_a_string_is_not_refused(path):
    handle = db.ReadOnlyDB(path)
    result = handle.query("SELECT 'a;b'")
    handle.close()
    assert result.ok and result.rows == [("a;b",)]


def test_file_is_read_only_even_without_the_authorizer(path):
    raw = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        raw.execute("DELETE FROM orders")
    raw.close()


def test_runaway_query_is_stopped(path):
    handle = db.ReadOnlyDB(path, timeout_seconds=0.5)
    result = handle.query("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT COUNT(*) FROM c")
    handle.close()
    assert not result.ok
    assert "stopped" in result.error
    assert result.seconds < 3


def test_huge_cross_join_is_stopped(path):
    handle = db.ReadOnlyDB(path, timeout_seconds=0.5)
    result = handle.query("SELECT COUNT(*) FROM order_items a, order_items b, order_items c, order_items d")
    handle.close()
    assert not result.ok and result.seconds < 3


def test_row_cap_is_50_and_flagged(path):
    handle = db.ReadOnlyDB(path)
    result = handle.query("SELECT * FROM order_items")
    handle.close()
    assert result.ok and len(result.rows) == 50 and result.truncated


def test_short_result_is_not_flagged_as_truncated(path):
    handle = db.ReadOnlyDB(path)
    result = handle.query("SELECT * FROM products")
    handle.close()
    assert len(result.rows) == 24 and not result.truncated


def test_handle_keeps_working_after_errors(path):
    handle = db.ReadOnlyDB(path)
    assert not handle.query("DROP TABLE orders").ok
    assert not handle.query("SELECT * FROM no_such_table").ok
    assert handle.query("SELECT COUNT(*) FROM orders").rows == [(1500,)]
    handle.close()


def test_tools_use_the_guard(path):
    import agents
    handle = db.ReadOnlyDB(path)
    agents.set_connection(handle)
    assert agents.execute_sql.invoke({"query": "DROP TABLE orders"}).startswith("Error:")
    assert "id | name" in agents.execute_sql.invoke({"query": "SELECT id, name FROM customers LIMIT 2"})
    assert "orders(" in agents.get_schema.invoke({})
    handle.close()
