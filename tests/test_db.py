import hashlib
import sqlite3

import pytest

import db


@pytest.fixture(scope="module")
def demo_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("demo") / "demo.db")
    db.build_demo_db(path)
    return path


@pytest.fixture()
def readonly(demo_path):
    handle = db.ReadOnlyDB(demo_path)
    yield handle
    handle.close()


def _dump(path):
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    data = "\n".join(conn.iterdump())
    conn.close()
    return hashlib.sha256(data.encode()).hexdigest()


def test_same_seed_gives_identical_database(tmp_path):
    a, b = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    db.build_demo_db(a, seed=7)
    db.build_demo_db(b, seed=7)
    assert _dump(a) == _dump(b)


def test_different_seed_gives_different_database(tmp_path):
    a, b = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    db.build_demo_db(a, seed=7)
    db.build_demo_db(b, seed=8)
    assert _dump(a) != _dump(b)


def test_table_sizes(readonly):
    counts = {t: readonly.query(f"SELECT COUNT(*) FROM {t}").rows[0][0]
              for t in ("customers", "products", "orders", "order_items")}
    assert counts["customers"] == 300
    assert counts["products"] == 24
    assert counts["orders"] == 1500
    assert counts["order_items"] > 2000


def test_no_orphan_rows(readonly):
    orphans = readonly.query(
        "SELECT (SELECT COUNT(*) FROM orders o LEFT JOIN customers c ON c.id=o.customer_id WHERE c.id IS NULL)"
        " + (SELECT COUNT(*) FROM order_items i LEFT JOIN orders o ON o.id=i.order_id WHERE o.id IS NULL)"
        " + (SELECT COUNT(*) FROM order_items i LEFT JOIN products p ON p.id=i.product_id WHERE p.id IS NULL)"
    ).rows[0][0]
    assert orphans == 0


def test_planted_pattern_mobile_app_cancels_more(readonly):
    rows = dict(readonly.query(
        "SELECT channel, 1.0*SUM(status='cancelled')/COUNT(*) FROM orders GROUP BY channel").rows)
    assert rows["mobile_app"] > 2 * rows["web"]


def test_planted_pattern_fitness_share_grows(readonly):
    def share(first, last):
        return readonly.query(
            "SELECT 1.0*SUM(CASE WHEN p.category='Fitness' THEN i.quantity ELSE 0 END)/SUM(i.quantity) "
            "FROM order_items i JOIN products p ON p.id=i.product_id JOIN orders o ON o.id=i.order_id "
            f"WHERE o.order_date BETWEEN '2024-{first}' AND '2024-{last}'").rows[0][0]
    assert share("10-01", "12-31") > share("01-01", "03-31") + 0.15


def test_planted_pattern_many_customers_never_order(readonly):
    never = readonly.query(
        "SELECT COUNT(*) FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id)"
    ).rows[0][0]
    assert never >= 60


def test_planted_pattern_orders_are_concentrated(readonly):
    top = readonly.query(
        "SELECT SUM(n) FROM (SELECT COUNT(*) n FROM orders GROUP BY customer_id ORDER BY n DESC LIMIT 30)"
    ).rows[0][0]
    assert top / 1500 > 0.30


def test_schema_text_lists_every_table_with_keys(readonly):
    text = readonly.schema_text()
    for table in ("customers", "products", "orders", "order_items"):
        assert f"{table}(" in text
    assert "customer_id -> customers.id" in text
    assert "1500 rows" in text


def test_ensure_demo_db_rebuilds_missing_or_old_files(tmp_path):
    path = str(tmp_path / "x.db")
    assert db.ensure_demo_db(path) == path
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()
    db.ensure_demo_db(path)
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
    conn.close()


def test_format_result_shows_columns_rows_and_truncation(readonly):
    text = db.format_result(readonly.query("SELECT id, name FROM customers ORDER BY id"))
    assert text.splitlines()[0] == "id | name"
    assert "more exist" in text
    assert db.format_result(readonly.query("SELECT id FROM customers WHERE id < 0")).startswith("(0 rows)")
    assert db.format_result(readonly.query("DROP TABLE orders")).startswith("Error:")
