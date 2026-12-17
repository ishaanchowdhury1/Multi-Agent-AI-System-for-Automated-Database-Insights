"""
Demo database and a read-only way to query it.

The database is made up. It is built from a fixed random seed, so every run gets the
same rows. A few patterns are planted on purpose so that an analyst agent has something
real to find (see the PLANTED PATTERNS note in build_demo_db).

Safety is enforced inside SQLite, not by looking at the text of the query:
  1. The file is opened with mode=ro, so SQLite itself refuses to write to it.
  2. An authorizer allows only SELECT, column reads and a short list of functions.
     INSERT, DROP, PRAGMA, ATTACH and everything else are refused before they run.
  3. A single statement only (the sqlite3 module refuses stacked statements).
  4. A time limit stops queries that run too long, and at most 50 rows come back.
"""

import datetime
import os
import random
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional

SCHEMA_VERSION = 2
DEFAULT_DB_PATH = os.path.join(tempfile.gettempdir(), f"shop_demo_v{SCHEMA_VERSION}.db")

MAX_ROWS = 50
MAX_QUERY_CHARS = 5000
DEFAULT_TIMEOUT_SECONDS = 3.0

TABLE_DESCRIPTIONS = [
    ("customers", "300 customers: city, segment, signup date"),
    ("products", "24 products in 4 categories"),
    ("orders", "about 1,500 orders in 2024: status and sales channel"),
    ("order_items", "the products in each order: quantity and unit price"),
]

DDL = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    city TEXT NOT NULL,
    segment TEXT NOT NULL,
    signup_date DATE NOT NULL
);
CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    order_date DATE NOT NULL,
    status TEXT NOT NULL,
    channel TEXT NOT NULL
);
CREATE TABLE order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL
);
"""

FIRST_NAMES = ["Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Meera", "Arjun", "Isha", "Kabir", "Sara",
               "Liam", "Emma", "Noah", "Olivia", "Ethan", "Mia", "Lucas", "Zoe", "Omar", "Layla",
               "Kenji", "Yuki", "Mateo", "Lucia", "Chen", "Wei", "Priya", "Neha", "Tom", "Grace"]
LAST_NAMES = ["Sharma", "Das", "Patel", "Roy", "Singh", "Bose", "Khan", "Iyer", "Gupta", "Nair",
              "Smith", "Brown", "Lee", "Garcia", "Silva", "Tanaka", "Wang", "Ali", "Cohen", "Muller"]
CITIES = ["Kolkata", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Pune", "Hyderabad", "Jaipur"]
PRODUCTS = [
    ("Wireless Earbuds", "Electronics", 59.0), ("Phone Charger", "Electronics", 19.0),
    ("Bluetooth Speaker", "Electronics", 45.0), ("Smart Watch", "Electronics", 120.0),
    ("Laptop Stand", "Electronics", 35.0), ("Webcam", "Electronics", 49.0),
    ("Desk Lamp", "Home", 28.0), ("Coffee Maker", "Home", 75.0), ("Throw Blanket", "Home", 32.0),
    ("Storage Boxes", "Home", 24.0), ("Air Purifier", "Home", 150.0), ("Wall Clock", "Home", 22.0),
    ("Yoga Mat", "Fitness", 25.0), ("Dumbbell Set", "Fitness", 80.0), ("Resistance Bands", "Fitness", 15.0),
    ("Running Shoes", "Fitness", 95.0), ("Water Bottle", "Fitness", 12.0), ("Fitness Tracker", "Fitness", 65.0),
    ("Mystery Novel", "Books", 14.0), ("Cookbook", "Books", 22.0), ("Biography", "Books", 18.0),
    ("Science Guide", "Books", 27.0), ("Kids Story Set", "Books", 20.0), ("Travel Journal", "Books", 16.0),
]
CHANNELS = ["web", "mobile_app", "store"]
# Chance an order is cancelled, by channel. This is planted: the mobile app is the problem channel.
CANCEL_RATE = {"web": 0.06, "mobile_app": 0.17, "store": 0.04}


def _month_start_day(month: int) -> int:
    return [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335][month - 1]


YEAR_START = datetime.date(2024, 1, 1)


def _date_from_day(day_of_year: int) -> str:
    return (YEAR_START + datetime.timedelta(days=day_of_year)).isoformat()


def build_demo_db(path: str = DEFAULT_DB_PATH, seed: int = 7) -> None:
    """
    Create the demo database file (replacing any file at `path`).

    PLANTED PATTERNS (so the agents have something real to find):
      - Roughly a quarter of customers never place an order.
      - A small group of customers places most of the orders.
      - Fitness products gain share over the year (low in Q1, high in Q4).
      - Orders from the mobile app are cancelled about 3x as often as web orders.
      - Only orders from the last 3 weeks of the year can still be pending.
    """
    rng = random.Random(seed)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    conn = sqlite3.connect(tmp_path)
    conn.executescript(DDL)

    customers = []
    for cid in range(1, 301):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        customers.append((cid, f"{first} {last}", f"{first.lower()}.{last.lower()}{cid}@example.com",
                          rng.choice(CITIES), rng.choices(["consumer", "business"], [0.8, 0.2])[0],
                          _date_from_day(rng.randint(0, 330))))
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?)", customers)
    conn.executemany("INSERT INTO products VALUES (?,?,?,?)",
                     [(i + 1, n, c, p) for i, (n, c, p) in enumerate(PRODUCTS)])

    # 20% of customers are never picked as buyers (a few more never get picked by chance). The others have Pareto-like activity weights.
    ids = [c[0] for c in customers]
    rng.shuffle(ids)
    active = ids[: int(len(ids) * 0.8)]
    weights = [1.0 / ((rank + 1) ** 0.75) for rank in range(len(active))]
    signup = {c[0]: c[5] for c in customers}

    product_rows = [(i + 1, n, c, p) for i, (n, c, p) in enumerate(PRODUCTS)]
    by_category = {}
    for pid, _, cat, price in product_rows:
        by_category.setdefault(cat, []).append((pid, price))

    order_id = item_id = 0
    orders, items = [], []
    segment = {c[0]: c[4] for c in customers}
    for _ in range(1500):
        cid = rng.choices(active, weights)[0]
        first_day = max(0, (datetime.date.fromisoformat(signup[cid]) - YEAR_START).days)
        day = rng.randint(first_day, 365)
        month = min(12, 1 + max(i for i in range(12) if _month_start_day(i + 1) <= day))
        channel = rng.choices(CHANNELS, [0.5, 0.35, 0.15])[0]
        if rng.random() < CANCEL_RATE[channel]:
            status = "cancelled"
        elif day >= 345 and rng.random() < 0.6:
            status = "pending"
        elif rng.random() < 0.03:
            status = "refunded"
        else:
            status = "completed"
        order_id += 1
        orders.append((order_id, cid, _date_from_day(day), status, channel))

        # Fitness share rises from about 8% in January to about 40% in December.
        fitness_share = 0.08 + 0.32 * (month - 1) / 11
        for _ in range(rng.choices([1, 2, 3, 4], [0.45, 0.30, 0.17, 0.08])[0]):
            if rng.random() < fitness_share:
                category = "Fitness"
            else:
                category = rng.choices(["Electronics", "Home", "Books"], [0.4, 0.35, 0.25])[0]
            pid, price = rng.choice(by_category[category])
            unit = round(price * (0.9 if segment[cid] == "business" else 1.0), 2)
            item_id += 1
            items.append((item_id, order_id, pid, rng.choices([1, 2, 3], [0.7, 0.2, 0.1])[0], unit))

    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()
    conn.close()
    os.replace(tmp_path, path)


def ensure_demo_db(path: str = DEFAULT_DB_PATH) -> str:
    """Build the demo database if it is missing or has an old schema. Returns the path."""
    ok = False
    if os.path.exists(path):
        try:
            c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            ok = (c.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
                  and c.execute("SELECT COUNT(*) FROM orders").fetchone()[0] > 0)
            c.close()
        except sqlite3.Error:
            ok = False
    if not ok:
        build_demo_db(path)
    return path


# ---------------------------------------------------------------------------
# Read-only access
# ---------------------------------------------------------------------------

# SQLite authorizer action codes
_SQLITE_OK, _SQLITE_DENY = 0, 1
_SELECT, _READ, _FUNCTION, _RECURSIVE = 21, 20, 31, 33
_ALLOWED_ACTIONS = {_SELECT, _READ, _FUNCTION, _RECURSIVE}
_BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}
_SCHEMA_TABLES = {"sqlite_master", "sqlite_schema"}


def _authorizer(action, arg1, arg2, dbname, source):
    if action not in _ALLOWED_ACTIONS:
        return _SQLITE_DENY
    if action == _FUNCTION and str(arg2).lower() in _BLOCKED_FUNCTIONS:
        return _SQLITE_DENY
    if action == _READ and str(arg1).lower().startswith("sqlite_") and str(arg1).lower() not in _SCHEMA_TABLES:
        return _SQLITE_DENY
    return _SQLITE_OK


@dataclass
class QueryResult:
    ok: bool
    columns: List[str] = field(default_factory=list)
    rows: List[tuple] = field(default_factory=list)
    truncated: bool = False
    error: Optional[str] = None
    seconds: float = 0.0


class ReadOnlyDB:
    """A database connection that can only run one read-only SELECT at a time."""

    def __init__(self, path: str = DEFAULT_DB_PATH, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
                 max_rows: int = MAX_ROWS):
        self.path = path
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows
        uri = f"file:{path}?mode=ro"
        self._lock = threading.Lock()
        self._deadline = float("inf")

        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._conn.set_authorizer(_authorizer)
        self._conn.set_progress_handler(self._check_deadline, 5000)
        # A second read-only connection with no authorizer. Only this module uses it, to
        # describe the schema. It is never exposed to queries from the agents.
        self._meta = sqlite3.connect(uri, uri=True, check_same_thread=False)

    def _check_deadline(self) -> int:
        return 1 if time.monotonic() > self._deadline else 0

    def query(self, sql: str) -> QueryResult:
        """Run one SELECT. Never raises: problems come back in QueryResult.error."""
        text = (sql or "").strip()
        if not text:
            return QueryResult(ok=False, error="Empty query.")
        if len(text) > MAX_QUERY_CHARS:
            return QueryResult(ok=False, error=f"Query is longer than {MAX_QUERY_CHARS} characters.")
        started = time.monotonic()
        with self._lock:
            self._deadline = started + self.timeout_seconds
            try:
                cur = self._conn.execute(text)
                if cur.description is None:
                    # A real SELECT always has result columns. Anything else is not a query.
                    return QueryResult(ok=False, error="Only a single SELECT query is allowed.",
                                       seconds=time.monotonic() - started)
                columns = [d[0] for d in cur.description]
                rows = cur.fetchmany(self.max_rows + 1)
            except sqlite3.ProgrammingError:
                return QueryResult(ok=False, error="Only a single SELECT query is allowed.",
                                   seconds=time.monotonic() - started)
            except sqlite3.DatabaseError as exc:
                message = str(exc)
                if "not authorized" in message or "readonly" in message.lower():
                    message = "Only read-only SELECT queries are allowed."
                elif "interrupted" in message:
                    message = f"The query was stopped after {self.timeout_seconds:g} seconds. Make it simpler."
                return QueryResult(ok=False, error=message, seconds=time.monotonic() - started)
            finally:
                self._deadline = float("inf")
        truncated = len(rows) > self.max_rows
        return QueryResult(ok=True, columns=columns, rows=rows[: self.max_rows], truncated=truncated,
                           seconds=time.monotonic() - started)

    def schema_text(self) -> str:
        """Tables, columns, foreign keys and row counts, as plain text for the agents."""
        lines = []
        tables = [r[0] for r in self._meta.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        for table in tables:
            cols = ", ".join(f"{r[1]} {r[2]}" for r in self._meta.execute(f'PRAGMA table_info("{table}")'))
            fks = [f"{r[3]} -> {r[2]}.{r[4]}" for r in self._meta.execute(f'PRAGMA foreign_key_list("{table}")')]
            count = self._meta.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            line = f"{table}({cols}) -- {count} rows"
            if fks:
                line += f"; foreign keys: {', '.join(fks)}"
            lines.append(line)
        return "\n".join(lines)

    def close(self) -> None:
        self._conn.close()
        self._meta.close()


def _cell(value: Any) -> str:
    if isinstance(value, float):
        value = round(value, 2)
    text = "NULL" if value is None else str(value)
    return text if len(text) <= 60 else text[:57] + "..."


def format_result(result: QueryResult) -> str:
    """Turn a QueryResult into text for a language model."""
    if not result.ok:
        return f"Error: {result.error}"
    if not result.rows:
        return f"(0 rows) columns: {', '.join(result.columns)}"
    lines = [" | ".join(result.columns)]
    lines += [" | ".join(_cell(v) for v in row) for row in result.rows]
    if result.truncated:
        lines.append(f"(showing the first {len(result.rows)} rows, more exist)")
    return "\n".join(lines)
