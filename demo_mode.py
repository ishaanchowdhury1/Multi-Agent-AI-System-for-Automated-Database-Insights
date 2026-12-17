"""
Offline demo mode: a scripted stand-in for the language model.

NO AI MODEL IS USED HERE. The questions and the SQL queries are written by hand below.
What is real: every query runs through the same read-only SQL layer and the same
checked pipeline as the live mode, and every number in the report is computed from the
database when the demo runs (nothing is typed in by hand). What is scripted: which
questions get asked, which SQL gets run, and how the sentences are worded.

It exists so that anyone can see the whole pipeline work without an API key.
"""

import itertools
from typing import Callable, List, NamedTuple

from langchain_core.messages import AIMessage

from db import ReadOnlyDB

_ids = itertools.count(1)

_REVENUE = "SUM(oi.quantity * oi.unit_price)"


class Step(NamedTuple):
    question: str
    sql: str
    describe: Callable[[list], str]


def _pairs(rows, unit="", digits=None):
    parts = []
    for label, value in rows:
        shown = f"{value:,.{digits}f}" if digits is not None else f"{value:,}"
        parts.append(f"{label} {shown}{unit}")
    return ", ".join(parts)


def _by_channel(rows):
    return "Orders by channel: " + _pairs(rows) + "."


def _cancellation(rows):
    (top, top_pct), (low, low_pct) = rows[0], rows[-1]
    return f"Cancellation rate is highest for {top} ({top_pct}%) and lowest for {low} ({low_pct}%)."


def _monthly(rows):
    best, worst = max(rows, key=lambda r: r[1]), min(rows, key=lambda r: r[1])
    total = sum(value for _, value in rows)
    return (f"Completed-order revenue in 2024 was {total:,.0f}; the best month was {best[0]} "
            f"({best[1]:,.0f}) and the weakest was {worst[0]} ({worst[1]:,.0f}).")


def _categories(rows):
    return "Revenue by category: " + _pairs(rows, digits=0) + "."


def _fitness(rows):
    shares = dict(rows)
    return (f"Fitness share of revenue went from {shares['H1']}% in the first half to "
            f"{shares['H2']}% in the second half.")


def _never(rows):
    never, total = rows[0]
    return f"{never} of {total} customers ({100 * never / total:.0f}%) never placed an order."


def _concentration(rows):
    top, total = rows[0]
    return f"The 30 busiest customers (10% of all customers) placed {top} of {total} orders ({100 * top / total:.0f}%)."


def _segments(rows):
    return "Average completed-order value by customer segment: " + _pairs(rows, digits=2) + "."


def _products(rows):
    return "Most units sold: " + _pairs(rows) + "."


def _statuses(rows):
    return "Orders by status: " + _pairs(rows) + "."


STEPS: List[Step] = [
    Step("How many orders came through each sales channel?",
         "SELECT channel, COUNT(*) AS orders FROM orders GROUP BY channel ORDER BY orders DESC",
         _by_channel),
    Step("Which sales channel has the highest cancellation rate?",
         "SELECT channel, ROUND(100.0 * SUM(status = 'cancelled') / COUNT(*), 1) AS cancelled_pct "
         "FROM orders GROUP BY channel ORDER BY cancelled_pct DESC",
         _cancellation),
    Step("How does revenue from completed orders change month by month?",
         f"SELECT substr(o.order_date, 1, 7) AS month, ROUND({_REVENUE}, 0) AS revenue "
         "FROM orders o JOIN order_items oi ON oi.order_id = o.id "
         "WHERE o.status = 'completed' GROUP BY month ORDER BY month",
         _monthly),
    Step("Which product category earns the most revenue?",
         f"SELECT p.category, ROUND({_REVENUE}, 0) AS revenue "
         "FROM orders o JOIN order_items oi ON oi.order_id = o.id JOIN products p ON p.id = oi.product_id "
         "WHERE o.status = 'completed' GROUP BY p.category ORDER BY revenue DESC",
         _categories),
    Step("Is the Fitness category gaining share of sales during the year?",
         "SELECT CASE WHEN o.order_date < '2024-07-01' THEN 'H1' ELSE 'H2' END AS half, "
         "ROUND(100.0 * SUM(CASE WHEN p.category = 'Fitness' THEN oi.quantity * oi.unit_price ELSE 0 END) "
         "/ SUM(oi.quantity * oi.unit_price), 1) AS fitness_share_pct "
         "FROM orders o JOIN order_items oi ON oi.order_id = o.id JOIN products p ON p.id = oi.product_id "
         "WHERE o.status = 'completed' GROUP BY half ORDER BY half",
         _fitness),
    Step("How many customers signed up but never placed an order?",
         "SELECT COUNT(*) AS never_ordered, (SELECT COUNT(*) FROM customers) AS total_customers "
         "FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id)",
         _never),
    Step("How concentrated are orders among the busiest customers?",
         "SELECT SUM(n) AS top_orders, (SELECT COUNT(*) FROM orders) AS all_orders FROM "
         "(SELECT COUNT(*) AS n FROM orders GROUP BY customer_id ORDER BY n DESC LIMIT 30)",
         _concentration),
    Step("Do business customers spend more per order than consumers?",
         f"SELECT c.segment, ROUND(AVG(t.total), 2) AS avg_order_value FROM customers c JOIN "
         f"(SELECT o.id, o.customer_id, {_REVENUE} AS total FROM orders o "
         "JOIN order_items oi ON oi.order_id = o.id WHERE o.status = 'completed' GROUP BY o.id) t "
         "ON t.customer_id = c.id GROUP BY c.segment ORDER BY avg_order_value DESC",
         _segments),
    Step("Which five products sell the most units?",
         "SELECT p.name, SUM(oi.quantity) AS units FROM order_items oi JOIN products p ON p.id = oi.product_id "
         "GROUP BY p.id ORDER BY units DESC LIMIT 5",
         _products),
    Step("How are orders split by status?",
         "SELECT status, COUNT(*) AS orders FROM orders GROUP BY status ORDER BY orders DESC",
         _statuses),
]


def run_steps(handle: ReadOnlyDB):
    """Run every step's SQL and return a list of (step, rows)."""
    out = []
    for step in STEPS:
        result = handle.query(step.sql)
        if not result.ok:
            raise RuntimeError(f"Demo query failed: {result.error}")
        out.append((step, result.rows))
    return out


def findings(handle: ReadOnlyDB) -> List[str]:
    """One numbered sentence per question, with numbers computed from the database."""
    return [f"{i}. {step.describe(rows)}" for i, (step, rows) in enumerate(run_steps(handle), 1)]


def summary(handle: ReadOnlyDB) -> str:
    """The reviewer's report: 8 finding lines and 2 insights, all from computed numbers."""
    computed = run_steps(handle)
    sentences = [step.describe(rows) for step, rows in computed]
    chosen = [sentences[i] for i in (0, 1, 2, 3, 4, 5, 6, 7)]
    cancel = computed[1][1]
    never, total = computed[5][1][0]
    insight_1 = (f"Insight 1: Look into {cancel[0][0]} cancellations, which run at {cancel[0][1]}% "
                 f"against {cancel[-1][1]}% for {cancel[-1][0]}.")
    insight_2 = f"Insight 2: Re-engage the {never} customers (of {total}) who signed up but never ordered."
    return "\n".join(chosen + [insight_1, insight_2])


def _call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"demo_{next(_ids)}", "type": "tool_call"}])


class DemoLLM:
    """Looks like a chat model to the pipeline, but just follows the script above."""

    ROLES = (("data analyst", "analyst"), ("data expert", "expert"), ("expert reviewer", "reviewer"))

    def __init__(self, handle: ReadOnlyDB):
        self.handle = handle

    def bind_tools(self, tools, **kwargs):
        return self

    def _role(self, messages):
        system = str(messages[0].content).lower()
        for marker, role in self.ROLES:
            if marker in system:
                return role
        raise ValueError("unknown agent")

    def invoke(self, messages, config=None, **kwargs):
        role = self._role(messages)
        tool_results = sum(1 for m in messages if getattr(m, "type", "") == "tool")
        if role == "analyst":
            if tool_results == 0:
                return _call("get_schema")
            return AIMessage(content="Here are my questions:\n" + "\n".join(
                f"{i}. {step.question}" for i, step in enumerate(STEPS, 1)))
        if role == "expert":
            if tool_results < len(STEPS):
                return _call("execute_sql", query=STEPS[tool_results].sql)
            return AIMessage(content="\n".join(findings(self.handle)))
        if tool_results == 0:
            return _call("generate_pdf_report", text=summary(self.handle))
        return AIMessage(content="Report written.")
