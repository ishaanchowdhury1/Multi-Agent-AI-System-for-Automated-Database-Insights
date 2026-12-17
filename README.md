# Multi-Agent AI System for Automated Database Insights

A working prototype of a small team of AI agents that analyzes a SQLite database on its own. An **Analyst** asks questions, an **Expert** answers them with live SQL, a **Reviewer** writes a short summary, and a **Supervisor** decides who goes next. The result is a downloadable PDF report. Built with LangGraph, GPT-4o-mini and Streamlit.

**Live demo:** https://multi-agent-db-insights.streamlit.app/
You need your own OpenAI API key. Paste it in the sidebar. It is used only for your session and is never saved in the code or on disk.

## How it works

```
User Prompt
     │
     ▼
┌─────────────┐
│  Supervisor  │  ← decides which agent runs next
└──────┬──────┘
       │
  ┌────┴─────────────────────┐
  │          │               │
  ▼          ▼               ▼
Analyst    Expert         Reviewer
  │          │               │
Asks 10+   Answers via    Writes summary
questions  SQL queries    and the PDF
```

| Agent | Role | Tools |
|-------|------|-------|
| Supervisor | Routes the work: Analyst, then Expert, then Reviewer | Structured routing |
| Analyst | Reads the schema and asks at least 10 analytical questions | `get_schema` |
| Expert | Answers those questions by querying the database | `get_schema`, `execute_sql` |
| Reviewer | Writes an 8-line summary with 2 actionable insights and makes the PDF | `generate_pdf_report` |

## Features

- Multi-agent loop built with LangGraph (a supervisor plus three agent sub-graphs)
- Live streaming of each agent's output in the web page
- PDF report you can download from the page
- Clear error messages for a wrong key, no credit or no connection

## Safety

The agents get a database they can only read. This is enforced inside SQLite, not by checking the text of the query:

- The database file is opened **read-only** (`mode=ro`), so SQLite itself refuses any write.
- A SQLite **authorizer** allows only `SELECT` and column reads. `INSERT`, `DROP`, `PRAGMA`, `ATTACH`, `VACUUM`, `load_extension` and everything else is refused before it runs.
- Only **one statement** runs at a time, and anything that is not a real `SELECT` is refused.
- A **3-second time limit** stops runaway queries, and each query returns at most **50 rows**.
- The OpenAI key goes straight into your session's model and is not saved anywhere.

Tested: 35 attack queries (drops, deletes, inserts, stacked statements, `ATTACH`, `PRAGMA writable_schema`, writes hidden in a `WITH`, `load_extension`, runaway recursion and more) are all refused, and the database file is byte-for-byte unchanged afterwards. 16 realistic analytics queries (joins, `WITH`, window functions, a `;` inside a text value) are all allowed.

## Run it locally

You need Python 3.10 or newer.

```bash
git clone https://github.com/ishaanchowdhury1/Multi-Agent-AI-System-for-Automated-Database-Insights.git
cd Multi-Agent-AI-System-for-Automated-Database-Insights
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 and enter your OpenAI API key in the sidebar.

## Project structure

```
├── app.py                  # Streamlit web page
├── agents.py               # LangGraph agents and their tools
├── db.py                   # Demo database and the read-only SQL layer
├── conftest.py             # Lets pytest import the modules
├── tests/                  # 73 tests
├── requirements.txt        # Python dependencies
├── requirements-dev.txt    # Adds pytest
└── README.md
```

Run the tests with `pip install -r requirements-dev.txt` and then `pytest`. They need no API key and no network.

## Sample database

A made-up shop database is built automatically from a fixed random seed, so every run has the same rows:

- `customers` (300 rows): `id, name, email, city, segment, signup_date`
- `products` (24 rows): `id, name, category, price`
- `orders` (1,500 rows, all in 2024): `id, customer_id, order_date, status, channel`
- `order_items` (about 2,800 rows): `id, order_id, product_id, quantity, unit_price`

A few patterns are planted on purpose, so the agents have something real to find, and the tests check that they are there: orders from the mobile app are cancelled about 3 times as often as web orders (about 20% against 7%), Fitness products gain share of sales over the year, about a quarter of customers never order, and a small group of customers places a large share of the orders.

Questions the Analyst might ask (the model writes its own, so they change from run to run):

- Which channel has the highest cancellation rate?
- How does revenue change month by month?
- Which product categories are growing?
- Which customers signed up but never placed an order?

## Tech stack

| Library | Purpose |
|---------|---------|
| langgraph | Agent orchestration |
| langchain, langchain-openai | LLM framework and OpenAI connection |
| openai (GPT-4o-mini) | The model behind every agent |
| fpdf2 | PDF generation |
| streamlit | Web page |

## Limitations

- It works on the built-in sample database only. It does not connect to your own database yet.
- The Supervisor is a language model, so routing is not guaranteed. A run can occasionally stop early.
- Answers come from an AI model. Check the SQL steps shown on the page before trusting a number.
- Each run uses your own OpenAI credit.

## License

MIT License. See the `LICENSE` file.

## Author

Ishaan Chowdhury · [@ishaanchowdhury1](https://github.com/ishaanchowdhury1)
