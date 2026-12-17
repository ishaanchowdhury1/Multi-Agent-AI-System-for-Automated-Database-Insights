# Multi-Agent AI System for Automated Database Insights

A working prototype of a small team of AI agents that analyzes a SQLite database on its own. An **Analyst** asks questions, an **Expert** answers them with live SQL, and a **Reviewer** writes a short summary. A controller runs them in a fixed order, checks each result and retries when a check fails. The result is a downloadable PDF report. Built with LangGraph, GPT-4o-mini and Streamlit.

**Live demo:** https://multi-agent-db-insights.streamlit.app/

Two modes, chosen in the sidebar:

- **Offline demo (default, no key needed).** A scripted stand-in replaces the language model, so you can watch the whole pipeline run, see every SQL query and download the PDF. **No AI model is used in this mode.** The questions and SQL are written by hand. The numbers are computed live from the database, through the same read-only layer and checked pipeline as the live mode.
- **Live.** Paste your own OpenAI API key and GPT-4o-mini writes the questions and the SQL. The key is used only for your session and is never saved in the code or on disk.

## How it works

```
User request
     │
     ▼
 Analyst ──► check: at least 10 questions?  ──► retry, or continue with fewer, or stop
     │
     ▼
 Expert  ──► check: enough SQL queries worked? ──► retry with the errors, or use the raw results
     │
     ▼
 Reviewer ─► check: was a PDF created?  ──► retry, or build the PDF directly
     │
     ▼
 PDF report
```

| Agent | Role | Tools |
|-------|------|-------|
| Analyst | Reads the schema and asks at least 10 analytical questions | `get_schema` |
| Expert | Answers those questions by querying the database | `get_schema`, `execute_sql` |
| Reviewer | Writes an 8-line summary with 2 actionable insights and makes the PDF | `generate_pdf_report` |

The three agents are LangGraph agents. The order is always analyst, expert, reviewer, so no language model decides the routing. The controller is a LangGraph state machine written in plain Python, which makes a run cheaper and more predictable.

## Features

- Multi-agent pipeline built with LangGraph (three agents and a checking controller)
- Live streaming of each agent's output in the web page
- A **SQL audit trail**: every query the agents ran, with its rows, or the reason it was refused
- An offline demo mode, so the app can be tried without a key
- PDF report you can download from the page
- Clear error messages for a wrong key, no credit or no connection
- Fault tolerance that is covered by tests (see the next section)

## When something goes wrong

Every row below is tested offline with a scripted fake model, which forces the failure on purpose.

| Failure | What happens |
|---------|--------------|
| The analyst gives too few questions | It is asked again. After 3 tries the run continues with 3 or more questions, or stops cleanly with fewer |
| The expert writes bad SQL | The error goes back to the model, which can fix the query. If too few queries worked, it is asked again and told the errors |
| The expert never writes a final answer or runs out of steps | The raw results of its SQL queries are passed on to the reviewer |
| The expert loops forever | A budget of 30 SQL queries per run and a step limit per agent stop it |
| The model tries `DROP` or `DELETE` | The query is refused and the database is unchanged |
| The reviewer does not create a PDF | It is asked again, then the PDF is built directly from its summary |
| Nothing useful can be done (no questions, no working query) | The run stops with a clear message and does not call the later agents |
| Two people use the app at the same time | Each run has its own tools, log and report file, so reports never overwrite each other |
| A wrong key, no credit, no network | The error is shown. Model calls time out after 60 seconds and retry twice on network errors |

These checks protect against an agent failing to finish its job. They do not check that an answer is correct.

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

Open http://localhost:8501. The offline demo works straight away. For the live mode, pick it in the sidebar and enter your OpenAI API key.

## Project structure

```
├── app.py                  # Streamlit web page
├── agents.py               # LangGraph agents, tools and the checking pipeline
├── checks.py               # Pure checks on agent output (question extraction and so on)
├── demo_mode.py            # Scripted stand-in for the model (offline demo, no AI)
├── db.py                   # Demo database and the read-only SQL layer
├── conftest.py             # Lets pytest import the modules
├── tests/                  # 105 tests, with a scripted fake model in fake_llm.py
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

Questions the Analyst might ask (the live model writes its own, so they change from run to run):

- Which channel has the highest cancellation rate?
- How does revenue change month by month?
- Which product categories are growing?
- Which customers signed up but never placed an order?

## Tech stack

| Library | Purpose |
|---------|---------|
| langgraph | Agent orchestration |
| langchain, langchain-openai | LLM framework and OpenAI connection |
| openai (GPT-4o-mini) | The model behind every agent in live mode |
| fpdf2 | PDF generation |
| streamlit | Web page |

## Limitations

- It works on the built-in sample database only. It does not connect to your own database yet.
- The pipeline is tested with scripted models, not with real GPT-4o-mini output. The live mode has not been benchmarked: how often the real model writes correct SQL has not been measured yet.
- The offline demo shows the pipeline, the safety layer and the report, but it is a script. It says nothing about how good the model is.
- The checks make sure each agent finishes its job. They do not check that its numbers are right.
- Answers from the live mode come from an AI model. Check the SQL steps shown on the page before trusting a number.
- The live mode uses your own OpenAI credit.

## License

MIT License. See the `LICENSE` file.

## Author

Ishaan Chowdhury · [@ishaanchowdhury1](https://github.com/ishaanchowdhury1)
