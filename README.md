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

The agents get a database they can only read:

- The SQL tool accepts a **single `SELECT` query** and nothing else
- The database connection itself is **read-only**, so even a bad query cannot change data
- Each query returns at most 50 rows
- The OpenAI key goes straight into your session's model and is not saved anywhere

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
├── app.py              # Streamlit web page
├── agents.py           # LangGraph agents, tools and database setup
├── requirements.txt    # Python dependencies
└── README.md
```

## Sample database

A small shop database is created automatically:

- `users` (15 rows): `id, name, email, signup_date`
- `orders` (15 rows): `id, user_id, amount, status, order_date`

Questions the Analyst might ask (the model writes its own, so they change from run to run):

- Which users have placed the most orders?
- What is the average order value by month?
- What share of orders are pending, completed or cancelled?
- Which users signed up but never placed an order?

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
