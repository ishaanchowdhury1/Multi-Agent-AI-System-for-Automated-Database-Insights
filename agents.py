"""
Multi-Agent AI System for Automated Database Insights

Three LangGraph agents (analyst, expert, reviewer) run one after another. The order is
fixed, so there is no language model deciding who goes next. A plain-Python controller
runs each agent, checks its output, and retries or falls back when the check fails:

  analyst   needs at least 10 questions        -> else ask again, then continue with fewer
  expert    needs some successful SQL queries  -> else ask again with the errors, then use
                                                  whatever the queries returned
  reviewer  needs a PDF report                 -> else ask again, then build the PDF directly

Every agent has a step limit, the expert has a limit on SQL queries, and the model calls
time out and retry on network errors. Each run has its own tools and its own log, so two
visitors never share state.
"""

import operator
import os
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from checks import extract_questions, findings_from_queries, recent_errors
from db import DEFAULT_DB_PATH, ReadOnlyDB, ensure_demo_db, format_result


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass
class Settings:
    min_questions: int = 10          # the analyst should ask at least this many
    fewest_questions: int = 3        # below this the run stops instead of continuing
    min_queries: int = 3             # the expert should run at least this many good queries
    analyst_attempts: int = 3
    expert_attempts: int = 2
    reviewer_attempts: int = 2
    sql_budget: int = 30             # SQL queries the expert may run in one run
    analyst_steps: int = 10          # LangGraph step limit for each agent run
    expert_steps: int = 50
    reviewer_steps: int = 10
    model: str = "gpt-4o-mini"
    request_timeout: int = 60        # seconds per model call
    model_retries: int = 2           # retries on network errors and rate limits


# ---------------------------------------------------------------------------
# Database handle for the simple case (the web page sets it before building a pipeline)
# ---------------------------------------------------------------------------

def init_db(path: str = None) -> ReadOnlyDB:
    """Make sure the demo database exists and return a read-only handle to it."""
    return ReadOnlyDB(ensure_demo_db(path or DEFAULT_DB_PATH))


_db: Optional[ReadOnlyDB] = None


def set_connection(db: ReadOnlyDB):
    global _db
    _db = db


# ---------------------------------------------------------------------------
# Per-run log and tools
# ---------------------------------------------------------------------------

@dataclass
class RunLog:
    """What happened during one run: every SQL query and every PDF."""
    queries: List[Dict[str, Any]] = field(default_factory=list)
    pdf_paths: List[str] = field(default_factory=list)
    budget: Optional[int] = None
    window_start: int = 0

    def start_window(self, budget: Optional[int]) -> None:
        """Start counting SQL queries against a budget from now on."""
        self.window_start = len(self.queries)
        self.budget = budget

    def window(self) -> List[Dict[str, Any]]:
        return self.queries[self.window_start:]

    def successes(self) -> int:
        return sum(1 for q in self.window() if q["ok"])


def write_pdf(text: str, path: str) -> str:
    """Write `text` to a PDF at `path` and return the path."""
    from fpdf import FPDF
    # The built-in PDF font only supports basic Latin characters,
    # so swap fancy symbols the model likes to write for plain ones.
    replacements = {"\u2022": "-", "\u2013": "-", "\u2014": "-",
                    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", size=12)
    for line in text.split("\n"):
        pdf.multi_cell(0, 10, line, new_x="LMARGIN", new_y="NEXT")
    pdf.output(path)
    return path


def make_tools(get_db: Callable[[], ReadOnlyDB], log: RunLog, pdf_path: Optional[str] = None):
    """
    Build the three tools for one run. They write to `log` and read the database from
    `get_db()`, so nothing is shared between runs. Returns (get_schema, execute_sql,
    generate_pdf_report).
    """
    report_path = pdf_path or f"/tmp/report_{uuid.uuid4().hex[:8]}.pdf"

    @tool
    def get_schema() -> str:
        """Return every table with its columns, foreign keys and row count."""
        return get_db().schema_text()

    @tool
    def execute_sql(query: str) -> str:
        """Run one read-only SELECT query. Returns column names and up to 50 rows, or an error message."""
        if log.budget is not None and len(log.window()) >= log.budget:
            return "Error: the query limit for this run is used up. Write your answer from the results you already have."
        result = get_db().query(query)
        text = format_result(result)
        log.queries.append({"sql": (query or "").strip(), "ok": result.ok, "error": result.error, "text": text})
        return text

    @tool
    def generate_pdf_report(text: str) -> str:
        """Generate a PDF report from text and return its file path."""
        try:
            path = write_pdf(text, report_path)
        except Exception as exc:
            return f"PDF generation failed: {exc}"
        log.pdf_paths.append(path)
        return path

    return get_schema, execute_sql, generate_pdf_report


# Simple module-level tools that use the handle from set_connection(). They keep their own
# log and have no query limit. The pipeline builds its own tools with make_tools instead.
get_schema, execute_sql, generate_pdf_report = make_tools(lambda: _db, RunLog())


# ---------------------------------------------------------------------------
# Agents (each one is a small LangGraph loop: model -> tools -> model ...)
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_subgraph(llm, tools_list, system_prompt: str):
    bound = llm.bind_tools(tools_list)
    sys_msgs = [SystemMessage(content=system_prompt)]

    def agent_node(state: AgentState) -> AgentState:
        response = bound.invoke(sys_msgs + state["messages"])
        return {"messages": [response]}

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools_list))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


ANALYST_PROMPT = (
    "You are a data analyst. Call get_schema once to learn the database. Then write at least 10 "
    "analytical questions that can be answered with SQL on this schema. Put them in one numbered "
    "list, one question per line.")

EXPERT_PROMPT = (
    "You are a data expert. Answer the questions you are given by querying the database with "
    "execute_sql. Each query must be a single SELECT. If a query returns an error, read the message "
    "and fix the query. When you have the results, write a numbered list of answers and include the "
    "actual numbers you found.")

REVIEWER_PROMPT = (
    "You are an expert reviewer. Summarize the database analysis in exactly 8 lines with 2 actionable "
    "insights at the end. Use only numbers that appear in the findings you are given. Then call "
    "generate_pdf_report with your summary.")


def _text(message) -> str:
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


def _final_answer(messages: List[AnyMessage]) -> str:
    """The text of the last AI message that is not just a tool call."""
    for message in reversed(messages):
        if getattr(message, "type", "") == "ai" and not getattr(message, "tool_calls", None) and _text(message).strip():
            return _text(message)
    return ""


def _note(text: str) -> AIMessage:
    return AIMessage(content=f"Check: {text}")


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------

class PipelineState(TypedDict, total=False):
    request: str
    messages: Annotated[list[AnyMessage], add_messages]
    questions: List[str]
    findings: str
    warnings: Annotated[List[str], operator.add]
    status: str


@dataclass
class Pipeline:
    graph: Any
    log: RunLog
    settings: Settings


def build_pipeline(openai_api_key: str = None, llm=None, db: ReadOnlyDB = None,
                   settings: Settings = None) -> Pipeline:
    """
    Build one run's pipeline. Pass `llm` to use another model (the tests pass a scripted fake),
    and `db` to use another database handle (default: the one given to set_connection).
    """
    cfg = settings or Settings()
    if llm is None:
        # The key goes straight into this session's model object. It is NOT put in
        # an environment variable, so other visitors of the app can never see it.
        llm = ChatOpenAI(model=cfg.model, api_key=openai_api_key,
                         timeout=cfg.request_timeout, max_retries=cfg.model_retries)
    handle = db or _db
    if handle is None:
        raise ValueError("No database: call set_connection(init_db()) or pass db=.")

    log = RunLog()
    schema_tool, sql_tool, pdf_tool = make_tools(lambda: handle, log)
    analyst_app = build_subgraph(llm, [schema_tool], ANALYST_PROMPT)
    expert_app = build_subgraph(llm, [schema_tool, sql_tool], EXPERT_PROMPT)
    reviewer_app = build_subgraph(llm, [pdf_tool], REVIEWER_PROMPT)

    def run(app, messages, steps):
        """Run one agent. Returns (new messages, ran_out_of_steps)."""
        try:
            result = app.invoke({"messages": messages}, {"recursion_limit": steps})
        except GraphRecursionError:
            return [], True
        return result["messages"][len(messages):], False

    def analyst_node(state: PipelineState):
        context = HumanMessage(content=f"User request: {state['request']}")
        out, feedback, questions = [], None, []
        for attempt in range(1, cfg.analyst_attempts + 1):
            messages = [context] + ([HumanMessage(content=feedback)] if feedback else [])
            new, ran_out = run(analyst_app, messages, cfg.analyst_steps)
            out += new
            questions = extract_questions(_final_answer(new)) if not ran_out else questions
            if len(questions) >= cfg.min_questions:
                break
            reason = ("ran out of steps" if ran_out
                      else f"gave {len(questions)} questions, at least {cfg.min_questions} are needed")
            if attempt < cfg.analyst_attempts:
                out.append(_note(f"the analyst {reason}. Asking again (attempt {attempt} of {cfg.analyst_attempts})."))
                feedback = (f"Your last answer {reason}. Call get_schema once if you need it, then give at least "
                            f"{cfg.min_questions} analytical questions as a numbered list, one per line.")
        warnings = []
        if len(questions) < cfg.fewest_questions:
            out.append(_note(f"the analyst produced only {len(questions)} usable questions, so the run was stopped."))
            return {"messages": out, "questions": questions, "status": "failed",
                    "warnings": ["The analyst did not produce enough questions."]}
        if len(questions) < cfg.min_questions:
            warnings.append(f"Continued with {len(questions)} questions instead of {cfg.min_questions}.")
            out.append(_note(warnings[-1]))
        return {"messages": out, "questions": questions, "warnings": warnings, "status": "running"}

    def expert_node(state: PipelineState):
        numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(state["questions"], 1))
        context = HumanMessage(content=f"User request: {state['request']}\n\nQuestions to answer with SQL:\n{numbered}")
        log.start_window(cfg.sql_budget)
        out, feedback, answer = [], None, ""
        for attempt in range(1, cfg.expert_attempts + 1):
            messages = [context] + ([HumanMessage(content=feedback)] if feedback else [])
            new, ran_out = run(expert_app, messages, cfg.expert_steps)
            out += new
            answer = _final_answer(new) or answer
            if log.successes() >= cfg.min_queries and answer:
                break
            reason = "ran out of steps" if ran_out else f"only {log.successes()} queries worked, at least {cfg.min_queries} are needed"
            if attempt < cfg.expert_attempts:
                out.append(_note(f"the expert {reason}. Asking again (attempt {attempt} of {cfg.expert_attempts})."))
                errors = recent_errors(log.window())
                feedback = (f"Your last run {reason}. Use get_schema to check table and column names, then run "
                            "more SELECT queries and answer the questions.")
                if errors:
                    feedback += " Recent SQL errors: " + " | ".join(errors)
        good = log.successes()
        if good == 0:
            out.append(_note("none of the expert's SQL queries worked, so the run was stopped."))
            return {"messages": out, "status": "failed", "findings": "",
                    "warnings": ["The expert could not run any SQL query."]}
        warnings, findings = [], answer
        if not answer:
            findings = findings_from_queries(log.window())
            warnings.append("The expert wrote no final answer, so its raw SQL results were passed on.")
        if good < cfg.min_queries:
            warnings.append(f"Only {good} SQL queries worked (wanted {cfg.min_queries}).")
        for warning in warnings:
            out.append(_note(warning))
        return {"messages": out, "findings": findings, "warnings": warnings, "status": "running"}

    def reviewer_node(state: PipelineState):
        numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(state["questions"], 1))
        context = HumanMessage(content=(f"User request: {state['request']}\n\nQuestions:\n{numbered}\n\n"
                                        f"Findings from the database:\n{state['findings']}"))
        out, feedback, summary = [], None, ""
        for attempt in range(1, cfg.reviewer_attempts + 1):
            before = len(log.pdf_paths)
            messages = [context] + ([HumanMessage(content=feedback)] if feedback else [])
            new, ran_out = run(reviewer_app, messages, cfg.reviewer_steps)
            out += new
            summary = _final_answer(new) or summary
            if len(log.pdf_paths) > before:
                return {"messages": out, "status": "done"}
            if attempt < cfg.reviewer_attempts:
                out.append(_note(f"no PDF was created. Asking the reviewer again (attempt {attempt} of {cfg.reviewer_attempts})."))
                feedback = "You did not create the report. Write the summary and call generate_pdf_report with it."
        # The reviewer never produced a PDF. Build it directly from the best text available.
        fallback_text = summary or state["findings"]
        warning = "The reviewer did not create a PDF, so the report was built directly from its summary."
        try:
            path = write_pdf(fallback_text, f"/tmp/report_{uuid.uuid4().hex[:8]}.pdf")
            log.pdf_paths.append(path)
            out += [_note(warning), AIMessage(content=path)]
            return {"messages": out, "status": "done", "warnings": [warning]}
        except Exception as exc:
            message = f"The PDF could not be created: {exc}"
            out.append(_note(message))
            return {"messages": out, "status": "failed", "warnings": [message]}

    def stop_if_failed(next_node: str):
        return lambda state: END if state.get("status") == "failed" else next_node

    graph = StateGraph(PipelineState)
    graph.add_node("analyst", analyst_node)
    graph.add_node("expert", expert_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_edge(START, "analyst")
    graph.add_conditional_edges("analyst", stop_if_failed("expert"), ["expert", END])
    graph.add_conditional_edges("expert", stop_if_failed("reviewer"), ["reviewer", END])
    graph.add_edge("reviewer", END)
    return Pipeline(graph=graph.compile(), log=log, settings=cfg)


def run_pipeline(pipeline: Pipeline, user_prompt: str):
    """Run the pipeline and yield (agent name, new messages) as each agent finishes."""
    for output in pipeline.graph.stream({"request": user_prompt}, stream_mode="updates"):
        for node, value in output.items():
            yield node, (value or {}).get("messages", [])
