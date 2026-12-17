"""
Multi-Agent AI System for Automated Database Insights
Core agent logic — separated from UI layer for clean architecture.
"""

import os
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, AnyMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from db import DEFAULT_DB_PATH, ReadOnlyDB, ensure_demo_db, format_result


# ---------------------------------------------------------------------------
# Database (see db.py: read-only, authorizer, time limit, 50-row cap)
# ---------------------------------------------------------------------------

def init_db(path: str = None) -> ReadOnlyDB:
    """Make sure the demo database exists and return a read-only handle to it."""
    return ReadOnlyDB(ensure_demo_db(path or DEFAULT_DB_PATH))


_db: ReadOnlyDB = None


def set_connection(db: ReadOnlyDB):
    global _db
    _db = db


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def get_schema() -> str:
    """Return every table with its columns, foreign keys and row count."""
    return _db.schema_text()


@tool
def execute_sql(query: str) -> str:
    """Run one read-only SELECT query. Returns column names and up to 50 rows, or an error message."""
    return format_result(_db.query(query))


@tool
def generate_pdf_report(text: str, filename: str = "report.pdf") -> str:
    """Generate a PDF report from text and return its file path."""
    from fpdf import FPDF
    try:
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
        file_path = f"/tmp/{os.path.basename(filename)}"
        pdf.output(file_path)
        return file_path
    except Exception as e:
        return f"PDF generation failed: {str(e)}"


# ---------------------------------------------------------------------------
# State definitions
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

class SupervisorState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next_node: Literal["analyst", "expert", "reviewer", "END"]


# ---------------------------------------------------------------------------
# Generic subgraph builder
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def build_pipeline(openai_api_key: str):
    # The key goes straight into this session's model object. It is NOT put in
    # an environment variable, so other visitors of the app can never see it.
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_api_key)

    analyst_app = build_subgraph(llm, [get_schema],
        "You are a data analyst. Use get_schema to understand the database, "
        "then ask at least 10 insightful analytical questions in one response.")

    expert_app = build_subgraph(llm, [get_schema, execute_sql],
        "You are a data expert. Answer the analyst's questions by querying the database with execute_sql.")

    reviewer_app = build_subgraph(llm, [generate_pdf_report],
        "You are an expert reviewer. Summarize the database analysis in exactly 8 lines "
        "with 2 actionable insights at the end. Then call generate_pdf_report with your summary.")

    # Supervisor
    class AgentSelector(BaseModel):
        next_node: Literal["analyst", "expert", "reviewer", "END"] = Field(
            description="Which agent to route to next, or END when done.")

    selector_llm = llm.with_structured_output(AgentSelector)
    supervisor_sys = [SystemMessage(content=(
        "You are a supervisor orchestrating analyst, expert, and reviewer agents. "
        "Always run them in order: analyst first, then expert, then reviewer, then END."))]

    def supervisor(state: SupervisorState) -> SupervisorState:
        response = selector_llm.invoke(supervisor_sys + state["messages"])
        return {
            "messages": [AIMessage(content=f"Routing to: {response.next_node}")],
            "next_node": response.next_node,
        }

    def route(state: SupervisorState):
        return "__end__" if state.get("next_node") == "END" else state["next_node"]

    graph = StateGraph(SupervisorState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("analyst", analyst_app)
    graph.add_node("expert", expert_app)
    graph.add_node("reviewer", reviewer_app)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route)
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("expert", "supervisor")
    graph.add_edge("reviewer", "supervisor")
    return graph.compile()


def run_pipeline(pipeline, user_prompt: str):
    inputs = {"messages": [HumanMessage(content=user_prompt)]}
    for output in pipeline.stream(inputs):
        for node, value in output.items():
            yield node, value.get("messages", [])
