"""
A scripted stand-in for the OpenAI model, so the whole pipeline can be tested offline.

Give it a script for each agent role. Every time that agent calls the model, the next step
of its script is returned. When a script runs out, its last step repeats. A step is an
AIMessage (use `say` or `call`) or a function that takes the message list and returns one.
"""

import itertools

from langchain_core.messages import AIMessage

_ids = itertools.count(1)


def say(text):
    return AIMessage(content=text)


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}])


def questions(n):
    return "Here are my questions:\n" + "\n".join(
        f"{i}. What does the data show about topic number {i} in the shop?" for i in range(1, n + 1))


class ScriptedLLM:
    ROLES = (("data analyst", "analyst"), ("data expert", "expert"), ("expert reviewer", "reviewer"))

    def __init__(self, scripts):
        self.scripts = scripts
        self.calls = {role: 0 for role in scripts}
        self.inputs = {role: [] for role in scripts}

    def bind_tools(self, tools, **kwargs):
        return self

    def _role(self, messages):
        system = str(messages[0].content).lower()
        for marker, role in self.ROLES:
            if marker in system:
                return role
        raise AssertionError(f"unknown agent: {system[:60]}")

    def invoke(self, messages, config=None, **kwargs):
        role = self._role(messages)
        self.inputs[role].append([str(m.content) for m in messages])
        script = self.scripts[role]
        step = script[min(self.calls[role], len(script) - 1)]
        self.calls[role] += 1
        return step(messages) if callable(step) else step.model_copy(update={"id": None})


GOOD_SQL = [
    "SELECT channel, COUNT(*) AS orders FROM orders GROUP BY channel",
    "SELECT status, COUNT(*) AS n FROM orders GROUP BY status",
    "SELECT category, COUNT(*) AS products FROM products GROUP BY category",
    "SELECT COUNT(*) AS customers FROM customers",
]

SUMMARY = "\n".join(f"Line {i}: a finding from the data." for i in range(1, 9)) + "\nInsight 1: act.\nInsight 2: act."


def happy_scripts():
    return {
        "analyst": [call("get_schema"), say(questions(10))],
        "expert": [call("execute_sql", query=GOOD_SQL[0]), call("execute_sql", query=GOOD_SQL[1]),
                   call("execute_sql", query=GOOD_SQL[2]), say("1. Web leads. 2. Most orders are completed.")],
        "reviewer": [call("generate_pdf_report", text=SUMMARY), say("Report written.")],
    }
