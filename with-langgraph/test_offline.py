"""Tests the LangGraph version without spending tokens.

A scripted chat model replays the same 4 turns as the from-scratch test, as
LangChain AIMessages with tool calls. The graph runs the loop, ToolNode calls
our tools. We also check the recursion limit and that both chat models turn
our tools into the right request format.
"""
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(1, str(ROOT))
os.chdir(ROOT)  # tools read notes/ relative to the repo root

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

import tools
from langgraph_agent import LC_TOOLS, MAX_TURNS, build_graph

today = date.today()
in_days = lambda n: (today + timedelta(days=n)).isoformat()
TASKS = [
    {"title": "Enviar textos de la home al cliente", "project": "Lanzamiento web",
     "priority": "high", "due": in_days(1), "hours": 0.5},
    {"title": "Revisar formulario de contacto en iPhone", "project": "Lanzamiento web",
     "priority": "high", "due": in_days(2), "hours": 2},
    {"title": "Instalar certificado SSL del dominio nuevo", "project": "Lanzamiento web",
     "priority": "high", "due": in_days(4), "hours": 1},
    {"title": "Hacer deploy a producción", "project": "Lanzamiento web",
     "priority": "medium", "due": in_days(6), "hours": 2},
    {"title": "Armar presupuesto anual de hosting", "project": "Finanzas",
     "priority": "medium", "due": in_days(20), "hours": 3},
    {"title": "Diseñar newsletter de lanzamiento", "project": "Lanzamiento web",
     "priority": "low", "hours": 4},
]
TURNS = [
    [("read_notes", {"filename": "meeting.md"})],
    [("add_tasks", {"tasks": TASKS})],
    [("plan_day", {"available_hours": 4}), ("export_calendar", {"filename": "tasks_test.ics"})],
    [],
]
FINAL = "Creé 6 tareas. Hoy te entran 3 (3,5 h) y exporté 5 al calendario."


def ai_message(n, calls):
    if not calls:
        return AIMessage(FINAL)
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"t{n}{i}", "type": "tool_call"}
                                     for i, (name, args) in enumerate(calls)])


class ScriptedChatModel(FakeMessagesListChatModel):
    """A fake chat model: each call returns the next scripted AIMessage."""

    def bind_tools(self, tools, **kwargs):
        return self  # the script already knows which tools it calls


# ----- 1. The full scenario through the graph -----
tools.TASKS_FILE = tools.Path("tasks_test_langgraph.json")
tools.TASKS_FILE.unlink(missing_ok=True)
model = ScriptedChatModel(responses=[ai_message(n, c) for n, c in enumerate(TURNS)])
app = build_graph(model)
state = app.invoke({"messages": [HumanMessage("Leé meeting.md, armá las tareas, planificá mi día con "
                                              "4 horas y mandá lo que tenga fecha a mi calendario")]},
                   {"recursion_limit": 2 * MAX_TURNS + 1})

for m in state["messages"]:
    for call in getattr(m, "tool_calls", []) or []:
        print(f"  → {call['name']}(...)")
print("Agent:", state["messages"][-1].text)

results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
plan = json.loads(results[2].content)
data = json.loads(tools.TASKS_FILE.read_text(encoding="utf-8"))
ics = open("tasks_test.ics", encoding="utf-8").read()
assert state["messages"][-1].text == FINAL and len(results) == 4
assert all(r.status == "success" for r in results)
assert len(data["tasks"]) == 6 and plan["hours_used"] == 3.5 and ics.count("BEGIN:VEVENT") == 5
tools.TASKS_FILE.unlink()
os.remove("tasks_test.ics")

# ----- 2. The recursion limit stops a model that never finishes -----
looping = build_graph(ScriptedChatModel(responses=[ai_message(n, [("search_tasks", {})]) for n in range(20)]))
try:
    looping.invoke({"messages": [HumanMessage("loop forever")]}, {"recursion_limit": 2 * 3 + 1})
    raise AssertionError("the graph should have stopped")
except GraphRecursionError:
    pass
tools.TASKS_FILE.unlink(missing_ok=True)

# ----- 3. LangChain's chat models send our schemas in each API's format -----
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

anthropic_tools = ChatAnthropic(model="m", api_key="x").bind_tools(LC_TOOLS).kwargs["tools"]
openai_bound = ChatOpenAI(model="m", api_key="x", use_responses_api=True).bind_tools(LC_TOOLS)
openai_req = openai_bound.bound._get_request_payload([HumanMessage("hi")], **openai_bound.kwargs)
assert anthropic_tools[1]["input_schema"] == tools.TOOLS[1]["input_schema"]
assert openai_req["tools"][1]["parameters"] == tools.TOOLS[1]["input_schema"]

print(f"\nPlan: {[t['title'] for t in plan['plan']]}")
print("OK: the graph ran the 4 turns, 6 tasks, a 3.5 h plan, 5 events; the recursion limit works; "
      "Anthropic and OpenAI requests carry our schemas.")
