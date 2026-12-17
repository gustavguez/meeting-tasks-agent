"""Tests the Google ADK version without spending tokens.

A scripted model (a BaseLlm subclass) replays the same 4 turns as the
from-scratch test, as ADK LlmResponses with function calls. ADK's Runner runs
the loop and calls our tools. We also check the call limit and that the tools
reach Gemini and LiteLLM (Claude / GPT) with our schemas.
"""
import asyncio
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(1, str(ROOT))
os.chdir(ROOT)  # tools read notes/ relative to the repo root

from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.models import BaseLlm, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

import tools
from adk_agent import ADK_TOOLS, APP, MAX_TURNS, USER, ask, build_agent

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


class ScriptedModel(BaseLlm):
    """A fake model: each call replays the next scripted turn as an LlmResponse."""
    turns: list
    calls: int = 0

    async def generate_content_async(self, llm_request, stream=False):
        calls = self.turns.pop(0)
        n, self.calls = self.calls, self.calls + 1
        parts = [types.Part(function_call=types.FunctionCall(name=name, args=args, id=f"t{n}{i}"))
                 for i, (name, args) in enumerate(calls)] or [types.Part(text=FINAL)]
        yield LlmResponse(content=types.Content(role="model", parts=parts),
                          usage_metadata=types.GenerateContentResponseUsageMetadata(
                              prompt_token_count=100, candidates_token_count=20))


def new_session(model):
    runner = InMemoryRunner(agent=build_agent(model), app_name=APP)
    return runner, asyncio.run(runner.session_service.create_session(app_name=APP, user_id=USER))


# ----- 1. The full scenario through ADK's Runner -----
tools.TASKS_FILE = tools.Path("tasks_test_adk.json")
tools.TASKS_FILE.unlink(missing_ok=True)
model = ScriptedModel(model="scripted", turns=list(TURNS))
runner, session = new_session(model)
final, calls, tokens_in, tokens_out = asyncio.run(ask(
    runner, session.id, "Leé meeting.md, armá las tareas, planificá mi día con 4 horas "
                        "y mandá lo que tenga fecha a mi calendario"))
for name, _ in calls:
    print(f"  → {name}(...)")
print("Agent:", final)

events = asyncio.run(runner.session_service.get_session(app_name=APP, user_id=USER,
                                                       session_id=session.id)).events
results = [r.response for e in events for r in e.get_function_responses()]
plan = json.loads(results[2]["result"])
data = json.loads(tools.TASKS_FILE.read_text(encoding="utf-8"))
ics = open("tasks_test.ics", encoding="utf-8").read()
assert final == FINAL and model.calls == 4 and len(calls) == 4 and len(results) == 4
assert tokens_in == 400 and tokens_out == 80
assert len(data["tasks"]) == 6 and plan["hours_used"] == 3.5 and ics.count("BEGIN:VEVENT") == 5
tools.TASKS_FILE.unlink()
os.remove("tasks_test.ics")

# ----- 2. The call limit stops a model that never finishes -----
import logging
logging.getLogger("google_adk").setLevel(logging.CRITICAL)  # ADK logs the expected error loudly
looping = ScriptedModel(model="scripted", turns=[[("search_tasks", {})]] * 10)
runner, session = new_session(looping)
try:
    asyncio.run(ask(runner, session.id, "loop forever", max_turns=3))
    raise AssertionError("ADK should have stopped")
except LlmCallsLimitExceededError:
    pass
tools.TASKS_FILE.unlink(missing_ok=True)

# ----- 3. The tools reach Gemini and LiteLLM with our schemas -----
from google.adk.models.lite_llm import _function_declaration_to_tool_param

declaration = ADK_TOOLS[1]._get_declaration()
assert declaration.parameters_json_schema == tools.TOOLS[1]["input_schema"]     # Gemini, native
litellm_tool = _function_declaration_to_tool_param(declaration)                  # Claude / GPT
assert litellm_tool["function"]["parameters"]["properties"] == tools.TOOLS[1]["input_schema"]["properties"]

print(f"\nPlan: {[t['title'] for t in plan['plan']]}")
print("OK: ADK ran the 4 turns, 6 tasks, a 3.5 h plan, 5 events; the call limit works; "
      "Gemini and LiteLLM get our schemas.")
