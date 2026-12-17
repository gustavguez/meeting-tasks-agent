"""Tests the Strands version without spending tokens.

A scripted Model replays the same 4 turns as the from-scratch test, as Strands
stream events. Strands runs its own loop, calls our tools and keeps the history.
We also check that Strands' Anthropic and OpenAI adapters turn our tools into
the right request format.
"""
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(1, str(ROOT))
os.chdir(ROOT)  # tools read notes/ relative to the repo root

from strands.models.model import Model

import tools
from strands_agent import MAX_TURNS, STRANDS_TOOLS, build_agent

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


class ScriptedModel(Model):
    """A fake model: each call to stream() replays the next scripted turn."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.config = {"model_id": "scripted"}
        self.calls = 0

    def update_config(self, **config):
        self.config.update(config)

    def get_config(self):
        return self.config

    async def structured_output(self, *args, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        calls = self.turns.pop(0)
        n, self.calls = self.calls, self.calls + 1
        yield {"messageStart": {"role": "assistant"}}
        for i, (name, args) in enumerate(calls):
            yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": f"t{n}{i}"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(args)}}}}
            yield {"contentBlockStop": {}}
        if not calls:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": FINAL}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use" if calls else "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
                            "metrics": {"latencyMs": 1}}}


# ----- 1. The full scenario through Strands' own loop -----
tools.TASKS_FILE = tools.Path("tasks_test_strands.json")
tools.TASKS_FILE.unlink(missing_ok=True)
model = ScriptedModel(TURNS)
agent = build_agent(model)
result = agent("Leé meeting.md, armá las tareas, planificá mi día con 4 horas "
               "y mandá lo que tenga fecha a mi calendario", limits={"turns": MAX_TURNS})

for message in agent.messages:
    for block in message["content"]:
        if "toolUse" in block:
            print(f"  → {block['toolUse']['name']}(...)")
print("Agent:", result)

results = [b["toolResult"] for m in agent.messages for b in m["content"] if "toolResult" in b]
plan = json.loads(results[2]["content"][0]["text"])
data = json.loads(tools.TASKS_FILE.read_text(encoding="utf-8"))
ics = open("tasks_test.ics", encoding="utf-8").read()
assert str(result).strip() == FINAL and model.calls == 4
assert all(r["status"] == "success" for r in results) and len(results) == 4
assert len(data["tasks"]) == 6 and plan["hours_used"] == 3.5 and ics.count("BEGIN:VEVENT") == 5
tools.TASKS_FILE.unlink()
os.remove("tasks_test.ics")

# ----- 2. The turn limit stops a model that never finishes -----
looping = build_agent(ScriptedModel([[("search_tasks", {})]] * 10))
stopped = looping("loop forever", limits={"turns": 3})
assert stopped.stop_reason == "limit_turns" and looping.model.calls == 3
tools.TASKS_FILE.unlink(missing_ok=True)

# ----- 3. Strands' adapters send our schemas in each API's format -----
specs = [t.tool_spec for t in STRANDS_TOOLS]
from strands.models.anthropic import AnthropicModel
from strands.models.openai_responses import OpenAIResponsesModel

anthropic_req = AnthropicModel(client_args={"api_key": "x"}, model_id="m", max_tokens=10) \
    .format_request([{"role": "user", "content": [{"text": "hi"}]}], specs, "sys")
openai_req = OpenAIResponsesModel(client_args={"api_key": "x"}, model_id="m") \
    ._format_request([{"role": "user", "content": [{"text": "hi"}]}], specs, "sys")
assert anthropic_req["tools"][1]["input_schema"] == tools.TOOLS[1]["input_schema"]
assert openai_req["tools"][1]["parameters"] == tools.TOOLS[1]["input_schema"]

print(f"\nPlan: {[t['title'] for t in plan['plan']]}")
print("OK: Strands ran the 4 turns, 6 tasks, a 3.5 h plan, 5 events; the turn limit works; "
      "Anthropic and OpenAI requests carry our schemas.")
