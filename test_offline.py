"""Tests the agent without spending tokens, for both providers.

A fake HTTP function replays scripted API responses in each provider's real
format, so the test covers the loop, the tools and both adapters.
Scenario (the post's main use case): read meeting notes, create the tasks,
plan the day and export to the calendar.
"""
import json
import os
from datetime import date, timedelta

import tools
from agent import run_agent
from providers import AnthropicProvider, OpenAIProvider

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
# The same 4 turns, as (tool, arguments) lists; an empty list is the final answer.
TURNS = [
    [("read_notes", {"filename": "meeting.md"})],
    [("add_tasks", {"tasks": TASKS})],
    [("plan_day", {"available_hours": 4}), ("export_calendar", {"filename": "tasks_test.ics"})],
    [],
]
FINAL = "Creé 6 tareas. Hoy te entran 3 (3,5 h) y exporté 5 al calendario."
USAGE = {"input_tokens": 100, "output_tokens": 20}


def anthropic_response(n, calls):
    content = [{"type": "tool_use", "id": f"t{n}{i}", "name": name, "input": args}
               for i, (name, args) in enumerate(calls)] or [{"type": "text", "text": FINAL}]
    return {"content": content, "stop_reason": "tool_use" if calls else "end_turn", "usage": USAGE}


def openai_response(n, calls):
    output = [{"type": "function_call", "id": f"fc{n}{i}", "call_id": f"c{n}{i}", "name": name,
               "arguments": json.dumps(args), "status": "completed"}
              for i, (name, args) in enumerate(calls)]
    if not calls:
        output = [{"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": FINAL}]}]
    return {"output": output, "usage": USAGE}


def scripted_post(make_response, requests):
    script = [make_response(n, calls) for n, calls in enumerate(TURNS)]

    def post(url, headers, body):
        requests.append((url, json.loads(json.dumps(body))))  # snapshot what was sent
        return script.pop(0)
    return post


def run_scenario(provider_cls, make_response):
    tools.TASKS_FILE = tools.Path(f"tasks_test_{provider_cls.name}.json")
    tools.TASKS_FILE.unlink(missing_ok=True)
    requests = []
    provider = provider_cls("test-model", tools.TOOLS, post=scripted_post(make_response, requests))
    history = []
    provider.add_user_message(history, "Leé meeting.md, armá las tareas, planificá mi día con 4 horas "
                                        "y mandá lo que tenga fecha a mi calendario")
    print(f"\n[{provider.name}]")
    answer = run_agent(provider, history)
    print("Agent:", answer)

    data = json.loads(tools.TASKS_FILE.read_text(encoding="utf-8"))
    ics = open("tasks_test.ics", encoding="utf-8").read()
    assert answer == FINAL
    assert len(requests) == 4 and len(data["tasks"]) == 6
    assert ics.count("BEGIN:VEVENT") == 5
    tools.TASKS_FILE.unlink()
    os.remove("tasks_test.ics")
    return requests, history


# ----- Anthropic: tools as input_schema, results as tool_result blocks -----
reqs, history = run_scenario(AnthropicProvider, anthropic_response)
url, body = reqs[-1]
assert url.endswith("/v1/messages") and "input_schema" in body["tools"][0]
assert history[-2]["content"][0]["type"] == "tool_result"
plan = json.loads(history[-2]["content"][0]["content"])

# ----- OpenAI: tools as parameters, results as function_call_output items -----
reqs, history = run_scenario(OpenAIProvider, openai_response)
url, body = reqs[-1]
assert url.endswith("/v1/responses") and body["tools"][0]["type"] == "function"
assert "parameters" in body["tools"][0] and body["instructions"].startswith("You are")
outputs = [i for i in body["input"] if i.get("type") == "function_call_output"]
assert [o["call_id"] for o in outputs] == ["c00", "c10", "c20", "c21"]
assert json.loads(outputs[2]["output"]) == plan  # same plan from both providers

print("\nDaily plan the model received:")
for t in plan["plan"]:
    print(f"  #{t['id']} {t['title']} ({t['hours']} h, due {t['due']})")
print(f"  Left out: {plan['left_out']}")
print("\nOK: same loop, 2 providers. Each one: 4 turns, 6 tasks, a 3.5 h plan, 5 events in the .ics.")
