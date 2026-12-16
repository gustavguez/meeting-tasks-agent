"""Tests the loop without spending tokens: a fake LLM that replies with a fixed script.

It simulates the post's main use case: read meeting notes, create the tasks,
plan the day and export to the calendar.
"""
import json
import os
from datetime import date, timedelta

import tools
from agent import run_agent

tools.TASKS_FILE = tools.Path("tasks_test.json")
if tools.TASKS_FILE.exists():
    os.remove(tools.TASKS_FILE)

today = date.today()
in_days = lambda n: (today + timedelta(days=n)).isoformat()


def call(call_id, tool, **tool_input):
    return {"type": "tool_use", "id": call_id, "name": tool, "input": tool_input}


SCRIPT = [
    {"stop_reason": "tool_use", "content": [call("t1", "read_notes", filename="meeting.md")]},
    {"stop_reason": "tool_use", "content": [call("t2", "add_tasks", tasks=[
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
    ])]},
    {"stop_reason": "tool_use", "content": [
        call("t3", "plan_day", available_hours=4),
        call("t4", "export_calendar", filename="tasks_test.ics"),
    ]},
    {"stop_reason": "end_turn", "content": [
        {"type": "text", "text": "Creé 6 tareas. Hoy te entran 3 (3,5 h) y exporté 5 al calendario."}]},
]


def fake_llm(messages):
    return SCRIPT.pop(0)


messages = [{"role": "user", "content": "Leé meeting.md, armá las tareas, planificá mi día con 4 horas "
                                        "y mandá lo que tenga fecha a mi calendario"}]
print("Agent:", run_agent(messages, llm=fake_llm))

# What the model received as the plan result:
plan = json.loads(messages[-2]["content"][0]["content"])
print("\nDaily plan the model received:")
for t in plan["plan"]:
    print(f"  #{t['id']} {t['title']} ({t['hours']} h, due {t['due']})")
print(f"  Left out: {plan['left_out']}")

data = json.loads(tools.TASKS_FILE.read_text(encoding="utf-8"))
ics = open("tasks_test.ics", encoding="utf-8").read()
assert len(data["tasks"]) == 6
assert plan["hours_used"] == 3.5 and len(plan["plan"]) == 3
assert ics.count("BEGIN:VEVENT") == 5
print("\nOK: 4 turns, 4 different tools, 6 tasks, a 3.5 h plan and 5 events in the .ics.")
os.remove(tools.TASKS_FILE)
os.remove("tasks_test.ics")
