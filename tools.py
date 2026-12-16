"""Agent tools: plain Python functions + their JSON Schema description.

The model never runs these functions: it only reads the descriptions and *asks*
us to run them. Our code is what executes them.
"""
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

TASKS_FILE = Path("tasks.json")
NOTES_DIR = Path("notes")
STATUSES = ["todo", "doing", "blocked", "done"]
PRIORITIES = ["high", "medium", "low"]


# ---------- Persistence: a JSON file is enough ----------

def _load():
    if TASKS_FILE.exists():
        return json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    return {"tasks": [], "last_id": 0}


def _save(data):
    TASKS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _json(obj):
    return json.dumps(obj, ensure_ascii=False)


def _valid_date(text):
    try:
        date.fromisoformat(text)
        return True
    except (TypeError, ValueError):
        return False


# ---------- 1. Read notes: from messy text to raw material ----------

def read_notes(filename):
    folder = NOTES_DIR.resolve()
    path = (NOTES_DIR / filename).resolve()
    if folder not in path.parents:  # no ../../etc/passwd
        return "Error: I can only read files inside the notes/ folder."
    if not path.is_file():
        available = sorted(p.name for p in NOTES_DIR.glob("*") if p.is_file())
        return f"Error: '{filename}' does not exist. Available files: {available}"
    return path.read_text(encoding="utf-8")[:20_000]


# ---------- 2. Create tasks in bulk ----------

def add_tasks(tasks):
    data = _load()
    created, errors = [], []
    for t in tasks:
        due = t.get("due")
        if due and not _valid_date(due):
            errors.append(f"'{t.get('title')}': invalid date '{due}', use YYYY-MM-DD")
            continue
        data["last_id"] += 1
        task = {
            "id": data["last_id"],
            "title": t["title"],
            "project": t.get("project", "General"),
            "priority": t.get("priority", "medium"),
            "due": due,
            "hours": t.get("hours", 1),
            "status": "todo",
            "note": "",
        }
        data["tasks"].append(task)
        created.append(task)
    _save(data)
    return _json({"created": created, "errors": errors})


# ---------- 3. Search: the agent looks before it acts ----------

def search_tasks(text=None, project=None, status=None, overdue_only=False):
    today = date.today().isoformat()
    result = []
    for t in _load()["tasks"]:
        overdue = bool(t["due"]) and t["due"] < today and t["status"] != "done"
        if text and text.lower() not in t["title"].lower():
            continue
        if project and t["project"].lower() != project.lower():
            continue
        if status and t["status"] != status:
            continue
        if overdue_only and not overdue:
            continue
        result.append({**t, "overdue": overdue})
    return _json({"today": today, "count": len(result), "tasks": result})


# ---------- 4. Update: status, priority, due date or a note ----------

def update_task(id, status=None, priority=None, due=None, note=None):
    if status and status not in STATUSES:
        return f"Error: invalid status '{status}'. Use one of {STATUSES}."
    if due and not _valid_date(due):
        return f"Error: invalid date '{due}', use YYYY-MM-DD."
    data = _load()
    for t in data["tasks"]:
        if t["id"] == id:
            changes = {"status": status, "priority": priority, "due": due, "note": note}
            t.update({k: v for k, v in changes.items() if v is not None})
            _save(data)
            return _json(t)
    return f"Error: task #{id} does not exist. Find it first with search_tasks."


# ---------- 5. Plan the day: deterministic logic, not LLM "magic" ----------

def plan_day(available_hours):
    pending = [t for t in _load()["tasks"] if t["status"] in ("todo", "doing")]
    # Earliest due date first; no date last; same date, higher priority first.
    pending.sort(key=lambda t: (t["due"] is None, t["due"] or "",
                                PRIORITIES.index(t["priority"])))
    plan, left_out, used = [], [], 0
    for t in pending:
        if used + t["hours"] <= available_hours:
            plan.append({k: t[k] for k in ("id", "title", "priority", "due", "hours")})
            used += t["hours"]
        else:
            left_out.append(t["title"])
    return _json({"plan": plan, "hours_used": used, "left_out": left_out})


# ---------- 6. Export to calendar: an .ics that Google, Apple or Outlook can open ----------

def export_calendar(filename="tasks.ics"):
    if "/" in filename or not filename.endswith(".ics"):
        return "Error: give just a file name ending in .ics."
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//task-agent//EN"]
    exported = 0
    for t in _load()["tasks"]:
        if not t["due"] or t["status"] == "done":
            continue
        day = date.fromisoformat(t["due"])
        lines += [
            "BEGIN:VEVENT",
            f"UID:task-{t['id']}@task-agent",
            f"DTSTAMP:{now}",
            f"DTSTART;VALUE=DATE:{day:%Y%m%d}",
            f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}",
            f"SUMMARY:[{t['priority']}] {t['title']} ({t['project']})",
            "END:VEVENT",
        ]
        exported += 1
    lines.append("END:VCALENDAR")
    Path(filename).write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return f"Exported {exported} dated tasks to {filename}. It opens in any calendar app."


# ---------- What the model sees: name, description and JSON Schema ----------

TOOLS = [
    {
        "name": "read_notes",
        "description": "Reads a text file from the notes/ folder (meeting notes, pasted emails, "
                       "loose ideas). Use it when the user mentions a notes file.",
        "input_schema": {
            "type": "object",
            "properties": {"filename": {"type": "string", "description": "File name, e.g. meeting.md"}},
            "required": ["filename"],
        },
    },
    {
        "name": "add_tasks",
        "description": "Creates one or more tasks at once. Each title starts with a verb and is "
                       "actionable. Convert relative dates ('by Friday') to YYYY-MM-DD using today's date.",
        "input_schema": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Starts with a verb, e.g. 'Send quote to Ana'"},
                            "project": {"type": "string", "description": "Project or area; 'General' if none"},
                            "priority": {"type": "string", "enum": PRIORITIES},
                            "due": {"type": "string", "description": "Due date YYYY-MM-DD, if any"},
                            "hours": {"type": "number", "description": "Estimate in hours (0.5 to 8)"},
                        },
                        "required": ["title"],
                    },
                }
            },
            "required": ["tasks"],
        },
    },
    {
        "name": "search_tasks",
        "description": "Searches tasks by text, project, status or overdue only. All filters are "
                       "optional. Use it to find ids before updating and to build summaries.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text contained in the title"},
                "project": {"type": "string"},
                "status": {"type": "string", "enum": STATUSES},
                "overdue_only": {"type": "boolean"},
            },
        },
    },
    {
        "name": "update_task",
        "description": "Changes a task's status (todo, doing, blocked, done), priority, due date or note. "
                       "If you mark it 'blocked', explain in the note what is blocking it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "status": {"type": "string", "enum": STATUSES},
                "priority": {"type": "string", "enum": PRIORITIES},
                "due": {"type": "string", "description": "YYYY-MM-DD"},
                "note": {"type": "string"},
            },
            "required": ["id"],
        },
    },
    {
        "name": "plan_day",
        "description": "Builds today's plan with the pending tasks that fit in the available hours, "
                       "ordered by due date and priority. Also returns what is left out.",
        "input_schema": {
            "type": "object",
            "properties": {"available_hours": {"type": "number"}},
            "required": ["available_hours"],
        },
    },
    {
        "name": "export_calendar",
        "description": "Exports pending tasks that have a due date to an .ics file for Google "
                       "Calendar, Apple Calendar or Outlook.",
        "input_schema": {
            "type": "object",
            "properties": {"filename": {"type": "string", "description": "Name ending in .ics"}},
        },
    },
]

# Tool name -> Python function that runs it
FUNCTIONS = {
    "read_notes": read_notes,
    "add_tasks": add_tasks,
    "search_tasks": search_tasks,
    "update_task": update_task,
    "plan_day": plan_day,
    "export_calendar": export_calendar,
}
