# meeting-tasks-agent

An AI agent built from scratch, with no frameworks and no external dependencies: an LLM, six tools and a loop.
Give it messy meeting notes and it returns tasks with priority, due date and estimate,
today's plan based on your available hours, and an `.ics` file for your calendar.

## Quick start

**1. Check Python.** You need Python 3.10 or newer. Nothing else to install.

```bash
python3 --version
```

**2. Clone the repo.**

```bash
git clone https://github.com/gustavguez/meeting-tasks-agent.git
cd meeting-tasks-agent
```

**3. Try it without an API key.** This runs the whole loop with a fake LLM, so it costs nothing.

```bash
python3 test_offline.py
```

You should see the four tool calls and, at the end, `OK: 4 turns, 4 different tools, ...`.

**4. Set your API key.** Get one at [console.anthropic.com](https://console.anthropic.com).

```bash
export ANTHROPIC_API_KEY="your-key"      # macOS / Linux
# $env:ANTHROPIC_API_KEY="your-key"      # Windows PowerShell
```

**5. Run the agent.**

```bash
python3 agent.py
```

**6. Talk to it.** Start with the sample notes in `notes/meeting.md`:

```
You: Read meeting.md, create the tasks, plan my day with 4 hours and send anything with a date to my calendar
```

Then try things like `what's overdue?`, `the SSL task is blocked, the provider isn't answering` or
`write today's standup`. Type `exit` to quit.

**7. Look at the results.**

- `tasks.json`: every task the agent created or changed.
- `tasks.ics`: open it with Google Calendar, Apple Calendar or Outlook to import the dated tasks.

To use your own notes, drop any `.md` or `.txt` file into `notes/` and ask the agent to read it.
To start over, delete `tasks.json`.

## Options

| Variable | What it does | Default |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | Your API key (required for `agent.py`) | none |
| `MODEL` | Model to use, e.g. `MODEL=model-name python3 agent.py` | `claude-sonnet-5-5` |

The agent replies in the user's language, so you can talk to it in Spanish or English.

## Tools

| Tool | What it does |
| --- | --- |
| `read_notes` | Reads a file from the `notes/` folder (and only from there) |
| `add_tasks` | Creates several tasks at once with priority, due date and hours |
| `search_tasks` | Searches by text, project, status or overdue only |
| `update_task` | Changes status (including `blocked`), priority, due date or note |
| `plan_day` | Fills your day with what fits in your hours, by due date and priority |
| `export_calendar` | Writes an `.ics` for Google Calendar, Apple Calendar or Outlook |

## Project layout

```text
meeting-tasks-agent/
├── tools.py          # 6 functions + their JSON Schema
├── agent.py          # LLM call + agent loop + terminal
├── test_offline.py   # offline test with a fake LLM
└── notes/
    └── meeting.md    # sample notes
```
