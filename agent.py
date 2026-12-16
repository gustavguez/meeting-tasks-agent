"""An agent that turns messy notes into tasks, a daily plan and a calendar.
No frameworks: an LLM, some tools and a loop.

Usage:
    export ANTHROPIC_API_KEY=...
    python agent.py
"""
import json
import os
import urllib.error
import urllib.request
from datetime import date

from tools import FUNCTIONS, TOOLS

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = os.environ.get("MODEL", "claude-sonnet-5-5")
MAX_STEPS = 15  # safety brake: the loop never spins forever

tokens = {"input": 0, "output": 0}


def system_prompt():
    today = date.today()
    return f"""You are a productivity assistant that manages tasks. Today is {today:%A} {today.isoformat()}.
Rules:
- Always use the tools to read or change tasks: never invent ids, dates or statuses.
- To change a task, search for it first to get its id.
- When extracting tasks from notes: only concrete actions, titles starting with a verb,
  an owner if one is mentioned, and relative dates converted to YYYY-MM-DD.
- Reply in the user's language, briefly, using a list when you show tasks."""


# ---------- 1. Talking to the model: one HTTP POST ----------

def call_llm(messages):
    body = {
        "model": MODEL,
        "max_tokens": 1024,
        "system": system_prompt(),  # rebuilt on every call: it always knows today's date
        "tools": TOOLS,
        "messages": messages,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(request) as r:
            response = json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"API error ({e.code}): {e.read().decode()}")
    tokens["input"] += response["usage"]["input_tokens"]
    tokens["output"] += response["usage"]["output_tokens"]
    return response


# ---------- 2. Running what the model asks for ----------

def execute(name, arguments):
    function = FUNCTIONS.get(name)
    if function is None:
        return f"Error: tool '{name}' does not exist."
    try:
        return function(**arguments)
    except Exception as e:  # the error goes back to the model as an observation
        return f"Error running {name}: {e}"


# ---------- 3. The agent loop ----------

def run_agent(messages, llm=call_llm):
    for _ in range(MAX_STEPS):
        response = llm(messages)                                     # think
        messages.append({"role": "assistant", "content": response["content"]})

        if response["stop_reason"] != "tool_use":                    # done
            return "".join(b["text"] for b in response["content"] if b["type"] == "text")

        results = []
        for block in response["content"]:                            # act
            if block["type"] == "tool_use":
                print(f"  → {block['name']}({json.dumps(block['input'], ensure_ascii=False)})")
                output = execute(block["name"], block["input"])
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": output,
                })
        messages.append({"role": "user", "content": results})        # observe

    return "I stopped: hit the step limit before finishing."


# ---------- 4. A terminal to chat ----------

def main():
    print(f"Task agent ({MODEL}). Type 'exit' to quit.")
    messages = []  # short-term memory: the whole conversation
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("exit", "quit", "salir"):
            break
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        print(f"\nAgent: {run_agent(messages)}")
        print(f"  (tokens so far: {tokens['input']} input / {tokens['output']} output)")


if __name__ == "__main__":
    main()
