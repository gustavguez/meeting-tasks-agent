"""An agent that turns messy notes into tasks, a daily plan and a calendar.
No frameworks: an LLM, some tools and a loop. Works with Anthropic or OpenAI.

Usage:
    export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY=...
    python agent.py
"""
import json
from datetime import date

from providers import pick_provider
from tools import FUNCTIONS, TOOLS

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


# ---------- 1. Running what the model asks for ----------

def execute(name, arguments):
    function = FUNCTIONS.get(name)
    if function is None:
        return f"Error: tool '{name}' does not exist."
    try:
        return function(**arguments)
    except Exception as e:  # the error goes back to the model as an observation
        return f"Error running {name}: {e}"


# ---------- 2. The agent loop: the same for every provider ----------

def run_agent(provider, history):
    for _ in range(MAX_STEPS):
        turn = provider.call(history, system_prompt())               # think
        tokens["input"] += turn["input_tokens"]
        tokens["output"] += turn["output_tokens"]

        if not turn["tool_calls"]:                                    # done
            return turn["text"]

        results = []
        for call in turn["tool_calls"]:                               # act
            print(f"  → {call['name']}({json.dumps(call['input'], ensure_ascii=False)})")
            results.append((call["id"], execute(call["name"], call["input"])))
        provider.add_tool_results(history, results)                   # observe

    return "I stopped: hit the step limit before finishing."


# ---------- 3. A terminal to chat ----------

def main():
    provider = pick_provider(TOOLS)
    print(f"Task agent ({provider.name} · {provider.model}). Type 'exit' to quit.")
    history = []  # short-term memory: the whole conversation, in the provider's format
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("exit", "quit", "salir"):
            break
        if not text:
            continue
        provider.add_user_message(history, text)
        print(f"\nAgent: {run_agent(provider, history)}")
        print(f"  (tokens so far: {tokens['input']} input / {tokens['output']} output)")


if __name__ == "__main__":
    main()
