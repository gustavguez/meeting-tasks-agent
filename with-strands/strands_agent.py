"""The same meeting-tasks agent, migrated to Strands Agents.

What stays: the six tools (tools.py) and the system prompt (agent.py).
What goes: the HTTP calls, the provider adapters and the loop. Strands does those.

Usage (from the repo root):
    pip install "strands-agents[anthropic,openai]"
    export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY=...
    python with-strands/strands_agent.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))  # reuse the repo-root modules

from strands import Agent, tool

from agent import system_prompt
from providers import AnthropicProvider, OpenAIProvider
from tools import FUNCTIONS, TOOLS

MAX_TURNS = 15  # same safety brake as before; now it's a parameter, not our for loop

# ---------- 1. Tools: the same functions and the same JSON Schemas ----------
# tool() wraps each plain function; we pass the schema we already wrote, so the
# model sees exactly what it saw in the from-scratch version.
STRANDS_TOOLS = [
    tool(FUNCTIONS[t["name"]], name=t["name"], description=t["description"],
         inputSchema={"json": t["input_schema"]})
    for t in TOOLS
]


# ---------- 2. Model: Strands ships the adapters we wrote by hand ----------
def build_model():
    name = os.environ.get("PROVIDER") or (
        "anthropic" if os.environ.get("ANTHROPIC_API_KEY")
        else "openai" if os.environ.get("OPENAI_API_KEY") else None)
    if name == "anthropic":
        from strands.models.anthropic import AnthropicModel
        return AnthropicModel(client_args={"api_key": os.environ["ANTHROPIC_API_KEY"]},
                              model_id=os.environ.get("MODEL", AnthropicProvider.default_model),
                              max_tokens=1024)
    if name == "openai":
        from strands.models.openai_responses import OpenAIResponsesModel
        return OpenAIResponsesModel(client_args={"api_key": os.environ["OPENAI_API_KEY"]},
                                    model_id=os.environ.get("MODEL", OpenAIProvider.default_model))
    raise SystemExit("Set ANTHROPIC_API_KEY or OPENAI_API_KEY (and optionally PROVIDER=anthropic|openai).")


# ---------- 3. The agent: the loop and the history now live inside Agent ----------
def build_agent(model):
    return Agent(model=model, tools=STRANDS_TOOLS, system_prompt=system_prompt(),
                 callback_handler=None)  # we print our own trace below


def print_trace(agent, since):
    """Show the tool calls the model made in this turn, like the from-scratch version."""
    for message in agent.messages[since:]:
        for block in message["content"]:
            if "toolUse" in block:
                call = block["toolUse"]
                print(f"  → {call['name']}({json.dumps(call['input'], ensure_ascii=False)})")


def main():
    agent = build_agent(build_model())
    print(f"Task agent on Strands ({agent.model.get_config()['model_id']}). Type 'exit' to quit.")
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("exit", "quit", "salir"):
            break
        if not text:
            continue
        before = len(agent.messages)
        result = agent(text, limits={"turns": MAX_TURNS})
        print_trace(agent, before)
        usage = result.metrics.accumulated_usage
        if result.stop_reason == "limit_turns":
            print("\nAgent: I stopped: hit the turn limit before finishing.")
        else:
            print(f"\nAgent: {result}")
        print(f"  (tokens so far: {usage['inputTokens']} input / {usage['outputTokens']} output)")


if __name__ == "__main__":
    main()
