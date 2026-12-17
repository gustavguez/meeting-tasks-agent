"""The same meeting-tasks agent, migrated to Google's Agent Development Kit (ADK).

What stays: the six tools (tools.py) and the system prompt (agent.py).
What changes: ADK runs the loop inside a Runner, keeps the conversation in a
Session and reports everything that happens as Events. Gemini is the native
model; Claude and GPT go through LiteLLM.

Usage (from the repo root):
    pip install -r with-adk/requirements.txt
    export GOOGLE_API_KEY=...      # Gemini (or ANTHROPIC_API_KEY / OPENAI_API_KEY)
    python with-adk/adk_agent.py
"""
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))  # reuse the repo-root modules

from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.runners import InMemoryRunner
from google.adk.tools import BaseTool
from google.genai import types

from agent import system_prompt
from providers import AnthropicProvider, OpenAIProvider
from tools import FUNCTIONS, TOOLS

MAX_TURNS = 15  # same safety brake; ADK counts model calls
GEMINI_DEFAULT_MODEL = "gemini-3.6-flash"
APP, USER = "meeting_tasks", "local_user"


# ---------- 1. Tools: the same functions and the same JSON Schemas ----------
class SchemaTool(BaseTool):
    """An ADK tool that keeps the JSON Schema we already wrote."""

    def __init__(self, spec, function):
        super().__init__(name=spec["name"], description=spec["description"])
        self.schema, self.function = spec["input_schema"], function

    def _get_declaration(self):
        return types.FunctionDeclaration(name=self.name, description=self.description,
                                         parameters_json_schema=self.schema)

    async def run_async(self, *, args, tool_context):
        return self.function(**args)


ADK_TOOLS = [SchemaTool(t, FUNCTIONS[t["name"]]) for t in TOOLS]


# ---------- 2. Model: Gemini natively, Claude and GPT through LiteLLM ----------
def build_model():
    name = os.environ.get("PROVIDER") or (
        "gemini" if os.environ.get("GOOGLE_API_KEY")
        else "anthropic" if os.environ.get("ANTHROPIC_API_KEY")
        else "openai" if os.environ.get("OPENAI_API_KEY") else None)
    if name == "gemini":
        return os.environ.get("MODEL", GEMINI_DEFAULT_MODEL)  # ADK takes Gemini by name
    from google.adk.models.lite_llm import LiteLlm
    if name == "anthropic":
        return LiteLlm(model="anthropic/" + os.environ.get("MODEL", AnthropicProvider.default_model))
    if name == "openai":  # "responses/" makes LiteLLM use the Responses API
        return LiteLlm(model="openai/responses/" + os.environ.get("MODEL", OpenAIProvider.default_model))
    raise SystemExit("Set GOOGLE_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY "
                     "(and optionally PROVIDER=gemini|anthropic|openai).")


# ---------- 3. The agent and its Runner: ADK owns the loop and the session ----------
def build_agent(model):
    return LlmAgent(name="meeting_tasks_agent", model=model, tools=ADK_TOOLS,
                    instruction=lambda ctx: system_prompt())  # rebuilt every call: always today's date


async def ask(runner, session_id, text, max_turns=MAX_TURNS):
    """Send one user message; return (final text, tool calls, input tokens, output tokens)."""
    message = types.Content(role="user", parts=[types.Part(text=text)])
    final, calls, tokens_in, tokens_out = "", [], 0, 0
    async for event in runner.run_async(user_id=USER, session_id=session_id, new_message=message,
                                        run_config=RunConfig(max_llm_calls=max_turns)):
        calls += [(c.name, c.args) for c in event.get_function_calls()]
        if event.usage_metadata:
            tokens_in += event.usage_metadata.prompt_token_count or 0
            tokens_out += event.usage_metadata.candidates_token_count or 0
        if event.is_final_response() and event.content and event.content.parts:
            final = "".join(p.text or "" for p in event.content.parts)
    return final, calls, tokens_in, tokens_out


# ---------- 4. A terminal to chat ----------
async def chat():
    model = build_model()
    runner = InMemoryRunner(agent=build_agent(model), app_name=APP)
    session = await runner.session_service.create_session(app_name=APP, user_id=USER)
    model_id = model if isinstance(model, str) else model.model
    print(f"Task agent on Google ADK ({model_id}). Type 'exit' to quit.")
    tokens = {"input": 0, "output": 0}
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("exit", "quit", "salir"):
            break
        if not text:
            continue
        try:
            final, calls, tokens_in, tokens_out = await ask(runner, session.id, text)
        except LlmCallsLimitExceededError:
            print("\nAgent: I stopped: hit the turn limit before finishing.")
            continue
        for name, args in calls:
            print(f"  → {name}({json.dumps(args, ensure_ascii=False)})")
        tokens["input"] += tokens_in
        tokens["output"] += tokens_out
        print(f"\nAgent: {final}")
        print(f"  (tokens so far: {tokens['input']} input / {tokens['output']} output)")


if __name__ == "__main__":
    asyncio.run(chat())
