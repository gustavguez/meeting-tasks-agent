"""The same meeting-tasks agent, migrated to LangGraph.

What stays: the six tools (tools.py) and the system prompt (agent.py).
What changes: our for loop becomes an explicit graph with two nodes,
"model" and "tools", and an edge that decides whether to loop or stop.

Usage (from the repo root):
    pip install -r with-langgraph/requirements.txt
    export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY=...
    python with-langgraph/langgraph_agent.py
"""
import json
import os
import sys
from pathlib import Path
from typing import Annotated, TypedDict

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))  # reuse the repo-root modules

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from agent import system_prompt
from providers import AnthropicProvider, OpenAIProvider
from tools import FUNCTIONS, TOOLS

MAX_TURNS = 15  # same safety brake; LangGraph counts graph steps, two per turn

# ---------- 1. Tools: the same functions and the same JSON Schemas ----------
LC_TOOLS = [
    StructuredTool.from_function(FUNCTIONS[t["name"]], name=t["name"],
                                 description=t["description"], args_schema=t["input_schema"])
    for t in TOOLS
]


# ---------- 2. Model: LangChain's chat models replace providers.py ----------
def build_model():
    name = os.environ.get("PROVIDER") or (
        "anthropic" if os.environ.get("ANTHROPIC_API_KEY")
        else "openai" if os.environ.get("OPENAI_API_KEY") else None)
    if name == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=os.environ.get("MODEL", AnthropicProvider.default_model),
                             max_tokens=1024)
    if name == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.environ.get("MODEL", OpenAIProvider.default_model),
                          use_responses_api=True)
    raise SystemExit("Set ANTHROPIC_API_KEY or OPENAI_API_KEY (and optionally PROVIDER=anthropic|openai).")


# ---------- 3. The graph: state, two nodes and the edges between them ----------
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # new messages get appended


def build_graph(model):
    model_with_tools = model.bind_tools(LC_TOOLS)

    def call_model(state: State):                                     # think
        prompt = [SystemMessage(system_prompt())] + state["messages"]
        return {"messages": [model_with_tools.invoke(prompt)]}

    graph = StateGraph(State)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(LC_TOOLS))                      # act
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)            # tool calls? -> "tools", else END
    graph.add_edge("tools", "model")                                 # observe, then think again
    return graph.compile()


# ---------- 4. A terminal to chat ----------
def print_trace(messages):
    for message in messages:
        for call in getattr(message, "tool_calls", []) or []:
            print(f"  → {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")


def main():
    model = build_model()
    app = build_graph(model)
    model_id = getattr(model, "model_name", None) or getattr(model, "model", "")
    print(f"Task agent on LangGraph ({model_id}). Type 'exit' to quit.")
    messages, tokens = [], {"input": 0, "output": 0}
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("exit", "quit", "salir"):
            break
        if not text:
            continue
        try:
            state = app.invoke({"messages": messages + [HumanMessage(text)]},
                               {"recursion_limit": 2 * MAX_TURNS + 1})
        except GraphRecursionError:
            print("\nAgent: I stopped: hit the turn limit before finishing.")
            continue
        new = state["messages"][len(messages) + 1:]
        print_trace(new)
        messages = state["messages"]
        for m in new:
            usage = getattr(m, "usage_metadata", None) or {}
            tokens["input"] += usage.get("input_tokens", 0)
            tokens["output"] += usage.get("output_tokens", 0)
        print(f"\nAgent: {messages[-1].text}")
        print(f"  (tokens so far: {tokens['input']} input / {tokens['output']} output)")


if __name__ == "__main__":
    main()
