# The same agent, on LangGraph

The meeting-tasks agent from the repo root, migrated to [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview).
Same six tools, same JSON Schemas, same system prompt. What changes: our `for` loop becomes an
explicit graph with two nodes (`model` and `tools`) and one conditional edge.

```text
START → model ─(tool calls?)─ yes → tools → model …
                              no  → END
```

| From scratch (repo root) | LangGraph (this folder) |
| --- | --- |
| `providers.py`: one adapter per API | `ChatAnthropic` / `ChatOpenAI(use_responses_api=True)` |
| `run_agent()`: our `for` loop with `MAX_STEPS` | `StateGraph` + `ToolNode` + `tools_condition`, with `recursion_limit` |
| `history` list, in each API's format | `State["messages"]`, LangChain message objects |
| `TOOLS` + `FUNCTIONS` | `StructuredTool.from_function(..., args_schema=...)`, reusing the same schemas |

Prefer one line over a graph? `langchain.agents.create_agent(model, tools, system_prompt=...)`
builds this same graph for you.

## Usage

Run everything from the repo root (the tools read `notes/` from there).

```bash
pip install -r with-langgraph/requirements.txt

python with-langgraph/test_offline.py        # offline test, no API key needed

export ANTHROPIC_API_KEY="your-key"          # or: export OPENAI_API_KEY="your-key"
python with-langgraph/langgraph_agent.py
```

`PROVIDER` and `MODEL` work the same as in the from-scratch version.
