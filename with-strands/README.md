# The same agent, on Strands Agents

The meeting-tasks agent from the repo root, migrated to [Strands Agents](https://strandsagents.com).
Same six tools, same JSON Schemas, same system prompt. What's gone: the HTTP calls, the
provider adapters (`providers.py`) and the agent loop. Strands does those.

| From scratch (repo root) | Strands (this folder) |
| --- | --- |
| `providers.py`: one adapter per API | `AnthropicModel` / `OpenAIResponsesModel` from Strands |
| `run_agent()`: our `for` loop with `MAX_STEPS` | `Agent(...)` + `limits={"turns": 15}` |
| `history` list, in each API's format | `agent.messages`, kept by Strands |
| `TOOLS` + `FUNCTIONS` | `tool(func, inputSchema=...)`, reusing the same schemas |

## Usage

Run everything from the repo root (the tools read `notes/` from there).

```bash
pip install -r with-strands/requirements.txt

python with-strands/test_offline.py          # offline test, no API key needed

export ANTHROPIC_API_KEY="your-key"          # or: export OPENAI_API_KEY="your-key"
python with-strands/strands_agent.py
```

`PROVIDER` and `MODEL` work the same as in the from-scratch version.
