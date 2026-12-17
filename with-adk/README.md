# The same agent, on Google ADK

The meeting-tasks agent from the repo root, migrated to Google's
[Agent Development Kit (ADK)](https://google.github.io/adk-docs/). Same six tools, same JSON
Schemas, same system prompt. ADK runs the loop inside a `Runner`, keeps the conversation in a
`Session` and reports every step as an `Event`. Gemini is the native model; Claude and GPT go
through LiteLLM.

| From scratch (repo root) | Google ADK (this folder) |
| --- | --- |
| `providers.py`: one adapter per API | Gemini by name; `LiteLlm("anthropic/...")` / `LiteLlm("openai/responses/...")` |
| `run_agent()`: our `for` loop with `MAX_STEPS` | `Runner.run_async(...)` with `RunConfig(max_llm_calls=15)` |
| `history` list, in each API's format | A `Session` of `Event`s, in an `InMemorySessionService` |
| `TOOLS` + `FUNCTIONS` | `SchemaTool(BaseTool)`, reusing the same schemas |

## Usage

Run everything from the repo root (the tools read `notes/` from there).

```bash
pip install -r with-adk/requirements.txt

python with-adk/test_offline.py              # offline test, no API key needed

export GOOGLE_API_KEY="your-key"             # Gemini; or ANTHROPIC_API_KEY / OPENAI_API_KEY
python with-adk/adk_agent.py
```

`PROVIDER` (`gemini`, `anthropic` or `openai`) and `MODEL` work like in the from-scratch version.
The default Gemini model is `gemini-3.6-flash`. LiteLLM is only needed for Claude and GPT.
