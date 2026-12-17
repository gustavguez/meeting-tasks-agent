"""LLM providers: the only part of the agent that knows which API it talks to.

The agent loop speaks a neutral language: a "turn" is the model's text plus a
list of tool calls ({id, name, input}). Each provider translates that to and
from its own API format and keeps the conversation history in that format.
"""
import json
import os
import urllib.error
import urllib.request


def http_post(url, headers, body):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(request) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"API error ({e.code}): {e.read().decode()}")


class AnthropicProvider:
    """Anthropic Messages API: POST /v1/messages."""
    name = "anthropic"
    key_env = "ANTHROPIC_API_KEY"
    default_model = "claude-sonnet-5-5"

    def __init__(self, model, tools, post=http_post):
        self.model, self.tools, self.post = model, tools, post

    def add_user_message(self, history, text):
        history.append({"role": "user", "content": text})

    def call(self, history, system):
        response = self.post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": os.environ.get(self.key_env, ""), "anthropic-version": "2023-06-01"},
            {"model": self.model, "max_tokens": 1024, "system": system,
             "tools": self.tools, "messages": history},
        )
        history.append({"role": "assistant", "content": response["content"]})
        return {
            "text": "".join(b["text"] for b in response["content"] if b["type"] == "text"),
            "tool_calls": [{"id": b["id"], "name": b["name"], "input": b["input"]}
                           for b in response["content"] if b["type"] == "tool_use"],
            "input_tokens": response["usage"]["input_tokens"],
            "output_tokens": response["usage"]["output_tokens"],
        }

    def add_tool_results(self, history, results):
        history.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": output}
            for call_id, output in results
        ]})


class OpenAIProvider:
    """OpenAI Responses API: POST /v1/responses (needed for tool calling on recent models)."""
    name = "openai"
    key_env = "OPENAI_API_KEY"
    default_model = "gpt-6.2-sol"

    def __init__(self, model, tools, post=http_post):
        self.model, self.post = model, post
        # Same tools, different wrapper: OpenAI calls the JSON Schema "parameters".
        self.tools = [{"type": "function", "name": t["name"], "description": t["description"],
                       "parameters": t["input_schema"], "strict": False} for t in tools]

    def add_user_message(self, history, text):
        history.append({"role": "user", "content": text})

    def call(self, history, system):
        response = self.post(
            "https://api.openai.com/v1/responses",
            {"authorization": f"Bearer {os.environ.get(self.key_env, '')}"},
            {"model": self.model, "instructions": system, "tools": self.tools, "input": history},
        )
        history.extend(response["output"])  # every output item goes back as input next turn
        text, calls = [], []
        for item in response["output"]:
            if item["type"] == "message":
                text += [p["text"] for p in item["content"] if p["type"] == "output_text"]
            elif item["type"] == "function_call":
                try:
                    args = json.loads(item["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {"_invalid_json": item["arguments"]}
                calls.append({"id": item["call_id"], "name": item["name"], "input": args})
        usage = response.get("usage", {})
        return {"text": "".join(text), "tool_calls": calls,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0)}

    def add_tool_results(self, history, results):
        history.extend({"type": "function_call_output", "call_id": call_id, "output": output}
                       for call_id, output in results)


PROVIDERS = {p.name: p for p in (AnthropicProvider, OpenAIProvider)}


def pick_provider(tools):
    """PROVIDER=anthropic|openai, or whichever API key is set. MODEL overrides the default model."""
    name = os.environ.get("PROVIDER")
    if not name:
        name = next((p.name for p in PROVIDERS.values() if os.environ.get(p.key_env)), None)
    if name not in PROVIDERS:
        raise SystemExit("Set ANTHROPIC_API_KEY or OPENAI_API_KEY (and optionally PROVIDER=anthropic|openai).")
    cls = PROVIDERS[name]
    if not os.environ.get(cls.key_env):
        raise SystemExit(f"Missing {cls.key_env} for provider '{name}'.")
    return cls(os.environ.get("MODEL", cls.default_model), tools)
