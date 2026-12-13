"""
Issue Triage Agent, traced end to end with Sentry Agent Tracing (sentry-sdk >= 3.1).

The agent reads a GitHub issue, looks for possible duplicates, checks the repo labels
and proposes: labels, a duplicate candidate, and a short first reply for the maintainer.

LLM: any OpenAI-compatible endpoint (OpenRouter free models, Google Gemini's
OpenAI-compatible endpoint, Groq, a local Ollama). Set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
MOCK_LLM=1 runs a scripted fake model (no keys, no network to an LLM) for local testing.

Two modes, so the blog post can show "before" and "after" traces:
  --mode naive  : raw GitHub JSON goes into the context, no tool-call budget, no cache
  --mode fixed  : trimmed tool results, cached tool calls, tool-call budget
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
import uuid

import sentry_sdk
from sentry_sdk.integrations.openai import OpenAIIntegration

AGENT_NAME = "Issue Triage Agent"
MAX_STEPS = 8          # hard stop for both modes
TOOL_BUDGET_FIXED = 4  # extra guard in fixed mode

# --------------------------------------------------------------------------- tools

_cache: dict[str, str] = {}


def _gh(url: str) -> object:
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "issue-triage-agent-demo",
        **({"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"} if os.environ.get("GITHUB_TOKEN") else {}),
    })
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def tool_get_issue(repo: str, number: int, trim: bool) -> object:
    data = _gh(f"https://api.github.com/repos/{repo}/issues/{int(number)}")
    if not trim:
        return data
    return {
        "number": data["number"], "title": data["title"], "state": data["state"],
        "labels": [l["name"] for l in data.get("labels", [])],
        "body": (data.get("body") or "")[:2000],
        "comments": data.get("comments", 0),
    }


def tool_search_similar(repo: str, query: str, trim: bool) -> object:
    q = urllib.parse.quote(f"repo:{repo} is:issue {query}")
    data = _gh(f"https://api.github.com/search/issues?q={q}&per_page=5")
    if not trim:
        return data
    return [{"number": i["number"], "title": i["title"], "state": i["state"]} for i in data.get("items", [])[:5]]


def tool_list_labels(repo: str, trim: bool) -> object:
    data = _gh(f"https://api.github.com/repos/{repo}/labels?per_page=100")
    return [l["name"] for l in data] if trim else data


TOOLS_SPEC = [
    {"type": "function", "function": {
        "name": "get_issue", "description": "Read one GitHub issue of the repo.",
        "parameters": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]}}},
    {"type": "function", "function": {
        "name": "search_similar", "description": "Search the repo's issues for possible duplicates.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "list_labels", "description": "List the labels that exist in the repo.",
        "parameters": {"type": "object", "properties": {}}}},
]

SYSTEM = (
    "You are an issue triage assistant for an open source maintainer. "
    "Use the tools, then answer ONLY with JSON: "
    '{"labels": [..existing labels only..], "duplicate_of": <issue number or null>, "reply": "<2-3 sentences>"}'
)


def run_tool(name: str, args: dict, repo: str, mode: str) -> str:
    trim = mode == "fixed"
    key = f"{name}:{json.dumps(args, sort_keys=True)}"
    with sentry_sdk.start_span(
        name=f"execute_tool {name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.arguments": json.dumps(args),
        },
    ) as span:
        if mode == "fixed" and key in _cache:
            span.set_attribute("triage.cache_hit", True)
            span.set_attribute("gen_ai.tool.call.result", _cache[key][:1000])
            return _cache[key]
        try:
            if name == "get_issue":
                out = tool_get_issue(repo, args["number"], trim)
            elif name == "search_similar":
                out = tool_search_similar(repo, args["query"], trim)
            elif name == "list_labels":
                out = tool_list_labels(repo, trim)
            else:
                raise ValueError(f"unknown tool {name}")
        except Exception as exc:  # recorded on the span, then surfaced to the model
            span.status = "error"
            span.set_attribute("error.type", type(exc).__name__)
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        text = json.dumps(out)
        span.set_attribute("triage.result_chars", len(text))
        span.set_attribute("gen_ai.tool.call.result", text[:1000])
        _cache[key] = text
        return text


# --------------------------------------------------------------------------- LLM

class MockLLM:
    """Scripted model: naive mode repeats the search (a real failure we saw), fixed mode does not."""

    def __init__(self, mode: str, issue: int):
        self.mode, self.issue, self.step = mode, issue, 0

    def chat(self, messages, tools):
        self.step += 1
        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
        usage = {"prompt_tokens": prompt_chars // 4, "completion_tokens": 60}
        plan = [("get_issue", {"number": self.issue}), ("search_similar", {"query": "crash on start"}),
                ("search_similar", {"query": "crash on start"}), ("search_similar", {"query": "crash startup"}),
                ("list_labels", {})]
        if self.mode == "fixed":
            plan = [plan[0], plan[1], plan[4]]
        if self.step <= len(plan):
            name, args = plan[self.step - 1]
            return {"content": None, "tool_calls": [{"id": f"c{self.step}", "name": name, "args": args}],
                    "usage": usage, "model": "mock-model", "finish": "tool_calls"}
        final = {"labels": ["bug"], "duplicate_of": None, "reply": "Thanks for the report. We are looking into it."}
        return {"content": json.dumps(final), "tool_calls": [], "usage": usage, "model": "mock-model", "finish": "stop"}


class OpenAICompatLLM:
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(base_url=os.environ.get("LLM_BASE_URL"), api_key=os.environ["LLM_API_KEY"])
        self.model = os.environ.get("LLM_MODEL", "gemini-2.5-flash")

    def chat(self, messages, tools):
        r = self.client.chat.completions.create(model=self.model, messages=messages, tools=tools, temperature=0)
        msg = r.choices[0].message
        calls = [{"id": c.id, "name": c.function.name, "args": json.loads(c.function.arguments or "{}")}
                 for c in (msg.tool_calls or [])]
        usage = {"prompt_tokens": getattr(r.usage, "prompt_tokens", 0), "completion_tokens": getattr(r.usage, "completion_tokens", 0)}
        return {"content": msg.content, "tool_calls": calls, "usage": usage,
                "model": r.model or self.model, "finish": r.choices[0].finish_reason}


def llm_call(llm, messages, provider: str, model: str):
    with sentry_sdk.start_span(
        name=f"chat {model}",
        attributes={
            "sentry.op": "gen_ai.chat",
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": model,
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.input.messages": json.dumps(messages)[:20000],
            "gen_ai.tool.definitions": json.dumps(TOOLS_SPEC),
        },
    ) as span:
        res = llm.chat(messages, TOOLS_SPEC)
        u = res["usage"]
        span.set_attribute("gen_ai.response.model", res["model"])
        span.set_attribute("gen_ai.response.finish_reasons", json.dumps([res["finish"]]))
        span.set_attribute("gen_ai.usage.input_tokens", u["prompt_tokens"])
        span.set_attribute("gen_ai.usage.output_tokens", u["completion_tokens"])
        span.set_attribute("gen_ai.usage.total_tokens", u["prompt_tokens"] + u["completion_tokens"])
        span.set_attribute("gen_ai.output.messages", json.dumps(
            [{"role": "assistant", "content": res["content"], "tool_calls": res["tool_calls"]}])[:20000])
        return res


# --------------------------------------------------------------------------- agent loop

def run_agent(repo: str, issue: int, mode: str) -> dict:
    mock = os.environ.get("MOCK_LLM") == "1"
    llm = MockLLM(mode, issue) if mock else OpenAICompatLLM()
    provider = "mock" if mock else os.environ.get("LLM_PROVIDER", "openai-compatible")
    model = "mock-model" if mock else llm.model
    sentry_sdk.ai.set_conversation_id(f"triage-{repo}-{issue}-{uuid.uuid4().hex[:6]}")

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Repo: {repo}. Triage issue #{issue}."}]
    totals = {"input": 0, "output": 0, "tool_calls": 0, "steps": 0}

    with sentry_sdk.start_span(
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.request.model": model,
            "gen_ai.system_instructions": SYSTEM,
            "triage.mode": mode,
            "triage.repo": repo,
        },
    ) as agent_span:
        answer = None
        t0 = time.time()
        for _ in range(MAX_STEPS):
            totals["steps"] += 1
            res = llm_call(llm, messages, provider, model)
            totals["input"] += res["usage"]["prompt_tokens"]
            totals["output"] += res["usage"]["completion_tokens"]
            if not res["tool_calls"]:
                answer = res["content"]
                break
            messages.append({"role": "assistant", "content": res["content"], "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                for c in res["tool_calls"]]})
            for c in res["tool_calls"]:
                totals["tool_calls"] += 1
                if mode == "fixed" and totals["tool_calls"] > TOOL_BUDGET_FIXED:
                    out = json.dumps({"error": "tool budget exhausted, answer now with what you have"})
                else:
                    out = run_tool(c["name"], c["args"], repo, mode)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": out})
        agent_span.set_attribute("gen_ai.usage.input_tokens", totals["input"])
        agent_span.set_attribute("gen_ai.usage.output_tokens", totals["output"])
        agent_span.set_attribute("gen_ai.usage.total_tokens", totals["input"] + totals["output"])
        agent_span.set_attribute("triage.tool_calls", totals["tool_calls"])
        agent_span.set_attribute("triage.steps", totals["steps"])
        agent_span.set_attribute("triage.seconds", round(time.time() - t0, 2))
        if answer is None:
            agent_span.status = "error"
            agent_span.set_attribute("error.type", "MaxStepsExceeded")
        agent_span.set_attribute("gen_ai.output.messages", json.dumps([{"role": "assistant", "content": answer}]))
    return {"answer": answer, **totals}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="psf/requests")
    p.add_argument("--issue", type=int, default=6000)
    p.add_argument("--mode", choices=["naive", "fixed"], default="naive")
    a = p.parse_args()
    sentry_sdk.init(
        dsn=os.environ.get("SENTRY_DSN"),
        traces_sample_rate=1.0,
        # spans are created by hand below, so the auto OpenAI integration is switched off to avoid duplicates
        disabled_integrations=[OpenAIIntegration()],
    )
    out = run_agent(a.repo, a.issue, a.mode)
    print(json.dumps(out, indent=2))
    sentry_sdk.flush()


if __name__ == "__main__":
    main()
