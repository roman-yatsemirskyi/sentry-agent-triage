# Issue Triage Agent, traced with Sentry Agent Tracing

A small Python agent for open source maintainers. Give it a repo and an issue number. It reads the issue, searches for possible duplicates, checks which labels exist, and answers with JSON:

```json
{"labels": ["Bug"], "duplicate_of": null, "reply": "2-3 sentence first reply"}
```

Every run is traced by hand with the Sentry Python SDK (3.1), using the AI agent span conventions:

| Span op | One per | Key attributes |
|---|---|---|
| `gen_ai.invoke_agent` | agent run | `gen_ai.usage.*`, `triage.tool_calls`, `triage.steps`, `triage.seconds`, `triage.mode` |
| `gen_ai.chat` | model call | model, input/output messages, input/output tokens, finish reason |
| `gen_ai.execute_tool` | tool call | tool name, arguments, result preview, `triage.result_chars`, `triage.cache_hit`, `error.type` |
| `http.client` | GitHub / LLM request | added automatically by the SDK |

Built for the [DEV Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).

## Two modes

- `naive`: tools return GitHub's raw JSON, no cache, no tool budget.
- `fixed`: tools return only the fields the model needs, repeated calls are cached, and there is a budget of 4 tool calls.

On four real `psf/requests` issues, `fixed` used 14,351 input tokens versus 48,974 for `naive` (3.4x fewer) with the same labels on all four. Raw results are in [`runs/`](runs/), screenshots in [`screenshots/`](screenshots/).

## Run it

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r agent/requirements.txt

export SENTRY_DSN=...                                # a free Sentry project (Python)
export LLM_BASE_URL=https://openrouter.ai/api/v1     # any OpenAI-compatible endpoint
export LLM_API_KEY=...
export LLM_MODEL=nvidia/nemotron-3.5-super-vl:free   # any model with tool calling
export GITHUB_TOKEN=...                              # optional, raises the GitHub API rate limit

python agent/triage_agent.py --repo psf/requests --issue 7658 --mode naive
python agent/triage_agent.py --repo psf/requests --issue 7658 --mode fixed
```

`MOCK_LLM=1` runs a scripted fake model, so you can see the span tree without an LLM key.

Then open Sentry: **Dashboards → AI Agents**, or **Explore → Traces → a trace → Agent Activity**.

## License

MIT
