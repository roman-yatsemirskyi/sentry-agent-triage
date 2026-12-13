#!/bin/bash
# usage: ./run.sh <owner/repo> <issue> <naive|fixed>
# Reads the Sentry DSN and the LLM key from local files that are never committed.
set -e
export SENTRY_DSN="${SENTRY_DSN:-$(tr -d '\r\n' < .sentry_dsn)}"
export LLM_API_KEY="${LLM_API_KEY:-$(tr -d '\r\n' < .llm_key)}"
export LLM_BASE_URL="${LLM_BASE_URL:-https://openrouter.ai/api/v1}"
export LLM_PROVIDER="${LLM_PROVIDER:-openrouter}"
export LLM_MODEL="${LLM_MODEL:-nvidia/nemotron-3.5-super-vl:free}"
"${PYTHON:-python}" agent/triage_agent.py --repo "$1" --issue "$2" --mode "$3"
