# BackendForge AI

An autonomous backend-development agent built incrementally in Python.

## Current phase: 5 — Task planning and execution

- OpenRouter, Groq, Gemini and local Ollama provider routing.
- Shared LLM usage accounting and optional application request limits.
- Master and specialist agents with assigned tools, workspace restrictions,
  Docker sandbox execution, explicit tool approvals and audit logging.
- Reviewable JSON task plans, dependency validation and sequential dispatch.
- SQLite job/task/attempt persistence, pause and resume at task boundaries,
  and explicit manual retry of failed or interrupted tasks.

Generated code is not automatically production-ready. The agents must report
actual operation results and verification limitations. Template generation,
self-improvement, persistent agent memory and a web dashboard are future work.

## Setup

Python 3.12+ on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"
```

Copy .env.example to .env only if you do not already have .env. Configure at
least one provider. Keep real API keys private. Cloud providers retain quota
limits; their free-tier flags require manual billing verification. Ollama can
run in local-only mode.

```bash
python3 -m pytest -q
python3 main.py
```

## CLI

- /plan <requirement> — create a saved plan using one logical LLM generation.
- /jobs — list saved jobs.
- /job <id> — inspect a plan, task statuses, and reports.
- /run <id> — execute a reviewed plan.
- /resume <id> — continue remaining tasks without repeating completed tasks.
- /retry <id> <task_id> — reset a failed/interrupted task to pending;
  does not execute it.
- /usage, /agents, /tools, /reset, /help, /exit — existing commands.

Data is saved in data/tasks.db and data/usage.db. Do not commit these or .env.
An interrupted task may already have written files. Inspect the workspace and
audit logs before retrying; the engine does not roll back tool side effects.
Planned tasks use a shared workspace, and completed means the specialist
returned a validated successful report, not independently certified code.
