# NexusAI

NexusAI is an enterprise AI gateway and knowledge platform built with Python and FastAPI. It provides a unified API for supported model providers, team-scoped API keys, request limits, budget tracking, provider routing, and resilience controls, alongside knowledge-management and retrieval features.

> **Implementation status:** This repository is under active development. This document distinguishes current behavior from planned work. In particular, PostgreSQL runtime persistence is not yet integrated: the current application stores remain SQLite-backed.

## Current capabilities

- FastAPI application with modular gateway, authentication, knowledge, and evaluation components.
- Provider adapters for OpenAI, Gemini, and Ollama.
- OpenAI-compatible chat-completions endpoint at `POST /v1/chat/completions`, authenticated with a bearer API key.
- Team-scoped API keys using the `nxs_live_` prefix; stored key material is hashed.
- Team-level requests-per-minute enforcement and budget reservation/settlement.
- Routing policies: `balanced`, `cheapest`, `fastest`, and `quality`.
- Provider retry/backoff, failover, and circuit-breaker handling.
- Server-sent event (SSE) streaming support.
- Evaluation endpoints:
  - `POST /api/eval/team`
  - `GET /api/eval/providers`
- Existing user authentication, document/knowledge workflows, and Ollama-backed Q&A functionality.

## Architecture at a glance

The current deployment is a modular monolith: one FastAPI application hosts the gateway, authentication, evaluation, and knowledge features. Provider calls are made through provider adapters. The active user and gateway stores are SQLite.

See [ARCHITECTURE.md](ARCHITECTURE.md) for request flow, storage details, resilience behavior, and the target architecture.

## Requirements

- Python 3.10 or newer (use the version supported by the current dependency set).
- A provider credential for whichever hosted provider you intend to use.
- Ollama installed and running if you intend to use the local Ollama provider.

## Local setup (Windows PowerShell)

From the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

Create or update the environment file used by the application. Add only the provider credentials and settings you need. Do not commit `.env` or paste credentials into issue reports.

Start the API (adjust the module path if your local checkout uses a different ASGI entry point):

```powershell
$env:PYTHONPATH = (Get-Location).Path
uvicorn backend.app.main:app --reload
```

If your checkout's package layout exposes `app.main:app` from the `backend` directory instead, run:

```powershell
Set-Location backend
uvicorn app.main:app --reload
```

## Tests

Run tests from the repository root:

```powershell
.\venv\Scripts\python.exe -m pytest
```

Run a focused test file when debugging:

```powershell
.\venv\Scripts\python.exe -m pytest backend\tests\
```

Record the actual command and result when reporting test status. Do not treat a successful import or compile check as a passing test suite.

## Gateway behavior and limitations

- The `quality` routing policy uses configured provider scores; it is not an automatic model-quality evaluation system.
- The fastest-provider measurements are process-local.
- Circuit-breaker state is process-local and therefore is not shared across multiple application workers.
- Streaming failover can occur before content is sent to the client. Once a stream has started, transparent mid-stream failover is not guaranteed.
- Provider feature support differs; for example, tool/function calling is not enabled uniformly across all providers.

## Persistence status

The current application startup initializes `SQLiteUserStore` and `SQLiteGatewayStore`. The gateway's SQLite store manages team, API-key, request-event, budget-reservation, and usage-ledger records; the authentication store manages users.

A PostgreSQL `nexusai` schema has been prepared separately with tables for users, teams, API keys, request events, budget reservations, and usage ledger. The application runtime has **not yet been switched to PostgreSQL**. Until PostgreSQL store implementations, dependency wiring, migrations, and tests are complete, SQLite remains the active persistence layer. Do not describe PostgreSQL as production-integrated.

## Planned work / known gaps

The following items are not represented as completed capabilities unless implemented and tested in the codebase:

- PostgreSQL-backed runtime stores and migration-driven initialization.
- Redis-backed distributed rate limits, budgets, and circuit-breaker state.
- Semantic response caching.
- PII redaction and verified blocked-topic enforcement.
- JSON-schema validation and structured-output repair.
- Prompt registry and version management.
- Automated evaluation runner and durable trace storage/queue.
- Operational dashboard and advanced observability.
- Refund-resolution agent.
- Chaos-testing header and concurrent streaming/load tests.
- Shadow traffic and MCP integrations.

## Security notes

- Keep `.env`, provider keys, database passwords, and generated API keys out of source control.
- Use least-privilege database roles.
- Do not expose the PostgreSQL application role's credentials in logs or support messages.
- Back up existing databases before applying schema or migration changes.
- Keep unrelated application schemas and data isolated from NexusAI changes.

## Development status

NexusAI is actively evolving. Verify the current branch, configuration, test output, and database wiring before deploying. Features described as planned or in progress should not be represented as production-ready.
