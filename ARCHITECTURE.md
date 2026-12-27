# NexusAI Architecture

## 1. Purpose and status

NexusAI is an enterprise AI gateway and knowledge platform. The current codebase is a **modular monolith built with FastAPI**. It provides a unified model-provider interface, team-scoped API-key authentication, routing, usage/budget controls, resilience, evaluation routes, and knowledge workflows.

This document separates the current implementation from the intended target architecture. PostgreSQL runtime persistence is still in progress; SQLite remains active in the application.

## 2. Current high-level architecture

```mermaid
flowchart TB
    Client[API clients / applications] --> API[FastAPI application]
    API --> Auth[Authentication and team API keys]
    API --> Gateway[Gateway router]
    Gateway --> Policy[Routing policy]
    Gateway --> Limits[Team RPM and budget controls]
    Gateway --> Resilience[Retry and circuit breaker]
    Resilience --> OpenAI[OpenAI adapter]
    Resilience --> Gemini[Gemini adapter]
    Resilience --> Ollama[Ollama adapter]
    API --> Eval[Evaluation routes]
    API --> Knowledge[Knowledge and document routes]
    Auth --> SQLite[(SQLite user store)]
    Limits --> GatewayDB[(SQLite gateway store)]
    Knowledge --> Files[(Document / knowledge storage)]
```

The application currently initializes SQLite user and gateway stores during FastAPI startup. Provider adapters are invoked by the gateway; evaluation and knowledge routes are hosted in the same application.

## 3. Chat request lifecycle

A typical non-streaming gateway request follows this sequence:

1. The client calls `POST /v1/chat/completions` with a bearer API key.
2. The authentication layer validates the key and resolves its team context.
3. The gateway selects a provider/model according to the requested or configured routing policy.
4. Team request-rate limits are checked.
5. A budget reservation is created before provider execution.
6. The selected provider adapter sends the request.
7. Retry and circuit-breaker logic handle eligible provider failures. The router may attempt another eligible provider according to its failover behavior.
8. The provider response is normalized to the gateway's OpenAI-compatible response shape.
9. Usage and budget reservation are settled and recorded.
10. The API returns the response to the client.

Exact accounting and failure behavior should be validated against the current implementation and tests before making production guarantees.

## 4. Streaming

The gateway supports server-sent event (SSE) streaming. Provider failover is possible before response content has been emitted to the client. Once a stream has started, transparent mid-stream failover is not guaranteed because the client may already have received partial output.

## 5. Provider adapters

The current provider layer includes:

- **OpenAI** — hosted provider accessed through an HTTP client.
- **Gemini** — hosted provider accessed through an HTTP client using the adapter's supported API format.
- **Ollama** — local model provider.

Provider capabilities are not identical. Tool/function calling and other advanced request options must be checked per adapter; they should not be assumed to work consistently across all providers.

## 6. Routing

The routing engine exposes four policies:

| Policy | Purpose | Current qualification |
|---|---|---|
| `balanced` | Balance configured provider characteristics | Uses routing configuration |
| `cheapest` | Prefer lower configured cost | Depends on configured pricing data |
| `fastest` | Prefer providers with lower observed latency | Latency tracking is process-local |
| `quality` | Prefer providers with higher configured quality score | Uses configured scores, not automatic quality evaluation |

The `fastest` policy's observations are local to the running process. Multiple workers do not share a common latency history in the current design.

## 7. Resilience

The current resilience layer includes retries, exponential backoff, and a circuit breaker.

Observed implementation defaults in the current code include:

- Retry attempts: 3.
- Initial backoff: 0.25 seconds.
- Circuit-breaker failure threshold: 3.
- Circuit-breaker recovery interval: 30 seconds.

Circuit-breaker state is process-local. These values are implementation defaults and may be overridden or changed; verify the active configuration before relying on them operationally.

## 8. Authentication and data model

Team API keys use the `nxs_live_` prefix. Key material is hashed for storage rather than stored as plaintext. Authentication resolves the API key to a team context used by gateway limits and accounting.

The current SQLite gateway store creates the following tables:

- `gateway_teams`
- `gateway_api_keys`
- `gateway_request_events`
- `gateway_budget_reservations`
- `gateway_usage_ledger`

The SQLite authentication store creates the `users` table.

The evaluation API includes:

- `POST /api/eval/team` — creates evaluation team/key resources.
- `GET /api/eval/providers` — reports available provider identifiers.

## 9. Budget reservation and settlement

The gateway uses a reserve/settle pattern: reserve budget before provider execution, then reconcile the reservation with usage after execution. Request events and usage-ledger records support tracking. Failure and cancellation paths should be tested to ensure reservations are not left unresolved and accounting remains consistent.

## 10. Knowledge platform

The same FastAPI application also hosts user authentication, document routes, knowledge-base functionality, and Ollama-backed question answering. These capabilities share the application process but are distinct from the model gateway request path.

## 11. PostgreSQL migration status

A PostgreSQL schema named `nexusai` has been prepared separately. It contains the planned relational tables:

1. `users`
2. `gateway_teams`
3. `gateway_api_keys`
4. `gateway_request_events`
5. `gateway_budget_reservations`
6. `gateway_usage_ledger`

A restricted `nexusai_app` database role has been prepared for the NexusAI schema. The role is not intended to access the unrelated public schema.

**Important:** The current application runtime still initializes and uses `SQLiteUserStore` and `SQLiteGatewayStore`. PostgreSQL schema preparation and a PostgreSQL connection test do not, by themselves, mean the application is using PostgreSQL. Runtime store implementations, dependency injection, migrations, and integration tests must be completed before switching the application backend.

## 12. Target architecture

The following is a direction for future evolution, not a statement that these services are already deployed.

```mermaid
flowchart TB
    Clients[Applications and SDKs] --> Edge[API gateway / authentication]
    Edge --> DataPlane[Model gateway data plane]
    Edge --> ControlPlane[Control plane]
    DataPlane --> Router[Policy router]
    Router --> Providers[Provider adapters]
    Providers --> Models[OpenAI / Gemini / Ollama / future providers]
    DataPlane --> Redis[(Redis: distributed limits and cache)]
    DataPlane --> Postgres[(PostgreSQL: teams, keys, events, usage)]
    ControlPlane --> Postgres
    DataPlane --> Queue[Async event / trace queue]
    Queue --> Workers[Evaluation and analytics workers]
    Workers --> Postgres
    ControlPlane --> Admin[Admin and operations dashboard]
```

Potential separation:
- **Data plane:** low-latency authentication, routing, provider execution, streaming, and usage enforcement.
- **Control plane:** teams, keys, policies, budgets, provider configuration, and administrative workflows.
- **Persistence:** PostgreSQL for durable relational state.
- **Distributed state/cache:** Redis for shared rate limits, coordination, and caching.
- **Async processing:** queue and workers for traces, evaluations, and analytics.

## 13. Known gaps and roadmap

| Capability | Status in current implementation |
|---|---|
| PostgreSQL runtime persistence | Schema prepared; application runtime integration in progress |
| Redis distributed limits/state | Planned |
| Semantic cache | Planned |
| PII redaction | Planned |
| Verified blocked-topic enforcement | Not established as implemented |
| JSON-schema validation / repair | Planned |
| Prompt registry and versioning | Planned |
| Automated evaluation runner | Evaluation routes exist; full runner is not established |
| Durable trace queue/store | Planned |
| Admin/operations dashboard | Planned |
| Refund-resolution agent | Planned |
| Chaos-testing header | Planned |
| Concurrent streaming/load test suite | Not yet established |
| Shadow traffic | Planned |
| MCP integrations | Planned |

## 14. Testing and operational checks

Before release, validate at least:

- API-key authentication, invalid/revoked keys, and team isolation.
- RPM enforcement and concurrent budget reservations.
- Accurate usage settlement on success, provider error, timeout, and cancellation.
- Retry limits, circuit-breaker transitions, and provider failover.
- SSE behavior before and after the first emitted event.
- Provider-specific request options and error normalization.
- Persistence initialization and migration behavior for the selected backend.
- Multi-worker behavior if process-local state remains in use.

Run the repository's actual test suite and report the exact result. Do not infer test coverage from documentation or from a successful compile check.

## 15. Architecture principles

- Keep tenant boundaries explicit in authentication, queries, and accounting.
- Use least-privilege database credentials and isolate NexusAI data from unrelated schemas.
- Never log plaintext API keys or provider credentials.
- Make provider capabilities explicit rather than assuming feature parity.
- Distinguish implemented behavior from planned architecture.
- Prefer durable shared state for production multi-worker deployments.
