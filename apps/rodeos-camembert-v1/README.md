# RodeOS Camembert v1

Local-first preclinical research operating system foundation. This is a runnable v1 foundation, not a validated scientific product or a completed Unreal/AI integration.

The Camembert Dashboard is the single user-facing workspace for RodeOS. It is the place from which users work with RodeOS capabilities, operate agents, and inspect their results. Agent execution may be local during development or remote when supported by a configured service.

## Included
- React + TypeScript dashboard on `127.0.0.1:5173`
- FastAPI backend on `127.0.0.1:8001`
- Startup security inspection and live findings panel
- SQLite persistence for assays, observations, arguments and flows
- Server-side API-key protection for mutations
- Append-only JSONL application audit events
- Agent Runtime for defining, registering, running, and inspecting agents
- Local Ollama execution support for model-backed agents
- Temporal VectorWorld observations exposed as a read-only observation layer
- Unreal bridge status interface

## Start on Windows

The backend and frontend run in separate terminal windows.

1. Start the backend from CMD:

```bat
cd /d C:\Users\zaukt\Projects\rodeos\apps\rodeos-camembert-v1\backend
copy .env.example .env
notepad .env
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Set `RODEOS_API_KEY` in `.env` to a unique random value of at least 32 characters. The example value is intentionally not a production secret. Keep `RODEOS_HOST=127.0.0.1`.

2. Start the frontend in a second CMD window:

```bat
cd /d C:\Users\zaukt\Projects\rodeos\apps\rodeos-camembert-v1\frontend
npm.cmd install
npm.cmd run dev
```

3. Open `http://127.0.0.1:5173`.

## Dependency audit

The startup check reports dependency audit as UNKNOWN unless explicitly enabled. To run it at startup, install `pip-audit` in the backend environment and set `RODEOS_RUN_DEPENDENCY_AUDIT=true`. You can also run `python -m pip install pip-audit` then `python -m pip_audit -l` from the backend venv.

## API
- `GET /health`
- `GET /api/v1/security/status`
- `POST /api/v1/security/recheck` (API key)
- `GET /api/v1/system`
- `GET /api/v1/records`
- `POST /api/v1/records` (API key)
- `GET /api/v1/simulation/status`
- `GET /api/v1/agent-runtime/definitions`
- `POST /api/v1/agent-runtime/definitions` (API key)
- `GET /api/v1/agent-runtime/instances`
- `POST /api/v1/agent-runtime/instances` (API key)
- `POST /api/v1/agent-runtime/runs` (API key)
- `GET /api/v1/agent-runtime/runs`
- `GET /api/v1/agent-runtime/runs/{run_id}`

Open `http://127.0.0.1:8001/docs` for the local API docs.

## Agent Runtime status
- The Dashboard is the single user-facing interface for agent operations in RodeOS.
- Local Ollama execution is currently implemented.
- `external` and `managed_remote` runtime types are reserved for future remote execution; they are not implemented yet.
- Agent definitions and run history are currently held in memory and are not persisted across backend restarts.
- Runs are synchronous. Agent-to-agent coordination, cancellation, and arbitrary tool execution are not implemented.
- Models access VectorWorld through agents; they are not connected directly to the VectorWorld engine.
- The legacy `/api/v1/agents` AMBER service is separate from the generic Agent Runtime.

## Security limitations
- Local single-user development baseline only; not a security certification.
- The JSONL audit file is not tamper-proof. Use OS-level access controls and external immutable logging for regulated deployments.
- No remote deployment, TLS termination, SSO, RBAC, rate limiting, malware scanning, encrypted database, or backup automation is included.
- The dependency audit is UNKNOWN when not run; it is never represented as a pass.
- Frontend never embeds the API key. The key is entered for a mutation and sent to the local backend.
- The generic Agent Runtime supports local Ollama execution. Arbitrary model tool execution is not enabled.
- Unreal integration is a documented boundary/status interface, not a live UE connection.
- Biological Brain has no source ingestion, vector database or scientific reasoning configured yet.

Before use with valuable or regulated research data, conduct a security review, configure backups and access control, and validate scientific workflows independently.
