# RodeOS Camembert v1

Local-first preclinical research operating system foundation. This is a runnable v1 foundation, not a validated scientific product or a completed Unreal/AI integration.

## Included
- React + TypeScript dashboard on `127.0.0.1:5173`
- FastAPI backend on `127.0.0.1:8001`
- Startup security inspection and live findings panel
- SQLite persistence for assays, observations, arguments and flows
- Server-side API-key protection for mutations
- Append-only JSONL application audit events
- Agent-run boundary and Unreal bridge status interface

## Start on Windows PowerShell

1. Open PowerShell and go to the project folder.
2. Start backend in its own terminal:

```powershell
cd C:\Users\zaukt\Projects\rodeos\backend
Copy-Item .env.example .env
notepad .env
.\run.ps1
```

Set `RODEOS_API_KEY` in `.env` to a unique random value of at least 32 characters. The example value is intentionally not a production secret. Keep `RODEOS_HOST=127.0.0.1`.

3. Start frontend in a second terminal:

```powershell
cd C:\Users\zaukt\Projects\rodeos\frontend
npm.cmd install
npm.cmd run dev
```

4. Open `http://127.0.0.1:5173`.

## Dependency audit

The startup check reports dependency audit as UNKNOWN unless explicitly enabled. To run it at startup, install `pip-audit` in the backend environment and set `RODEOS_RUN_DEPENDENCY_AUDIT=true`. You can also run `python -m pip install pip-audit` then `python -m pip_audit -l` from the backend venv.

## API
- `GET /health`
- `GET /api/v1/security/status`
- `POST /api/v1/security/recheck` (API key)
- `GET /api/v1/system`
- `GET /api/v1/records`
- `POST /api/v1/records` (API key)
- `POST /api/v1/agents/run` (API key; currently returns not_configured)
- `GET /api/v1/simulation/status`

Open `http://127.0.0.1:8001/docs` for the local API docs.

## Security limitations
- Local single-user development baseline only; not a security certification.
- The JSONL audit file is not tamper-proof. Use OS-level access controls and external immutable logging for regulated deployments.
- No remote deployment, TLS termination, SSO, RBAC, rate limiting, malware scanning, encrypted database, or backup automation is included.
- The dependency audit is UNKNOWN when not run; it is never represented as a pass.
- Frontend never embeds the API key. The key is entered for a mutation and sent to the local backend.
- Agent execution is disabled/not configured. No model is allowed to execute arbitrary tools.
- Unreal integration is a documented boundary/status interface, not a live UE connection.
- Biological Brain has no source ingestion, vector database or scientific reasoning configured yet.

Before use with valuable or regulated research data, conduct a security review, configure backups and access control, and validate scientific workflows independently.
