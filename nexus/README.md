# NEXUS

NEXUS is an experimental local-first AI assistant project. This directory is intentionally separate from the existing Minecraft mod at the repository root.

## Current status

The first milestone is the chat interface and a small API contract. The interface stores conversations in the browser and talks to a local backend at `/api/chat`. The backend currently returns an explicit `503 model_not_configured` response until a real model adapter is implemented. It does not pretend that a model is running.

## Run the interface

From this directory:

```bash
python -m http.server 5173
```

Open http://localhost:5173. The UI loads without a backend; sending a message requires the API below.

## Run the API

Use Python 3.11+:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --reload --port 8000
```

For local development, serve the frontend on port 5173 and configure the API URL in the interface settings as `http://127.0.0.1:8000`.

## Next milestones

1. Implement a real local inference adapter and model capability detection.
2. Add streamed responses and cancellation.
3. Add deterministic tool execution and independent verification.
4. Add optional external-model routing with explicit user consent.
5. Add evaluations before changing model weights or reasoning policies.

The UI and API are a foundation, not evidence of model-level performance. A competitive foundation model requires substantial data and compute; this project will measure capability rather than claim it.
