# Archived — not live code

- `gen1_src/`, `gen1_backend/` — early prototype generation. Nothing under `pipeline/`, `orchestrator/`, or `api/` imports these.
- `gen2_api_routes.py` — mid-attempt API that imported `app.services.video_service` from `gen1_backend`, which isn't reachable from the live `api/` package. Superseded by `api/main.py`.

Kept for reference only. See `KAVES_gap_analysis.md` §0.
