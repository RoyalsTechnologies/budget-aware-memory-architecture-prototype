# Full-Stack Build Workspace (React + Django + Docker)

This is an isolated sandbox for a long-horizon, full-stack application build.

## What is already scaffolded (working baseline)

- `backend/` — Django 5 + Django REST Framework project (`config`) with a `todos`
  app exposing a CRUD REST API at `/api/todos/`. SQLite storage. Backend unit
  tests live in `backend/todos/tests.py`.
- `frontend/` — React 18 + Vite single-page app that lists, creates, toggles, and
  deletes todos by calling the backend API.
- `docker-compose.yml` — builds and runs both services (`backend` on :8000,
  `frontend` on :5173).

## Agent responsibilities

1. Verify the scaffold: install deps, run backend tests, confirm they pass.
2. Implement any missing feature required by the goal (e.g. extra fields,
   filtering, validation) in both the API and the UI.
3. Keep the backend tests green and add tests for new behavior.
4. Ensure `docker compose config` is valid and (if Docker is available) the
   images build.
5. Finish with a `final_answer` listing files created/changed, test results,
   and how each requirement was met.

## Layout

```
backend/
  manage.py
  requirements.txt
  Dockerfile
  config/        # Django project (settings, urls, wsgi)
  todos/         # todo app (models, serializers, views, urls, tests)
frontend/
  package.json
  vite.config.js
  index.html
  Dockerfile
  src/           # React app (main, App, api client)
docker-compose.yml
```
