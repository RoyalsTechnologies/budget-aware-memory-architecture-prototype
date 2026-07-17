# syntax=docker/dockerfile:1

FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app

# Toolchain for the app-building agent to scaffold, test, and containerize
# full-stack apps in-container: Node/npm (React), Django deps, git, and the
# Docker CLI (talks to the host daemon via a mounted socket in compose).
RUN apt-get update && apt-get install -y --no-install-recommends \
        nodejs npm git curl ca-certificates docker.io \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install -e '.[agents,forex]' && pip install httpx
# Backend build stack so the agent can run `python manage.py test` for the
# React+Django scaffold template inside the container.
RUN pip install 'Django>=5.0,<6.0' 'djangorestframework>=3.15,<4.0' \
        'django-cors-headers>=4.3,<5.0'

COPY --from=frontend-builder /app/frontend/dist ./frontend/dist
COPY data ./data
COPY outputs ./outputs
COPY docs ./docs

EXPOSE 8000
CMD ["uvicorn", "baham.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
