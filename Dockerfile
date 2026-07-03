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

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install -e . && pip install httpx

COPY --from=frontend-builder /app/frontend/dist ./frontend/dist
COPY outputs ./outputs
COPY docs ./docs

EXPOSE 8000
CMD ["uvicorn", "baham.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
