from __future__ import annotations

from .models import Architecture

# Thesis benchmark set: only the two selected paper comparators and BA-HAM.
BASELINE_ARCHITECTURES = [
    Architecture.HIAGENT,
    Architecture.AGENTIC_PLAN_CACHING,
    Architecture.BAHAM,
]

ABLATION_ARCHITECTURES = [
    Architecture.BAHAM,
    Architecture.BAHAM_NO_SEMANTIC,
    Architecture.BAHAM_NO_PLAN_CACHE,
    Architecture.BAHAM_NO_ARCHIVE,
    Architecture.BAHAM_NO_CONTROLLER,
]
