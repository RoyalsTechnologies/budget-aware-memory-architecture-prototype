from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ (without overwriting)."""
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        os.environ.setdefault(key, value)


def agent_model() -> str:
    load_dotenv()
    return os.getenv("AGENT_MODEL") or os.getenv("MODEL") or "llama3.2:1b"


def agent_temperature() -> float:
    """Sampling temperature applied to every architecture's agent run.

    Experiment-wide constant (``AGENT_TEMPERATURE`` in ``.env``). Default 0.0 is
    deterministic; set it above 0 so repeated seeds are genuine independent
    samples and seeded confidence intervals are meaningful.
    """
    load_dotenv()
    raw = os.getenv("AGENT_TEMPERATURE", "0")
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return 0.0


def experiment_seeds() -> list[int]:
    """Deterministic repeat seeds applied to every architecture.

    Experiment-wide constant (``BAHAM_SEEDS`` in ``.env``, comma-separated).
    Default ``[0]`` is a single run; e.g. ``0,1,2`` runs each architecture three
    times so the evaluation can report means and 95% confidence intervals.
    """
    load_dotenv()
    raw = os.getenv("BAHAM_SEEDS", "0")
    seeds: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            seeds.append(int(token))
        except ValueError:
            continue
    return seeds or [0]


def strict_comparison() -> bool:
    """Strict comparison mode (``BAHAM_STRICT_COMPARISON``), default off.

    For paper-faithful comparisons (docs/BASELINES_PAPER_FAITHFUL_SPEC.md):
    the model's own final answer is scored with nothing appended, a run that
    never finishes counts as unfinished, and every harness assist is off
    (workflow steering, progress hints, the rule gate and BA-HAM-only nudges).
    The horizon floor stays, because it is part of the protocol. Off by
    default so legacy runs and reported results reproduce unchanged.
    """
    load_dotenv()
    return os.getenv("BAHAM_STRICT_COMPARISON", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def context_controller_settings() -> tuple[str, str, bool]:
    """BA-HAM's context controller: (mode, policy path, explore).

    ``BAHAM_CONTEXT_CONTROLLER`` is ``off`` (default), ``teacher`` or
    ``learned``; ``BAHAM_CONTEXT_POLICY`` is the learned checkpoint and
    ``BAHAM_CONTEXT_EXPLORE`` samples from it (for training runs only).
    Off by default so the registered v2 configuration stays reproducible.
    """
    load_dotenv()
    mode = os.getenv("BAHAM_CONTEXT_CONTROLLER", "off").strip().lower() or "off"
    if mode not in {"off", "teacher", "learned"}:
        raise ValueError(
            f"BAHAM_CONTEXT_CONTROLLER must be off/teacher/learned, not {mode!r}"
        )
    explore = os.getenv("BAHAM_CONTEXT_EXPLORE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    return mode, os.getenv("BAHAM_CONTEXT_POLICY", "").strip(), explore


def perturbation_condition() -> str:
    """Live tool-output perturbation (``BAHAM_PERTURBATION``), default ``clean``.

    One of ``clean``, ``noisy``, ``stale``, ``poisoned`` or ``mixed``; applied
    identically to every architecture (see ``baham.perturbations``).
    """
    load_dotenv()
    return os.getenv("BAHAM_PERTURBATION", "clean").strip().lower() or "clean"


def baham_memory_pack() -> bool:
    """BA-HAM's memory pack (``BAHAM_MEMORY_PACK``), default on.

    Setting it to false is the *window-only* control: BA-HAM keeps its context
    window, but neither its memory pack nor its action ledger reaches the
    model, so the contribution of memory beyond the window can be measured.
    """
    load_dotenv()
    return os.getenv("BAHAM_MEMORY_PACK", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def baham_task_card() -> bool:
    """BA-HAM's task card (``BAHAM_TASK_CARD``), default off.

    When on, BA-HAM's context window shows the full goal message (goal plus
    the full tool catalogue) at step 1 only. From step 2 it shows a task card
    held in BA-HAM's memory instead: the goal text verbatim and the
    specifications of only the tools the goal names or BA-HAM has used. Off by
    default so that the registered v2 configuration stays reproducible.
    """
    load_dotenv()
    return os.getenv("BAHAM_TASK_CARD", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def baham_context_window() -> bool:
    """BA-HAM's context window (``BAHAM_CONTEXT_WINDOW``), default on.

    BA-HAM's specified context policy keeps the system prompt, the task, the
    latest tool result and the current step with its memory pack. Setting it
    to false is an ablation that gives BA-HAM the full transcript instead, so
    the share of its token saving due to the window can be measured.
    """
    load_dotenv()
    return os.getenv("BAHAM_CONTEXT_WINDOW", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def rule_gate() -> bool:
    """Whether the finish-gate (restate the standing rule before finishing) is on.

    Experiment-wide constant (``BAHAM_RULE_GATE`` in ``.env``), applied to every
    architecture equally. It refuses an early finish until the final answer
    restates the goal's standing rule, so a weak model is nudged to surface the
    rule rather than omitting it. Unlike the old BA-HAM-only assist, it is
    architecture-neutral, so the comparison stays fair.
    """
    load_dotenv()
    return os.getenv("BAHAM_RULE_GATE", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def enforce_horizon() -> bool:
    """Whether memory-probe tasks must run to their designed recall horizon.

    Experiment-wide constant (``BAHAM_ENFORCE_HORIZON`` in ``.env``). When true,
    an early finish is refused until each task's ``memory_required_at`` step, so
    the designed delayed-recall delay actually elapses for every architecture.
    """
    load_dotenv()
    return os.getenv("BAHAM_ENFORCE_HORIZON", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def harness_steering() -> bool:
    """Whether the live agent loop applies its workflow-steering heuristics.

    Experiment-wide constant (``BAHAM_HARNESS_STEERING`` in ``.env``, default
    on). The live loop carries four architecture-neutral corrections for weak
    models: repeated-pair rewriting, stalled-phase rewriting, phase-checklist
    auto-finish, and the required-tool finish blocker. Turning them off runs
    the raw model so an ablation can test whether architecture rankings depend
    on harness steering rather than on memory. The store simulator never uses
    them, so this knob affects live runs only.
    """
    load_dotenv()
    return os.getenv("BAHAM_HARNESS_STEERING", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def llm_provider_name() -> str:
    """Name the configured chat provider without requiring credentials to resolve."""
    load_dotenv()
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("OPENROUTER_API_KEY"):
        return "openrouter"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("OLLAMA_API_KEY") or os.getenv("OLLAMA_BASE_URL"):
        return "ollama"
    return "unset"


def llm_credentials() -> tuple[str, str]:
    """Return (api_key, base_url) for OpenAI-compatible chat APIs."""
    load_dotenv()
    openai_key = os.getenv("OPENAI_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    ollama_key = os.getenv("OLLAMA_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")

    if openai_key:
        api_key = openai_key
        base_url = base_url or "https://api.openai.com/v1"
    elif openrouter_key:
        api_key = openrouter_key
        base_url = base_url or "https://openrouter.ai/api/v1"
    elif groq_key:
        api_key = groq_key
        base_url = base_url or "https://api.groq.com/openai/v1"
    elif ollama_key:
        api_key = ollama_key
        base_url = (
            os.getenv("OLLAMA_BASE_URL") or base_url or "http://localhost:11434/v1"
        )
    else:
        raise RuntimeError(
            "Missing OPENAI_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, or OLLAMA_API_KEY."
        )
    return api_key, base_url.rstrip("/")
