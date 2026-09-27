#!/usr/bin/env python3
"""Matched live MT5 comparison recorded as dashboard experiment step50_live.

This script is a single-pass pilot of a short one-pair loop. The 50-step
value is a safety cap. Completed runs of this task finished in 7–10 steps,
so the script is not a long-horizon evaluation. ``long_horizon`` in the
payload only selects the multi-phase prompt. The written manifest records
model, temperature, tokenizer, and prompt hash so a later seeded run can be
compared honestly. Token counts from one pass are a point estimate, not a
finding.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baham.agents.forex import FOREX_PROMPT_TEMPLATE, forex_system_prompt  # noqa: E402
from baham.experiment_protocol import evaluation_manifest, write_manifest  # noqa: E402

TASK = json.loads(
    (ROOT / "data/tasks/step50_live_forex.jsonl").read_text().splitlines()[0]
)
API = "http://localhost:8044/api/agent/run"
OUT = ROOT / "outputs" / "step50_live"
ARCHES = ("baham", "fixed_rag", "hiagent", "agentic_plan_caching")


def run_one(architecture: str) -> dict:
    payload = {
        "agent_type": "forex",
        "goal": TASK["goal"],
        "architecture": architecture,
        "budget_regime": "balanced",
        "max_steps": 50,
        "orchestrator": "langgraph",
        "allow_orders": False,
        "max_units": 1000,
        "record": True,
        "experiment": "step50_live",
        "success_checks": TASK["success_checks"],
        "early_checks": TASK["early_checks"],
        "task_id": TASK["task_id"],
        "long_horizon": True,
    }
    req = urllib.request.Request(
        API,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read().decode())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for architecture in ARCHES:
        print(f"=== {architecture} ===", flush=True)
        try:
            body = run_one(architecture)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode()[:800]
            print(f"FAILED {architecture}: {exc} {detail}", flush=True)
            return 1
        (OUT / f"{architecture}.json").write_text(
            json.dumps(body, indent=2), encoding="utf-8"
        )
        extra = body.get("extra") or {}
        row = {
            "architecture": body.get("architecture"),
            "success": body.get("success"),
            "steps": body.get("steps"),
            "token_cost": body.get("token_cost"),
            "delayed_recall_success": extra.get(
                "delayed_recall_success", body.get("delayed_recall_success")
            ),
            "experiment": extra.get("experiment"),
            "model": body.get("model") or extra.get("model"),
            "tokenizer": extra.get("tokenizer"),
            "token_cost_source": extra.get("token_cost_source"),
        }
        summary.append(row)
        print(json.dumps(row, indent=2), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_manifest(
        OUT / "manifest.json",
        evaluation_manifest(
            kind="step50_live_pilot",
            seeds=[0],
            prompt_template=FOREX_PROMPT_TEMPLATE,
            prompt_text=forex_system_prompt(
                max_units=1000, allow_orders=False, long_horizon=True
            ),
            extra={
                "task_id": TASK["task_id"],
                "tasks_file": "data/tasks/step50_live_forex.jsonl",
                "architectures": list(ARCHES),
                "budget_regime": "balanced",
                "max_steps": 50,
                "allow_orders": False,
                "repeat_count": 1,
                "claim_level": "single_run_observation",
                "quality_ceiling_note": (
                    "Success and delayed-recall labels saturate when the final "
                    "report restates observed account/RSI facts. Token counts "
                    "on this script are a point estimate until seeds > 1."
                ),
            },
        ),
    )
    print("Wrote protocol manifest. Open Results → Forex → step50_live.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
