#!/usr/bin/env python3
"""Matched live MT5 comparison recorded as dashboard experiment step50_live."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / "data/tasks/step50_live_forex.jsonl").read_text().splitlines()[0])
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
        (OUT / f"{architecture}.json").write_text(json.dumps(body, indent=2), encoding="utf-8")
        extra = body.get("extra") or {}
        row = {
            "architecture": body.get("architecture"),
            "success": body.get("success"),
            "steps": body.get("steps"),
            "token_cost": body.get("token_cost"),
            "delayed_recall_success": extra.get("delayed_recall_success", body.get("delayed_recall_success")),
            "experiment": extra.get("experiment"),
        }
        summary.append(row)
        print(json.dumps(row, indent=2), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("All four architectures finished. Open Results → Forex → step50_live.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
