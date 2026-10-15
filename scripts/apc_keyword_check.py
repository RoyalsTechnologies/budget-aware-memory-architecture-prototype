#!/usr/bin/env python3
"""Predict apc_paper's cache-hit structure on the T1-T18 stream before a live run.

APC keys its plan cache on one intent keyword per task, extracted by the
cheap LM with the App. B.4.3 prompt (Zhang et al., arXiv 2506.14852v2, §3.1).
A hit requires an exact match of the normalised keyword (§3.2). This script
runs exactly that extraction: the same prompt, ``normalize_keyword``, the
small model and temperature 0 (App. B.2). It covers the 18 goals in task
order and prints:

- each task's raw and normalised keyword;
- the keyword groups;
- the hit structure this implies.

Within one arm/seed/regime stream, the first task of a group misses. Each
later task in the group can hit only if an earlier task in the group was a
successful miss that wrote a template. The printed hit count is therefore an
upper bound.

Usage (needs the LLM endpoint configured in .env; makes 18 x --repeats calls):

    PYTHONPATH=src .venv/bin/python scripts/apc_keyword_check.py
    PYTHONPATH=src .venv/bin/python scripts/apc_keyword_check.py --repeats 3

``--repeats`` > 1 checks determinism at temperature 0. A task whose keyword
varies across repeats is flagged, because then its hit/miss is not stable.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baham.baselines.apc import (  # noqa: E402
    APC_TEMPERATURE,
    KEYWORD_PROMPT,
    _fill,
    normalize_keyword,
)
from baham.llm import call_chat  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "data/tasks/long_horizon_forex.jsonl",
        help="JSONL task file (default: the T1-T18 stream)",
    )
    parser.add_argument("--model", default="llama3.2:1b", help="B.4.3 keyword model")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    tasks = [
        json.loads(line)
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = []
    for task in tasks:
        raws, keys = [], []
        for _ in range(max(1, args.repeats)):
            result = call_chat(
                [{"role": "user", "content": _fill(KEYWORD_PROMPT, query=task["goal"])}],
                model=args.model,
                temperature=APC_TEMPERATURE,
            )
            raw = str(result.get("content", ""))
            raws.append(raw)
            keys.append(normalize_keyword(raw))
        rows.append(
            {
                "task_id": task["task_id"],
                "raw": raws[0],
                "keyword": keys[0],
                "stable": len(set(keys)) == 1,
                "variants": sorted(set(keys)),
            }
        )

    print(f"B.4.3 keywords ({args.model}, temperature {APC_TEMPERATURE}):\n")
    for row in rows:
        flag = "" if row["stable"] else "   [UNSTABLE: " + " | ".join(row["variants"]) + "]"
        print(f"{row['task_id']:<32} {row['keyword']!r}{flag}")
        if row["raw"].strip().lower() != row["keyword"]:
            print(f"{'':<32}   raw: {row['raw'].strip()[:120]!r}")

    groups: OrderedDict[str, list[str]] = OrderedDict()
    for row in rows:
        groups.setdefault(row["keyword"], []).append(row["task_id"])
    print(f"\nKeyword groups ({len(groups)} distinct keywords over {len(rows)} tasks):")
    for keyword, ids in groups.items():
        print(f"  {len(ids):>2} x {keyword!r}: {', '.join(ids)}")

    max_hits = sum(len(ids) - 1 for ids in groups.values())
    print(
        f"\nUpper bound on hits per stream: {max_hits}/{len(rows)} "
        "(each later task in a group, if an earlier one wrote a template)."
    )
    lengths = [len(k.split()) for k in groups]
    if lengths:
        print(f"Keyword length (words): min {min(lengths)}, max {max(lengths)}")
    unstable = [r["task_id"] for r in rows if not r["stable"]]
    if unstable:
        print(f"Unstable keywords at temperature 0: {', '.join(unstable)}")

    if args.json_out:
        args.json_out.write_text(
            json.dumps({"model": args.model, "rows": rows, "groups": groups}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
