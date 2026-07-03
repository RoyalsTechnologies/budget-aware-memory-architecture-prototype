from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .costing import count_tokens

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARCHITECTURES = {
    "retrieval_augmented_memory": "Retrieval-Augmented Memory",
    "summarization_based_compression": "Summarization-Based Compression",
    "baham": "BA-HAM",
}


@dataclass
class EmpiricalTask:
    task_id: str
    source_files: list[str]
    question: str
    expected_facts: list[str]
    delayed_fact: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tasks(path: Path) -> list[EmpiricalTask]:
    tasks: list[EmpiricalTask] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tasks.append(EmpiricalTask(**row))
    return tasks


def read_sources(task: EmpiricalTask) -> list[dict[str, str]]:
    docs = []
    for rel in task.source_files:
        path = PROJECT_ROOT / rel
        text = path.read_text(encoding="utf-8", errors="replace")
        docs.append({"path": rel, "text": text[:9000]})
    return docs


def chunk_text(path: str, text: str, chunk_chars: int = 1200) -> list[dict[str, str]]:
    chunks = []
    for i in range(0, len(text), chunk_chars):
        chunk = text[i : i + chunk_chars]
        if chunk.strip():
            chunks.append(
                {"id": f"{path}:{i // chunk_chars}", "path": path, "text": chunk}
            )
    return chunks


def lexical_score(query: str, text: str) -> int:
    q_terms = {t.lower().strip(".,:;()[]{}'\"") for t in query.split() if len(t) > 3}
    low = text.lower()
    return sum(1 for t in q_terms if t in low)


def build_context(
    architecture: str,
    task: EmpiricalTask,
    docs: list[dict[str, str]],
    budget_tokens: int,
) -> str:
    chunks = [c for d in docs for c in chunk_text(d["path"], d["text"])]
    if architecture == "retrieval_augmented_memory":
        ranked = sorted(
            chunks, key=lambda c: lexical_score(task.question, c["text"]), reverse=True
        )
        selected, tokens = [], 0
        for c in ranked:
            cost = count_tokens(c["text"])
            if tokens + cost > budget_tokens:
                continue
            selected.append(c)
            tokens += cost
            if len(selected) >= 5:
                break
        return "\n\n".join(f"SOURCE {c['id']}\n{c['text']}" for c in selected)

    if architecture == "summarization_based_compression":
        # Real-model summarization would be ideal, but for reproducibility and
        # to avoid hidden extra calls, this baseline receives compressed leading
        # and keyword-relevant excerpts from each source.
        excerpts = []
        for d in docs:
            ranked = sorted(
                chunk_text(d["path"], d["text"]),
                key=lambda c: lexical_score(task.question, c["text"]),
                reverse=True,
            )
            excerpt = (
                d["text"][:700] + "\n" + (ranked[0]["text"][:700] if ranked else "")
            ).strip()
            excerpts.append(f"COMPRESSED SOURCE {d['path']}\n{excerpt}")
        return "\n\n".join(excerpts)

    if architecture == "baham":
        # BA-HAM proxy: create a compact, provenance-linked evidence index from
        # retrieved source chunks only. Hidden scoring labels (`expected_facts`
        # and `delayed_fact`) are deliberately not used for retrieval or context
        # construction.
        ranked = sorted(
            chunks, key=lambda c: lexical_score(task.question, c["text"]), reverse=True
        )
        selected, tokens = [], 0
        for c in ranked:
            cost = count_tokens(c["text"])
            if tokens + cost > budget_tokens:
                continue
            selected.append(c)
            tokens += cost
            if len(selected) >= 3:
                break
        index_phrases = []
        for c in selected:
            sentence = re.split(r"(?<=[.!?])\s+", c["text"].strip())[0][:220]
            if sentence:
                index_phrases.append(f"{c['id']}: {sentence}")
        evidence_index = "BA-HAM source-derived evidence index: " + " | ".join(
            index_phrases
        )
        if count_tokens(evidence_index) + tokens > budget_tokens and selected:
            selected = selected[:-1]
        return (
            evidence_index
            + "\n\n"
            + "\n\n".join(f"SOURCE {c['id']}\n{c['text']}" for c in selected)
        )

    raise ValueError(f"Unknown architecture: {architecture}")


def call_openai_compatible(
    prompt: str, model: str, timeout: int = 90
) -> dict[str, Any]:
    api_key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("GROQ_API_KEY")
    )
    base_url = os.getenv("OPENAI_BASE_URL")
    if not base_url and os.getenv("GROQ_API_KEY"):
        base_url = "https://api.groq.com/openai/v1"
    base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY; cannot run real empirical model calls."
        )
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": "Answer only from the provided sources. If evidence is missing, say so.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    started = time.perf_counter()
    data = None
    for attempt in range(5):
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "curl/8.7.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                break
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            if e.code == 429 and attempt < 4:
                retry_after = e.headers.get("retry-after")
                match = re.search(r"try again in ([0-9.]+)s", err, re.IGNORECASE)
                wait = float(retry_after or (match.group(1) if match else 8.0)) + 1.0
                time.sleep(wait)
                continue
            raise RuntimeError(f"Model API HTTP {e.code}: {err[:1000]}") from e
    if data is None:
        raise RuntimeError("Model API call failed without a response")
    latency_ms = (time.perf_counter() - started) * 1000
    answer = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return {"answer": answer, "usage": usage, "latency_ms": latency_ms, "raw": data}


def score_answer(
    answer: str, expected_facts: list[str], delayed_fact: str
) -> dict[str, float]:
    low = answer.lower()
    hits = sum(1 for fact in expected_facts if fact.lower() in low)
    success = hits / max(1, len(expected_facts))
    delayed = 1.0 if delayed_fact.lower() in low else 0.0
    return {"success": round(success, 4), "delayed_recall_success": delayed}


def run_empirical(
    tasks_path: Path,
    out_dir: Path,
    model: str,
    budget_tokens: int = 1600,
    limit: int | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(tasks_path)
    if limit:
        tasks = tasks[:limit]
    rows = []
    manifest = {
        "kind": "real_world_empirical",
        "model": model,
        "temperature": 0,
        "tasks_path": str(tasks_path),
        "tasks_sha256": sha256_file(tasks_path),
        "budget_tokens": budget_tokens,
        "architectures": ARCHITECTURES,
        "created_at_unix": int(time.time()),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    for task in tasks:
        docs = read_sources(task)
        for arch_key, arch_label in ARCHITECTURES.items():
            context = build_context(arch_key, task, docs, budget_tokens)
            prompt = f"""Task ID: {task.task_id}

Question:
{task.question}

Sources/context:
{context}

Return a concise answer with the key evidence facts."""
            result = call_openai_compatible(prompt, model)
            scored = score_answer(
                result["answer"], task.expected_facts, task.delayed_fact
            )
            usage = result.get("usage", {}) or {}
            token_cost = usage.get("total_tokens") or (
                count_tokens(prompt) + count_tokens(result["answer"])
            )
            row = {
                "task_id": task.task_id,
                "architecture": arch_label,
                "budget_regime": "empirical_fixed",
                "stress": "real_document",
                "horizon_steps": len(task.source_files),
                "delayed_recall_gap": max(0, len(task.source_files) - 1),
                "delayed_recall_success": scored["delayed_recall_success"],
                "success": scored["success"],
                "token_cost": token_cost,
                "retrieval_calls": 0
                if arch_key == "summarization_based_compression"
                else 1,
                "latency_ms": round(result["latency_ms"], 4),
                "retrieval_precision": "",
                "useful_memory_ratio": "",
                "redundant_context_ratio": "",
                "plan_consistency": "",
                "robustness": scored["success"],
                "cost_normalized_success": round(
                    scored["success"] / max(1, float(token_cost)), 8
                ),
            }
            rows.append(row)
            log = {
                "task": task.__dict__,
                "architecture_key": arch_key,
                "prompt": prompt,
                "answer": result["answer"],
                "usage": usage,
                "score": scored,
                "latency_ms": result["latency_ms"],
            }
            (out_dir / f"{task.task_id}_{arch_key}.json").write_text(
                json.dumps(log, indent=2), encoding="utf-8"
            )

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
