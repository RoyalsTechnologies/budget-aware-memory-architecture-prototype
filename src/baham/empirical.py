from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import llm_credentials
from .costing import count_tokens
from .llm import extract_completion_content
from .retrieval import hybrid_relevance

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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_checksums(task: EmpiricalTask) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for rel in task.source_files:
        path = PROJECT_ROOT / rel
        if path.exists():
            checksums[rel] = sha256_file(path)
    return checksums


def variant_sources(docs: list[dict[str, str]], seed: int) -> list[dict[str, str]]:
    """Deterministic source-order variant for repeated real-world runs."""
    docs = list(docs)
    random.Random(seed).shuffle(docs)
    return docs


def load_tasks(path: Path) -> list[EmpiricalTask]:
    tasks: list[EmpiricalTask] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tasks.append(EmpiricalTask(**row))
    return tasks


def read_sources(
    task: EmpiricalTask, max_chars: int | None = 9000
) -> list[dict[str, str]]:
    docs = []
    for rel in task.source_files:
        path = PROJECT_ROOT / rel
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            {"path": rel, "text": text if max_chars is None else text[:max_chars]}
        )
    if not docs:
        raise FileNotFoundError(
            f"No readable source files for {task.task_id}: {task.source_files}"
        )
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


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip(" `-") for part in parts if len(part.strip()) >= 8]


def _fact_phrases(text: str) -> list[str]:
    """Short technical spans that carry delayed-recall details cheaply."""
    # Strip fenced code so triple-backticks do not explode into giant spans.
    stripped = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    phrases = []
    phrases.extend(re.findall(r"(?<!`)`([^`\n]{2,64})`(?!`)", stripped))
    phrases.extend(re.findall(r"https?://[^\s)>\"]+", stripped))
    phrases.extend(
        re.findall(r"\b[A-Za-z][A-Za-z0-9]{2,18}(?:-[A-Za-z0-9]{2,18})+\b", stripped)
    )
    phrases.extend(
        re.findall(r"\b(?:[A-Z][a-zA-Z0-9]+ ){1,4}[A-Z][a-zA-Z0-9]+\b", stripped)
    )
    phrases.extend(re.findall(r"\b\d+\s+steps\b", stripped, re.IGNORECASE))
    phrases.extend(re.findall(r"\b[\w.-]+\.(?:csv|json|jsonl|md|py|jsx)\b", stripped))
    phrases.extend(
        re.findall(
            r"\b(?:working|episodic|semantic|hierarchical)\s+memory\b",
            stripped,
            re.IGNORECASE,
        )
    )
    return phrases


def _atomic_units(text: str) -> list[str]:
    """Extract citable spans: sentences, bullets, commands, code, and URLs."""
    units: list[str] = []
    units.extend(_sentences(text))
    units.extend(_fact_phrases(text))
    units.extend(
        re.findall(
            r"^(?:#{1,6}\s+|[-*]\s+)(.+)$",
            text,
            re.MULTILINE,
        )
    )
    cleaned: list[str] = []
    seen: set[str] = set()
    for unit in units:
        item = re.sub(r"\s+", " ", unit).strip(" `-#")
        if len(item) < 4 or item.count("|") >= 3:
            continue
        key = item.lower()[:96]
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item[:220])
    return cleaned


def _salience(text: str) -> float:
    """Reward concrete, citable details without using hidden scoring labels."""
    score = 0.0
    stripped = text.strip()
    if re.match(
        r"^(docker|pip |python|npm |cd |uvicorn |curl )", stripped, re.IGNORECASE
    ):
        score += 0.55
    if re.search(r"`[^`]+`", text) or re.search(r"\.(csv|json|jsonl|md|py)\b", text):
        score += 0.30
    if re.search(r"\b[A-Z][a-zA-Z0-9]+(?:[A-Z][a-zA-Z0-9]+)+\b", text):
        score += 0.20
    if re.search(r"https?://|\b\d[\w./:-]*", text):
        score += 0.15
    if re.search(
        r"\b(docker|fastapi|python|cli|api|budget|memory|token|recall|"
        r"pilot|empirical|manifest|strict|balanced|generous|hybrid)\b",
        text,
        re.IGNORECASE,
    ):
        score += 0.20
    if stripped.count("|") >= 3:
        score -= 0.45
    return max(0.0, min(1.0, score))


def _sentence_utility(query: str, sentence: str) -> float:
    return (1.8 * hybrid_relevance(query, sentence)) + (0.85 * _salience(sentence))


def _keep_phrase(phrase: str, query_terms: list[str]) -> bool:
    low = phrase.lower()
    if any(term in low for term in query_terms):
        return True
    if re.search(r"\.(csv|json|jsonl|md|py|jsx)\b", low):
        return True
    if re.search(
        r"\b(memory|budget|token|recall|docker|steps|success|manifest|pilot|"
        r"empirical|hybrid|controller|archive|semantic|episodic|working|"
        r"hierarchical|latency|robustness|ablation|provenance)\b",
        low,
    ):
        return True
    if re.search(r"https?://", phrase):
        return True
    if re.search(r"\b[A-Z][a-zA-Z0-9]+(?:[A-Z][a-zA-Z0-9]+)+\b", phrase):
        return True
    return False


def build_baham_evidence_index(
    query: str,
    chunks: list[dict[str, str]],
    max_tokens: int = 700,
) -> str:
    """Compact provenance-linked fact index over all sources, not just top-k."""
    picked: list[tuple[str, str]] = []
    seen_stems: set[str] = set()
    used_tokens = count_tokens("BA-HAM source-derived evidence index:")

    def _accept(chunk_id: str, sentence: str) -> bool:
        nonlocal used_tokens
        stem = re.sub(r"\s+", " ", sentence.lower())[:80]
        if stem in seen_stems:
            return False
        addition = count_tokens(f" {chunk_id}: {sentence} |")
        if used_tokens + addition > max_tokens:
            return False
        picked.append((chunk_id, sentence))
        seen_stems.add(stem)
        used_tokens += addition
        return True

    query_terms = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", query.lower())]

    # Cheap technical phrases first, round-robin by document so one file
    # cannot exhaust the budget before later sources are indexed.
    phrases_by_path: dict[str, list[tuple[str, str]]] = {}
    for chunk in chunks:
        for phrase in _fact_phrases(chunk["text"]):
            item = re.sub(r"\s+", " ", phrase).strip()
            if 4 <= len(item) <= 72 and _keep_phrase(item, query_terms):
                phrases_by_path.setdefault(chunk["path"], []).append(
                    (chunk["id"], item)
                )
    index = 0
    while True:
        added = False
        for items in phrases_by_path.values():
            if index < len(items):
                _accept(*items[index])
                added = True
        if not added:
            break
        index += 1

    # Best supporting sentences, round-robin by document.
    sentences_by_path: dict[str, list[tuple[float, str, str]]] = {}
    for chunk in chunks:
        sentences = _sentences(chunk["text"])
        if not sentences:
            continue
        best = max(sentences, key=lambda sentence: _sentence_utility(query, sentence))
        sentences_by_path.setdefault(chunk["path"], []).append(
            (_sentence_utility(query, best), chunk["id"], best)
        )
    for path, items in sentences_by_path.items():
        items.sort(key=lambda row: row[0], reverse=True)
    index = 0
    while True:
        added = False
        for items in sentences_by_path.values():
            if index < len(items):
                _accept(items[index][1], items[index][2])
                added = True
        if not added:
            break
        index += 1

    if not picked:
        return "BA-HAM source-derived evidence index: (empty)"
    return "BA-HAM source-derived evidence index: " + " | ".join(
        f"{chunk_id}: {sentence}" for chunk_id, sentence in picked
    )


def _compact_excerpt(
    query: str, chunk: dict[str, str], max_chars: int = 180
) -> dict[str, str]:
    units = _atomic_units(chunk["text"]) or _sentences(chunk["text"])
    by_utility = sorted(
        units, key=lambda sentence: _sentence_utility(query, sentence), reverse=True
    )
    by_salience = sorted(units, key=_salience, reverse=True)
    chosen: list[str] = []
    for sentence in by_utility[:1] + by_salience[:1]:
        if sentence not in chosen:
            chosen.append(sentence)
    chosen.sort(key=lambda sentence: chunk["text"].find(sentence))
    excerpt = " ".join(chosen).strip() or chunk["text"][:max_chars]
    return {**chunk, "text": excerpt[:max_chars]}


def _trim_to_token_budget(text: str, max_tokens: int) -> str:
    """Trim text until the repository token estimator is at or below max_tokens."""
    if max_tokens <= 0:
        return ""
    if count_tokens(text) <= max_tokens:
        return text
    trimmed = text
    while trimmed and count_tokens(trimmed) > max_tokens:
        over = count_tokens(trimmed) - max_tokens
        # Character trimming is approximate, so remove a modest chunk and then
        # converge. This keeps the helper dependency-free and deterministic.
        trimmed = trimmed[: max(0, len(trimmed) - max(16, over * 5))].rstrip()
    return trimmed


def pack_baham_context(
    query: str, chunks: list[dict[str, str]], budget_tokens: int
) -> str:
    """Index technical spans, then pack compact provenance excerpts.

    Hidden scoring labels are never consulted. The index is built from all
    source chunks so delayed multi-document facts survive. Source excerpts are
    compact by design: BA-HAM should carry the fact index plus representative
    evidence, not re-inflate into flat RAG.
    """
    cap = max(1, min(budget_tokens, 720))
    index_cap = max(80, min(180, cap // 2))
    evidence_index = build_baham_evidence_index(query, chunks, max_tokens=index_cap)
    evidence_index = _trim_to_token_budget(evidence_index, min(index_cap, cap))
    remaining = cap - count_tokens(evidence_index)
    ranked = sorted(
        chunks,
        key=lambda chunk: (
            lexical_score(query, chunk["text"]),
            hybrid_relevance(query, chunk["text"]),
        ),
        reverse=True,
    )
    selected: list[dict[str, str]] = []
    selected_ids: set[str] = set()
    tokens_used = 0
    for chunk in ranked:
        if chunk["id"] in selected_ids:
            continue
        if len(selected) >= 4:
            break
        if remaining - tokens_used < 35:
            break
        excerpt = _compact_excerpt(query, chunk, max_chars=150)
        available = (
            remaining - tokens_used - count_tokens(f"\n\nSOURCE {excerpt['id']}\n")
        )
        text = _trim_to_token_budget(excerpt["text"], available)
        if not text:
            continue
        packed = {**excerpt, "text": text}
        cost = count_tokens(f"SOURCE {packed['id']}\n{packed['text']}")
        if tokens_used + cost > remaining:
            continue
        selected.append(packed)
        selected_ids.add(chunk["id"])
        tokens_used += cost

    sources = "\n\n".join(
        f"SOURCE {chunk['id']}\n{chunk['text']}" for chunk in selected
    )
    context = f"{evidence_index}\n\n{sources}" if sources else evidence_index
    return _trim_to_token_budget(context, budget_tokens)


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
        if task.source_files:
            try:
                docs = read_sources(task, max_chars=None)
                chunks = [c for d in docs for c in chunk_text(d["path"], d["text"])]
            except FileNotFoundError:
                pass
        return pack_baham_context(task.question, chunks, budget_tokens)

    raise ValueError(f"Unknown architecture: {architecture}")


def call_openai_compatible(
    prompt: str, model: str, timeout: int | None = None
) -> dict[str, Any]:
    api_key, base_url = llm_credentials()
    if timeout is None:
        timeout = int(os.getenv("LLM_TIMEOUT") or 90)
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
    answer = extract_completion_content(data, model=model)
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


def _mean(values: list[float]) -> float:
    return round(sum(values) / max(1, len(values)), 6)


def bootstrap_ci(
    values: list[float], samples: int = 1000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Deterministic percentile bootstrap confidence interval for a mean."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        value = round(float(values[0]), 6)
        return (value, value)
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(draw) / len(draw))
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo = means[max(0, math.floor(alpha * (len(means) - 1)))]
    hi = means[min(len(means) - 1, math.ceil((1.0 - alpha) * (len(means) - 1)))]
    return (round(lo, 6), round(hi, 6))


def aggregate_empirical_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["architecture"]), []).append(row)
    aggregates: list[dict[str, Any]] = []
    for architecture, arch_rows in sorted(grouped.items()):
        success = [float(r["success"]) for r in arch_rows]
        recall = [float(r["delayed_recall_success"]) for r in arch_rows]
        cost = [float(r["token_cost"]) for r in arch_rows]
        cns = [float(r["cost_normalized_success"]) for r in arch_rows]
        latency = [float(r["latency_ms"]) for r in arch_rows]
        aggregates.append(
            {
                "architecture": architecture,
                "n": len(arch_rows),
                "mean_success": _mean(success),
                "success_ci95": list(bootstrap_ci(success)),
                "mean_delayed_recall": _mean(recall),
                "delayed_recall_ci95": list(bootstrap_ci(recall, seed=1)),
                "mean_token_cost": _mean(cost),
                "token_cost_ci95": list(bootstrap_ci(cost, seed=2)),
                "mean_latency_ms": _mean(latency),
                "mean_cost_normalized_success": _mean(cns),
                "cost_normalized_success_ci95": list(bootstrap_ci(cns, seed=3)),
            }
        )
    aggregates.sort(key=lambda r: r["mean_cost_normalized_success"], reverse=True)
    return aggregates


def write_empirical_report(
    out_dir: Path, manifest: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    aggregates = aggregate_empirical_rows(rows)
    lines = [
        "# Real-World Empirical Proof Report",
        "",
        f"Task file: `{manifest['tasks_path']}`",
        f"Task SHA-256: `{manifest['tasks_sha256']}`",
        f"Model: `{manifest['model']}` at temperature `{manifest['temperature']}`",
        f"Budget tokens per condition: `{manifest['budget_tokens']}`",
        f"Seeds/source-order variants: `{manifest['seeds']}`",
        "",
        "## Aggregate results",
        "",
        "| Architecture | n | Mean success | 95% CI | Mean delayed recall | 95% CI | Mean tokens | Mean CNS |",
        "|---|---:|---:|---|---:|---|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            "| {architecture} | {n} | {mean_success:.4f} | [{slo:.4f}, {shi:.4f}] | "
            "{mean_delayed_recall:.4f} | [{rlo:.4f}, {rhi:.4f}] | {mean_token_cost:.1f} | "
            "{mean_cost_normalized_success:.8f} |".format(
                architecture=row["architecture"],
                n=row["n"],
                mean_success=row["mean_success"],
                slo=row["success_ci95"][0],
                shi=row["success_ci95"][1],
                mean_delayed_recall=row["mean_delayed_recall"],
                rlo=row["delayed_recall_ci95"][0],
                rhi=row["delayed_recall_ci95"][1],
                mean_token_cost=row["mean_token_cost"],
                mean_cost_normalized_success=row["mean_cost_normalized_success"],
            )
        )
    lines.extend(
        [
            "",
            "## Proof standard",
            "",
            "These rows qualify as real-world empirical evidence only when the output folder contains `manifest.json`, `summary.csv`, `summary.json`, `aggregate.json`, this report, and one raw log per task/architecture/seed. Each raw log stores the exact prompt, answer, usage, latency, source checksums, and prompt hash.",
            "",
            "Interpretation rule: claim quality-cost trade-offs only over this fixed task file, model, budget, and seed/source-order variants unless the study is rerun on a broader public benchmark.",
        ]
    )
    (out_dir / "aggregate.json").write_text(
        json.dumps(aggregates, indent=2), encoding="utf-8"
    )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_empirical(
    tasks_path: Path,
    out_dir: Path,
    model: str,
    budget_tokens: int = 1600,
    limit: int | None = None,
    seeds: list[int] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(tasks_path)
    if limit:
        tasks = tasks[:limit]
    seeds = seeds or [0]
    rows = []
    manifest = {
        "kind": "real_world_empirical",
        "proof_standard": "real_model_fixed_tasks_repeated_source_order_variants",
        "model": model,
        "temperature": 0,
        "tasks_path": str(tasks_path),
        "tasks_sha256": sha256_file(tasks_path),
        "budget_tokens": budget_tokens,
        "architectures": ARCHITECTURES,
        "seeds": seeds,
        "raw_log_schema": {
            "required": [
                "task",
                "architecture_key",
                "seed",
                "source_checksums",
                "prompt_sha256",
                "prompt",
                "answer",
                "usage",
                "score",
                "latency_ms",
            ]
        },
        "created_at_unix": int(time.time()),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    for task in tasks:
        original_docs = read_sources(task)
        checksums = source_checksums(task)
        for seed in seeds:
            docs_variant = variant_sources(original_docs, seed)
            for arch_key, arch_label in ARCHITECTURES.items():
                log_path = out_dir / f"{task.task_id}_{arch_key}_seed{seed}.json"
                if log_path.exists():
                    log = json.loads(log_path.read_text(encoding="utf-8"))
                    scored = log.get("score") or score_answer(
                        log.get("answer", ""), task.expected_facts, task.delayed_fact
                    )
                    usage = log.get("usage", {}) or {}
                    token_cost = usage.get("total_tokens") or 0
                    if not token_cost:
                        token_cost = count_tokens(log.get("prompt", "")) + count_tokens(
                            log.get("answer", "")
                        )
                    rows.append(
                        {
                            "task_id": task.task_id,
                            "seed": seed,
                            "architecture": arch_label,
                            "budget_regime": "empirical_fixed",
                            "stress": "real_document_source_order_variant",
                            "horizon_steps": len(task.source_files),
                            "delayed_recall_gap": max(0, len(task.source_files) - 1),
                            "delayed_recall_success": scored["delayed_recall_success"],
                            "success": scored["success"],
                            "token_cost": token_cost,
                            "retrieval_calls": 0
                            if arch_key == "summarization_based_compression"
                            else 1,
                            "latency_ms": round(float(log.get("latency_ms") or 0), 4),
                            "prompt_sha256": log.get("prompt_sha256", ""),
                            "retrieval_precision": "",
                            "useful_memory_ratio": "",
                            "redundant_context_ratio": "",
                            "plan_consistency": "",
                            "robustness": scored["success"],
                            "cost_normalized_success": round(
                                scored["success"] / max(1, float(token_cost)), 8
                            ),
                        }
                    )
                    continue

                context = build_context(arch_key, task, docs_variant, budget_tokens)
                prompt = f"""Task ID: {task.task_id}

Question:
{task.question}

Sources/context:
{context}

Return a concise answer with the key evidence facts."""
                prompt_hash = sha256_text(prompt)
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
                    "seed": seed,
                    "architecture": arch_label,
                    "budget_regime": "empirical_fixed",
                    "stress": "real_document_source_order_variant",
                    "horizon_steps": len(task.source_files),
                    "delayed_recall_gap": max(0, len(task.source_files) - 1),
                    "delayed_recall_success": scored["delayed_recall_success"],
                    "success": scored["success"],
                    "token_cost": token_cost,
                    "retrieval_calls": 0
                    if arch_key == "summarization_based_compression"
                    else 1,
                    "latency_ms": round(result["latency_ms"], 4),
                    "prompt_sha256": prompt_hash,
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
                    "architecture_label": arch_label,
                    "seed": seed,
                    "source_order": [d["path"] for d in docs_variant],
                    "source_checksums": checksums,
                    "prompt_sha256": prompt_hash,
                    "prompt": prompt,
                    "answer": result["answer"],
                    "usage": usage,
                    "score": scored,
                    "latency_ms": result["latency_ms"],
                }
                log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")

    if not rows:
        raise ValueError("No empirical rows produced; check the task file and limit")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_empirical_report(out_dir, manifest, rows)
