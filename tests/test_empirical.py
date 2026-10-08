import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from baham.costing import count_tokens
from baham.empirical import (
    ARCHITECTURES,
    EmpiricalTask,
    aggregate_empirical_rows,
    build_baham_evidence_index,
    build_context,
    chunk_text,
    pack_baham_context,
    run_empirical,
)


class EmpiricalBahamContextTest(unittest.TestCase):
    def test_hidden_expected_facts_are_not_injected(self):
        task = EmpiricalTask(
            task_id="oracle_guard",
            source_files=[],
            question="What does the source say about the system?",
            expected_facts=["SECRET_EXPECTED_FACT_NOT_IN_SOURCE"],
            delayed_fact="SECRET_DELAYED_FACT_NOT_IN_SOURCE",
        )
        docs = [
            {
                "path": "doc.md",
                "text": "The system discusses observable source evidence only.",
            }
        ]
        context = build_context("baham", task, docs, budget_tokens=500)
        self.assertNotIn("SECRET_EXPECTED_FACT_NOT_IN_SOURCE", context)
        self.assertNotIn("SECRET_DELAYED_FACT_NOT_IN_SOURCE", context)
        self.assertIn("observable source evidence", context)

    def test_index_covers_multiple_source_documents(self):
        chunks = [
            {
                "id": "readme.md:0",
                "path": "readme.md",
                "text": "The dashboard backend is FastAPI and the frontend uses Ant Design.",
            },
            {
                "id": "docker.md:0",
                "path": "docker.md",
                "text": "Start the stack with `docker compose up --build` on port 8000.",
            },
            {
                "id": "noise.md:0",
                "path": "noise.md",
                "text": "This file talks about cafeteria lunch menus and office plants.",
            },
        ]
        index = build_baham_evidence_index(
            "What backend and frontend technologies does the dashboard use, "
            "and what command starts the Docker dashboard?",
            chunks,
        )
        self.assertIn("FastAPI", index)
        self.assertIn("docker compose up --build", index)
        self.assertIn("readme.md:0", index)
        self.assertIn("docker.md:0", index)

    def test_pack_respects_token_budget_and_covers_sources(self):
        docs = [
            {
                "path": "a.md",
                "text": "Alpha evidence: BA-HAM uses a budget-aware controller. " * 20,
            },
            {
                "path": "b.md",
                "text": "Beta evidence: delayed recall needs a semantic fact index. "
                * 20,
            },
        ]
        chunks = [c for d in docs for c in chunk_text(d["path"], d["text"])]
        context = pack_baham_context(
            "Which BA-HAM parts support delayed recall under a budget?",
            chunks,
            budget_tokens=400,
        )
        self.assertLessEqual(count_tokens(context), 400)
        self.assertIn("BA-HAM source-derived evidence index", context)
        self.assertIn("SOURCE a.md:0", context)
        self.assertIn("SOURCE b.md:0", context)

    def test_baham_stays_more_compact_than_flat_rag(self):
        task = EmpiricalTask(
            task_id="compactness",
            source_files=[],
            question="What metrics evaluate memory architecture performance?",
            expected_facts=["success"],
            delayed_fact="success",
        )
        filler = "Irrelevant office policy text about chairs and snacks. "
        docs = [
            {
                "path": "metrics.md",
                "text": "We report success, delayed recall, token cost, and robustness. "
                + (filler * 40),
            },
            {
                "path": "extra.md",
                "text": filler * 50,
            },
        ]
        baham = build_context("baham", task, docs, budget_tokens=1600)
        rag = build_context(
            "retrieval_augmented_memory", task, docs, budget_tokens=1600
        )
        self.assertIn("success", baham.lower())
        self.assertLess(count_tokens(baham), count_tokens(rag))

    def test_aggregate_empirical_rows_computes_confidence_intervals(self):
        rows = [
            {
                "architecture": "BA-HAM",
                "success": 1.0,
                "delayed_recall_success": 1.0,
                "token_cost": 100,
                "latency_ms": 10,
                "cost_normalized_success": 0.01,
            },
            {
                "architecture": "BA-HAM",
                "success": 0.5,
                "delayed_recall_success": 0.0,
                "token_cost": 200,
                "latency_ms": 20,
                "cost_normalized_success": 0.0025,
            },
        ]
        aggregate = aggregate_empirical_rows(rows)[0]
        self.assertEqual(aggregate["architecture"], "BA-HAM")
        self.assertEqual(aggregate["n"], 2)
        self.assertEqual(aggregate["mean_success"], 0.75)
        self.assertEqual(len(aggregate["success_ci95"]), 2)

    def test_run_empirical_writes_proof_artifacts_and_raw_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.md"
            source.write_text(
                "BA-HAM uses a semantic fact index for delayed recall.",
                encoding="utf-8",
            )
            tasks = root / "tasks.jsonl"
            task = {
                "task_id": "real_doc_001",
                "source_files": ["source.md"],
                "question": "What supports delayed recall?",
                "expected_facts": ["semantic fact index"],
                "delayed_fact": "semantic fact index",
            }
            tasks.write_text(json.dumps(task) + "\n", encoding="utf-8")
            out = root / "out"

            def fake_call(prompt, model):
                return {
                    "answer": "The source says BA-HAM uses a semantic fact index for delayed recall.",
                    "usage": {"total_tokens": 123},
                    "latency_ms": 4.5,
                    "raw": {},
                }

            with (
                mock.patch("baham.empirical.PROJECT_ROOT", root),
                mock.patch(
                    "baham.empirical.call_openai_compatible", side_effect=fake_call
                ),
            ):
                run_empirical(tasks, out, "mock-model", seeds=[0, 1])

            self.assertTrue((out / "manifest.json").exists())
            self.assertTrue((out / "summary.csv").exists())
            self.assertTrue((out / "aggregate.json").exists())
            self.assertTrue((out / "REPORT.md").exists())
            rows = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), len(ARCHITECTURES) * 2)
            raw_log = json.loads(
                (out / "real_doc_001_baham_seed0.json").read_text(encoding="utf-8")
            )
            self.assertIn("prompt_sha256", raw_log)
            self.assertIn("source_checksums", raw_log)


if __name__ == "__main__":
    unittest.main()
