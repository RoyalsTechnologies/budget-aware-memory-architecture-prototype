import unittest

from baham.costing import count_tokens
from baham.empirical import (
    EmpiricalTask,
    build_baham_evidence_index,
    build_context,
    chunk_text,
    pack_baham_context,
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


if __name__ == "__main__":
    unittest.main()
