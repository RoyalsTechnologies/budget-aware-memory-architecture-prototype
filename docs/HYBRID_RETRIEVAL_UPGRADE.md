# Hybrid Retrieval Upgrade

## Purpose

This upgrade adds an optional embedding-style retrieval condition to strengthen the BA-HAM evaluation beyond purely lexical matching.

The implementation is intentionally deterministic and local so that thesis/paper results remain reproducible without external API keys or nondeterministic embedding services.

## Implementation

Added:

- `src/baham/retrieval.py`

The retrieval module provides:

- `hashed_embedding(text)` — deterministic local embedding proxy using hashed word, word-bigram, and character-trigram features;
- `embedding_similarity(query, content)` — cosine similarity over hashed embeddings;
- `hybrid_relevance(query, content)` — weighted lexical + embedding-style relevance.

The design deliberately keeps a stable interface so that a production embedding model can later replace `hashed_embedding` without changing the memory-controller code.

## New Architectures

Added two comparison architectures:

- `hybrid_rag` — fixed-k RAG using hybrid lexical/embedding-style scoring;
- `baham_hybrid` — BA-HAM controller using hybrid relevance inside its budget-aware utility function.

Existing architectures remain available:

- `no_memory`
- `full_context`
- `fixed_rag`
- `summary_only`
- `baham`
- BA-HAM ablations

## New Publication Runs

Generated:

```bash
PYTHONPATH=src python3 -m baham.cli run --seeds 2 --out outputs/publication_hybrid_long_seeded
PYTHONPATH=src python3 -m baham.cli run --ablations --seeds 2 --out outputs/publication_hybrid_ablations_seeded
```

Observed validation summary:

| Output | Rows | Architectures | Max steps | Pareto-efficient architectures |
|---|---:|---:|---:|---|
| `publication_hybrid_long_seeded` | 588 | 7 | 32 | `no_memory`, `baham_hybrid`, `baham`, `fixed_rag`, `summary_only`, `full_context` |
| `publication_hybrid_ablations_seeded` | 924 | 11 | 32 | `no_memory`, `baham_hybrid`, `baham`, `baham_no_plan_cache`, `baham_no_controller`, `summary_only`, `full_context` |

## Interpretation

The hybrid condition is now a first-class experimental comparison rather than an informal future-work note. In the current deterministic benchmark, `baham_hybrid` improves delayed recall and cost-normalized performance relative to the lexical BA-HAM variant in the smoke run, while preserving BA-HAM's budget-aware retrieval discipline.

This supports a stronger publication framing:

> BA-HAM is a budget-aware memory-control architecture that can operate over lexical, embedding, or hybrid retrieval scores. The contribution is the explicit utility- and budget-controlled memory policy, not dependence on a single retrieval backend.

## Dashboard

The Ant Design dashboard now prefers hybrid publication runs when present:

1. `publication_hybrid_ablations_seeded`
2. `publication_hybrid_long_seeded`
3. earlier seeded/non-hybrid publication runs
4. correctness runs
