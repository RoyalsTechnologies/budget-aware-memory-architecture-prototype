# Correctness Audit

Date: 2026-05-27

## Checks performed

- Python syntax compilation: `python3 -m py_compile src/baham/*.py`
- Unit smoke test: `PYTHONPATH=src python3 -m unittest discover -s tests -v`
- End-to-end experiment run: `PYTHONPATH=src python3 -m baham.cli run --out outputs/correctness_check_v3`
- Output integrity check: 45 rows = 3 tasks x 3 budget regimes x 5 architectures.

## Correctness issue found and fixed

The initial implementation gave BA-HAM extra query expansion keywords that baselines did not receive. That could unfairly advantage the proposed architecture. This was removed. All architectures now receive the same task-phase query.

The initial success calculation also accumulated facts across steps in a way that allowed a no-memory agent to benefit from information it should not retain. This was corrected. Final success is now computed from the final retrieved context after the run, so persistent memory architectures must actually retrieve retained evidence.

## Current behavior after correction

The prototype now behaves as a deterministic experimental simulator rather than a proof that BA-HAM always wins. Current aggregate results from `outputs/correctness_check_v3/summary.csv`:

| Architecture | Mean success | Mean cost | Mean robustness | Mean cost-normalized success |
|---|---:|---:|---:|---:|
| no_memory | 0.000 | 74.0 | 0.000 | 0.000000 |
| full_context | 0.956 | 252.0 | 0.822 | 0.003805 |
| fixed_rag | 0.956 | 237.4 | 0.867 | 0.004078 |
| summary_only | 1.000 | 213.7 | 0.867 | 0.004683 |
| baham | 0.800 | 180.9 | 0.756 | 0.004586 |

## Interpretation

The corrected prototype does not currently show BA-HAM dominating every baseline. That is acceptable and more academically honest at this stage. It shows that BA-HAM can reduce cost relative to full-context and fixed-RAG strategies, but the synthetic tasks and controller thresholds still need refinement before drawing thesis-level conclusions.

## Remaining limitations

- The task suite is small and synthetic.
- Token cost is approximated by word count, not tokenizer-accurate model tokens.
- Retrieval uses lexical overlap rather than embeddings or reranking.
- Latency is a local execution proxy, not real LLM/API latency.
- The simulated agent is deterministic and does not call an LLM.
- The BA-HAM controller is rule/utility based, not learned or optimized.

## Recommended next correctness improvements

1. Add larger task suites with hidden final requirements.
2. Add tokenizer-based cost estimation.
3. Add optional embedding retrieval while preserving deterministic fallback.
4. Add ablation modes for BA-HAM minus episodic, semantic, plan-cache, archive, and controller.
5. Add confidence intervals across repeated task variants.
