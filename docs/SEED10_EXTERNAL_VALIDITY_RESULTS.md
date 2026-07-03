# Seed-10 External Validity Results

Generated from `outputs/publication_hybrid_external_ablations_seed10`.

Benchmark scope: 10 deterministic seeds, 180 seeded task instances, 11 architectures, 5,940 architecture/regime/task rows, max horizon 32 steps.

| Rank | Architecture | Mean success | Mean delayed recall | Mean cost | Mean cost-normalized success |
|---:|---|---:|---:|---:|---:|
| 1 | `baham_hybrid` | 0.8175 | 0.9648 | 742.5 | 0.00197291 |
| 2 | `baham_no_plan_cache` | 0.8430 | 0.8722 | 815.7 | 0.00195758 |
| 3 | `baham` | 0.8198 | 0.8556 | 798.4 | 0.00191047 |
| 4 | `baham_no_archive` | 0.8013 | 0.8944 | 812.2 | 0.00189002 |
| 5 | `baham_no_semantic` | 0.7821 | 0.8333 | 816.5 | 0.00179022 |
| 6 | `summary_only` | 0.9900 | 0.9815 | 1038.2 | 0.00177872 |
| 7 | `baham_no_controller` | 0.9783 | 0.9963 | 985.2 | 0.00167675 |
| 8 | `fixed_rag` | 0.9569 | 0.9852 | 1014.9 | 0.00162253 |
| 9 | `hybrid_rag` | 0.9078 | 0.9315 | 1020.7 | 0.00154655 |
| 10 | `full_context` | 0.9926 | 0.9815 | 1286.2 | 0.00143911 |
| 11 | `no_memory` | 0.0000 | 0.0000 | 261.8 | 0.00000000 |

## Interpretation

`baham_hybrid` is the strongest full BA-HAM variant by cost-normalized success in this run. Full-context and summary-only retain higher raw success, but at substantially higher token cost. The results support a qualified systems claim: budget-aware memory control improves quality-cost trade-offs, not universal raw-success dominance.
