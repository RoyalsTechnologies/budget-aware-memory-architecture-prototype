# Store matrix by budget regime (exploratory, not registered)

Ten seeds, 180 instances per regime. Means per regime; tokens are mean tokens per episode, final pack is the scored final retrieval.

## Reported condition (labelled evidence, cued request)

| Architecture | Regime | Success | Delayed recall | Tokens | Final pack |
|---|---|---|---|---|---|
| baham_hybrid | strict | 0.9306 | 0.9625 | 114.3 | 24.3 |
| baham_hybrid | balanced | 0.9583 | 0.9792 | 124.3 | 26.9 |
| baham_hybrid | generous | 1.0000 | 1.0000 | 211.1 | 42.5 |
| fixed_rag | strict | 0.9722 | 0.9778 | 357.4 | 50.9 |
| fixed_rag | balanced | 0.9722 | 0.9889 | 529.8 | 72.0 |
| fixed_rag | generous | 1.0000 | 1.0000 | 822.7 | 110.7 |
| summary_only | strict | 0.9750 | 0.9800 | 456.2 | 52.0 |
| summary_only | balanced | 1.0000 | 1.0000 | 693.5 | 82.7 |
| summary_only | generous | 1.0000 | 1.0000 | 955.1 | 111.3 |
| full_context | strict | 1.0000 | 1.0000 | 605.5 | 69.0 |
| full_context | balanced | 1.0000 | 1.0000 | 956.1 | 111.3 |
| full_context | generous | 1.0000 | 1.0000 | 1296.8 | 153.7 |

baham_hybrid, strict minus generous over 180 instances (95% paired bootstrap): tokens -96.8 [-112.4, -82.2]; success -0.0694 [-0.0972, -0.0444].

## Held-out format H

| Architecture | Regime | Success | Delayed recall | Tokens | Final pack |
|---|---|---|---|---|---|
| baham_lf | strict | 0.9722 | 0.9856 | 27.1 | 27.1 |
| baham_lf | balanced | 0.9944 | 0.9961 | 31.7 | 31.7 |
| baham_lf | generous | 0.9972 | 0.9972 | 40.3 | 40.3 |
| fixed_rag | strict | 0.9667 | 0.9744 | 181.8 | 47.8 |
| fixed_rag | balanced | 0.9694 | 0.9856 | 249.3 | 62.8 |
| fixed_rag | generous | 1.0000 | 1.0000 | 333.3 | 85.9 |
| fixed_rag_atomic | strict | 0.8083 | 0.8998 | 127.6 | 31.9 |
| fixed_rag_atomic | balanced | 0.8889 | 0.9464 | 148.1 | 38.9 |
| fixed_rag_atomic | generous | 0.9778 | 0.9889 | 181.5 | 50.9 |

baham_lf, strict minus generous over 180 instances (95% paired bootstrap): tokens -13.1 [-14.9, -11.4]; success -0.0250 [-0.0417, -0.0111].

