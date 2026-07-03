# Methodology Hardening Notes

This document records changes made to move the BA-HAM prototype closer to defensible academic thesis evidence.

## Core threat addressed: oracle leakage

Earlier simulator versions wrote benchmark labels into memory using strings such as `Required facts: ...`. That made semantic summaries, archive compression, and compact BA-HAM fact indexes partly depend on hidden grading labels. Strong results from those runs should therefore be treated as exploratory only.

The current implementation separates:

- **observable evidence**: text visible to the simulated agent and eligible for memory storage;
- **hidden scoring labels**: `required_facts`, `final_required`, `expected_facts`, and `delayed_fact`, used only by evaluation/scoring.

Memory now stores visible observations using `Evidence observed: ...` rather than benchmark-answer labels, and tests guard against reintroducing the old marker.

## Empirical context construction

The empirical BA-HAM proxy no longer builds its context from `expected_facts` or `delayed_fact`. It constructs a source-derived evidence index only from retrieved source chunks. This keeps answer labels out of the model prompt unless the facts actually occur in the source text.

## Statistical reporting improvements

Publication analysis now exports:

- `methods_manifest.json` with task/architecture/regime/seed metadata;
- `paired_effects.csv` with within-task, within-budget paired architecture comparisons;
- effect sizes (`cohens_dz_*`) and confidence intervals for paired deltas.

These additions are more appropriate than relying only on unpaired aggregate means because all architectures are evaluated on the same deterministic task variants.

## Remaining limitations

The artifact remains a deterministic simulation and should be described as controlled prototype evidence, not a real-world behavioral benchmark. Before thesis submission or publication, strengthen the work with:

1. larger independently authored task families;
2. bootstrap or mixed-effects analysis over task families/seeds;
3. tokenizer-aware cost estimates;
4. stronger real-model empirical runs;
5. ablations specifically designed to isolate semantic memory, plan-cache, archive, and controller contributions.
