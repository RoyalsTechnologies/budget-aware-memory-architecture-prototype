# Public-benchmark cell: SWE-bench Lite

**Why.** Every live result in this thesis comes from a bespoke task suite. One
cell on a public benchmark anchors the comparison in an ecosystem reviewers
recognise and removes the "bespoke tasks only" objection. Even a weak result is
informative, provided it is reported on a subset fixed in advance.

**What.** The same coding-agent loop and the same four memory backends
(BA-HAM, Budgeted Retrieval, HiAgent, APC) run on a deterministic random subset
of SWE-bench Lite. `baham swebench-predict` writes predictions in the official
format, and the official SWE-bench harness scores them. This repository does not
compute its own pass rate.

## Pre-specified subset (fixed before running)

- Dataset: `princeton-nlp/SWE-bench_Lite`, split `test` (300 instances).
- Subset: `--sample 20 --sample-seed 0`. The selected instance ids are written
  to `instances_selected.txt` and must not be changed after the first run.
- Step cap: `--max-steps 60`; temperature and other constants come from `.env`
  exactly as in the pre-registered forex run.
- Primary metric: % resolved (official harness). Secondary: tokens per instance
  (`runs.jsonl`).

## Steps

1. Export the dataset to JSONL (a few MB, from Hugging Face):

   ```bash
   pip install datasets
   python -c "from datasets import load_dataset; load_dataset('princeton-nlp/SWE-bench_Lite', split='test').to_json('data/benchmarks/swe_bench_lite.jsonl')"
   ```

2. Generate predictions (clones each repository at its `base_commit`; needs
   network and disk space; resumable):

   ```bash
   PYTHONPATH=src python3 -m baham.cli swebench-predict \
     --instances data/benchmarks/swe_bench_lite.jsonl \
     --out outputs/swebench_lite --sample 20 --sample-seed 0 --max-steps 60
   ```

3. Score with the official harness (requires Docker). The exact commands are
   written to `outputs/swebench_lite/EVALUATE.md`.

## Expectations and honest scope

- **Use a capable model for this cell.** Small local models (1.5B to 7B)
  resolve few SWE-bench Lite instances. If every architecture resolves 0/20,
  the cell cannot rank memory architectures; report it as such and do not
  over-read the token column.
- n = 20 gives wide intervals. Report resolved counts with exact binomial
  (Clopper-Pearson) intervals. Treat a difference of one or two instances as
  noise.
- A comparison on a public benchmark measures transfer of the memory
  controllers. It is not a claim of state-of-the-art SWE-bench performance.
