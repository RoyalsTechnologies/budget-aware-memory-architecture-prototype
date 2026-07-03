# Research Alignment

Thesis topic: **Budget-Aware Memory Architectures for Long-Horizon Agentic Systems**.

Prototype artifact: **BA-HAM**, Budget-Aware Hierarchical Agent Memory.

BA-HAM is not a replacement for the thesis title. It is the named architecture being designed and evaluated within the thesis.

## Chapter Four alignment

- Section 4.3: prototype system architecture → `src/baham/agent.py`, `src/baham/memory.py`
- Section 4.4: memory tiers → `Tier` enum and `MemoryStore`
- Section 4.5: budget controller → `MemoryStore.retrieve_baham`
- Section 4.6: budget regimes → `src/baham/budgets.py`
- Section 4.7: baselines → `Architecture` enum and retrieval/write branches
- Section 4.8: task suite → `src/baham/tasks.py`
- Section 4.10: logs → JSONL files in output directory
- Section 4.11: metrics → `RunResult` fields
