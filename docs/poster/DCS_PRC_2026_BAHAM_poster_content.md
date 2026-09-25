# DCS PRC 2026 Poster — BA-HAM

**Filled PDF:** [`DCS_PRC_2026_BAHAM_poster.pdf`](DCS_PRC_2026_BAHAM_poster.pdf)  
**Poster PPTX:** [`DCS_PRC_2026_BAHAM_poster.pptx`](DCS_PRC_2026_BAHAM_poster.pptx)  
**Talk PPTX:** [`DCS_PRC_2026_BAHAM_talk.pptx`](DCS_PRC_2026_BAHAM_talk.pptx)

## Introduction

Long-horizon AI agents must remember facts across many steps, but adding everything into the prompt is expensive and noisy.

Existing systems either structure memory (like HiAgent) or cache plans (like APC), but they don’t treat token budget as a first-class control problem.

This thesis proposes BA-HAM: store experience in five memory tiers, and use a budget-aware controller (an interpretable utility policy, plus a learned RL policy) to decide what to put in context.

Where BA-HAM sits: it borrows the idea of tiers (MemGPT), structured reuse (HiAgent/APC), and budgeted retrieval (RAG/Generative Agents), then decides what to keep in context under a budget.

## Results source
Live forex comparison run: `outputs/playground_forex_experiment_55__{baham,fixed_rag,hiagent,agentic_plan_caching}`  
Task: Analyze the EUR/USD pair and place a trade

| Architecture | Success | Delayed recall | Tokens | CNS |
|---|---|---:|---:|---:|
| **BA-HAM** | **1.00** | **1.00** | **5,436** | **0.000184** |
| HiAgent | 1.00 | 1.00 | 7,828 | 0.000128 |
| APC | 1.00 | 1.00 | 6,306 | 0.000159 |

- BA-HAM uses **30.6%** fewer tokens than HiAgent and **13.8%** fewer than APC  
- All three match success and delayed recall at **1.00**; BA-HAM has the highest CNS  
