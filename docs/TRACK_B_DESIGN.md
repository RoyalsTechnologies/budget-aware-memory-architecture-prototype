# Track B design: a budget-conditioned, teacher-guided, shielded context policy

Status: design (2026-10-21, branch `research/novelty`). This is the plan for development; the hypotheses in §9 are registered separately before any evaluation run. Background: `reports/Budget conditioned memory policy.md`.

## 1. Claim

A single small policy decides at each step what enters a frozen LLM agent's prompt. It chooses the system prompt form, the goal block, tool specifications, memory width and fact pinning. Three properties set it apart from prior work:

1. **One policy for every budget.** The cost preference λ is an input, so the same trained policy can run cheap or thorough at run time. BudgetMem trains one router per λ (inferred from its paper). ContextBudget conditions on a hard token ceiling, not a cost preference.
2. **Safe by construction.** A preemptive shield (invalid-action masking) makes certain omissions impossible, such as dropping the goal or missing the fact index when the report is due. Teacher initialisation buys sample efficiency and a floor; it is not the source of the guarantee.
3. **A controller over a frozen model.** Unlike MEM1, Memory-R1 or ContextBudget, the LLM is not fine-tuned. The policy is a small separate model, so it transfers across LLMs and costs little to train.

**Safe wording:** "To our knowledge, the first combination of cost-preference conditioning, teacher-guided initialisation and shielding for context composition in tool-using LLM agents." The paper also contributes a measurement: how often unshielded learned context policies drop critical context.

**Claims to avoid:**
- "First budget-aware learned memory" (ContextBudget precedes it).
- "The teacher guarantees safety" (the shield does).
- "No-worse-than-teacher" (no such guarantee is proved).

## 2. Why the current learned controller collapsed

- **The store simulator scores only the final pack.** Mid-horizon retrieval costs tokens and never helps, so "always retrieve the minimum" is optimal.
- **The live forex tasks have near-constant needs.** The optimal context is almost the same at every step, so a fixed rule captures about 95% of the saving (impact analysis, 2026-10-20).

A learned policy can only beat rules where needs vary from step to step and where a missing block has a cost. The environment in §3 is built for that.

## 3. Environment: the context-sufficiency simulator

Each episode is a sequence of steps. Every step has a **need set**: the blocks the agent needs at that step to act correctly. Each step, the policy composes the prompt from blocks with known token costs. If a needed block is absent, a **failure event** occurs with a fixed probability; seeded and deterministic per (task, seed, step).

| Block | Options | Token cost (from the live profile) | Typical needs |
|---|---|---|---|
| System prompt | full / compact | 618 / 481 | Full needed after an unparseable reply |
| Goal block | full / card / min | 567 / 230 / 137 | Card or full needed when a tool's specification is needed and not otherwise present |
| Tool specification *t* | in / out | ~43 each | Needed the first time tool *t* is used in a phase, and after an error |
| Memory width *k* | 0–3 items | ~10–20 per item | Needed at a probe step that asks about an earlier fact |
| Fact index | pinned / not | ~40–80 | Needed at the report and at probes |
| Action ledger | in / out | ~60 | Lowers the chance of repeated calls |

**Failure events:**
- A missing tool specification gives a malformed call: one retry step and its tokens.
- A missing fact at a probe makes the probe fail.
- A missing rule at a decision step makes the decision wrong.
- A missing fact index at the report makes the report incomplete.

Episode success means every probe and decision is correct and the report is complete.

**Task families.** These vary the needs so that decisions matter:

| Family | Varies | Role |
|---|---|---|
| A. Recall-heavy | Frequent mid-horizon probes of earlier facts | Train and development |
| B. Tool-diverse | New tools appear across phases | Train and development |
| C. Rule-update | Rules are superseded mid-episode; the stale value must not be reported | Train and development |
| D. Uniform | Constant needs, like the forex suite | Train and development; checks the policy does not over-spend when rules suffice |
| E. Mixed | New mixtures and parameters | **Held out**; touched only in the registered evaluation |

**Calibration and honesty:**
- Block costs come from the measured live profile. Failure probabilities are set *a priori* and recorded; they are not fitted to make the policy win.
- The simulator is written by the author, which is the threat the thesis already documents. Mitigations:
  - freeze the simulator (code hash) before policy training;
  - hold out family E;
  - include family D, where a learned policy should *not* win;
  - confirm in the live agent (§8).

## 4. Policy

- **Model.** A factored linear-softmax policy with one head per decision: system, goal, memory width, fact pin, ledger and tool specification. The joint log-probability is the sum over heads.
- **Inputs.** State features *s* (step progress, report window, steps since last probe, phase change, last-step error, tools not yet specified, fact-index size, budget-regime features), the cost preference λ normalised to [0, 1], and interaction terms λ·*s*. A linear model needs these interactions to change its behaviour with λ.
- **Code reuse.** `rl/policy.py` (`LinearSoftmaxPolicy`) and `context_control.py`, generalised to factored heads.

## 5. Shield (hard constraints, preemptive)

Masked per head before sampling, so the executed action is the sampled action:

1. The goal text is always present.
2. Step 1 gets the full prompt.
3. After an unparseable reply, the full system prompt.
4. After a tool error, that tool's specification is in.
5. From the step before the report is due, the fact index is pinned and memory width is at least 1.
6. Optionally, a hard per-step ceiling *B*. Combinations over *B* are repaired in a fixed order: memory width, then ledger, then goal→min. Because the repair is post-posed, REINFORCE scores the *sampled* action with the repair treated as part of the environment.

The teacher fallback fires only on runtime failures, such as a policy exception or a non-finite output, and is logged. It is never mixed into the gradient as if the policy had sampled it.

## 6. Teacher

The utility teacher picks, per block, the option maximising value(option | state) − λ·cost. Values come from a fixed table plus state rules, recorded in code. It is cost-aware by construction, so beating it at every λ is a meaningful test.

## 7. Training

1. **Behaviour cloning** on teacher actions, with λ ~ U[0, λmax] per episode, on families A–D.
2. **REINFORCE** with reward R = success score − λ·tokens / T₀. λ is sampled uniformly per episode; there is no curriculum, so one policy covers the whole range. A baseline is subtracted per λ bin, with an entropy bonus. The shield is applied preemptively.

**Comparison arms** (same budget of episodes):

| Arm | Purpose |
|---|---|
| Teacher only, λ sweep | Does learning add anything? |
| BC only | Does RL add anything beyond imitation? |
| RL + shield from scratch (no teacher init) | What the teacher adds: sample efficiency and stability |
| RL without shield | Critical-drop rate; is the shield costly in reward? |
| Specialists: one policy per λ (5 values) | Does one conditioned policy match per-λ training (BudgetMem-style)? |
| Fixed rules: v2 BA-HAM; task-card rule | Practical baselines |

Out of scope, cited and explained: ContextBudget, MEM1 and Memory-R1 reimplementations. They fine-tune the agent LLM itself; this work controls a frozen LLM's prompt.

## 8. Live confirmation

- **Integration.** Wire the policy into the forex agent through the context controller (`context_control.py`), behind a switch. The registered v2 BA-HAM must stay reproducible.
- **Development** on the six development tasks only.
- **One registered run on T1–T18** at three settings (cheap, medium, thorough λ) against v2 BA-HAM and the fixed task-card rule, reporting tokens, success, recall, shield interventions and fallback rate. Expected live headroom is small because forex needs are uniform. The live run therefore tests that the policy transfers, orders cost by λ, and keeps success, rather than expecting large gains.

## 9. Hypotheses (to be registered before evaluation)

Simulator, held-out family E, paired over tasks and seeds:

- **T1 (one policy suffices).** The area under the success–cost curve of the conditioned policy is non-inferior to the per-λ specialists (margin to be fixed at registration).
- **T2 (learning helps).** The conditioned policy's area exceeds the teacher's.
- **T3 (shield).** Shielded policies have zero critical drops by construction. Unshielded RL has a critical-drop rate above zero, measured and reported, and the shielded policy's area is non-inferior to the unshielded one.
- **T4 (teacher helps learning).** Teacher-initialised RL reaches 95% of its final return in fewer episodes than RL + shield from scratch.

Live, on T1–T18:

- **L1.** Tokens decrease monotonically from thorough to cheap.
- **L2.** At the thorough setting, success is non-inferior to v2 BA-HAM (margin 0.10).
- **L3.** At every setting, zero shield violations.

## 10. Metrics

- Per λ: success, delayed recall and tokens.
- The curve over an 11-point λ grid: area and hypervolume against a fixed reference point.
- Critical-drop rate, shield interventions, fallback rate, budget compliance when *B* is set, and sample efficiency.

## 11. Pitfalls and how the design handles them

| Pitfall | Handling |
|---|---|
| Crediting the guarantee to the teacher | The guarantee is attributed to the shield; the RL + shield arm isolates the teacher's contribution |
| Biased REINFORCE after overrides | Preemptive masks, so the executed action is the sampled one; post-posed repairs are treated as environment; fallback is never in the gradient |
| Fallback redundant under preemptive masks | Fallback covers runtime failures only, and is reported |
| A simulator that flatters the method | Frozen before training, held-out family, uniform family D, live confirmation |
| A linear policy that cannot use λ | λ·*s* interaction features; checked by the λ-ordering of tokens |
| Drift from teacher states after RL | Entropy bonus; evaluate on held-out family E |
| Penalising what should be masked | Critical omissions are masked, not penalised |

## 12. Milestones

| # | Work | Time | Cost |
|---|---|---|---|
| M1 | Context-sufficiency simulator and tests; freeze | 2–3 days | none |
| M2 | Factored policy, shield and teacher; BC | 2 days | none |
| M3 | REINFORCE and all comparison arms; development on A–D | 3–5 days | none |
| M4 | Register T1–T4; evaluate on E | 1–2 days | none |
| M5 | Live wiring and development check | 2–3 days | ~$2 |
| M6 | Register L1–L3; live run | 1 day | ~$15–30 |
| M7 | Write-up | 1–2 weeks | none |

## 13. Development rules

- Train and develop on simulator families A–D and the six development tasks only.
- Family E and T1–T18 stay held out until their registered runs.
- No setting is changed after registration without a logged deviation.
