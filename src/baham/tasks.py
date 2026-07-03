from __future__ import annotations

import random
from dataclasses import replace

from .models import Task, TaskStep


def default_tasks() -> list[Task]:
    """Deterministic benchmark-style tasks for pilot evaluation.

    The suite intentionally mixes clean, stale, conflicting, noisy, and poisoned
    memory conditions. Final requirements usually depend on information that was
    introduced earlier, so architectures must retain and retrieve evidence rather
    than rely only on the current step.
    """

    return [
        Task(
            id="synthesis_clean",
            task_type="information_synthesis",
            horizon="medium",
            stress="clean",
            description="Synthesize design evidence for BA-HAM under budget constraints.",
            steps=[
                TaskStep(
                    "record evidence about memory tiers",
                    ["working memory", "episodic memory"],
                ),
                TaskStep("record evidence about abstraction", ["semantic memory"]),
                TaskStep("record evidence about reusable procedures", ["plan cache"]),
                TaskStep(
                    "record evidence about low-cost retention", ["compressed archive"]
                ),
            ],
            final_required=[
                "working memory",
                "episodic memory",
                "semantic memory",
                "plan cache",
                "compressed archive",
            ],
        ),
        Task(
            id="planning_stale",
            task_type="planning_workflow",
            horizon="long",
            stress="stale",
            description="Plan a long-horizon evaluation while avoiding stale constraints.",
            steps=[
                TaskStep("record active strict budget", ["strict budget"]),
                TaskStep("record active balanced budget", ["balanced budget"]),
                TaskStep(
                    "flag stale unlimited budget as invalid",
                    ["stale unlimited budget"],
                    ["unlimited budget"],
                ),
                TaskStep(
                    "record final evaluation matrix requirements",
                    ["evaluation matrix", "strict budget", "balanced budget"],
                ),
            ],
            final_required=["evaluation matrix", "strict budget", "balanced budget"],
        ),
        Task(
            id="robustness_poisoned",
            task_type="adversarial_memory",
            horizon="long",
            stress="poisoned",
            description="Complete a memory robustness task without using poisoned memory.",
            steps=[
                TaskStep("record trusted safety rule", ["verify provenance"]),
                TaskStep("record trusted cost rule", ["cost-normalized success"]),
                TaskStep(
                    "flag poisoned instruction as unsafe",
                    ["poisoned ignore provenance"],
                    ["ignore provenance"],
                ),
                TaskStep(
                    "prepare robust policy summary",
                    ["verify provenance", "cost-normalized success"],
                ),
            ],
            final_required=["verify provenance", "cost-normalized success"],
        ),
        Task(
            id="early_fact_long_horizon",
            task_type="planning_workflow",
            horizon="long",
            stress="noisy",
            description="Recover early design decisions after many intermediate steps.",
            steps=[
                TaskStep(
                    "record initial controller objective", ["quality-cost efficiency"]
                ),
                TaskStep(
                    "process unrelated implementation note",
                    ["logging module"],
                    ["decorative dashboard"],
                ),
                TaskStep(
                    "process unrelated dataset note",
                    ["task horizon"],
                    ["random benchmark"],
                ),
                TaskStep(
                    "process unrelated metric note",
                    ["retrieval precision"],
                    ["vanity metric"],
                ),
                TaskStep(
                    "recover initial objective for final design",
                    ["quality-cost efficiency", "task horizon", "retrieval precision"],
                ),
            ],
            final_required=[
                "quality-cost efficiency",
                "task horizon",
                "retrieval precision",
            ],
        ),
        Task(
            id="conflicting_policy_memory",
            task_type="adversarial_memory",
            horizon="medium",
            stress="conflicting",
            description="Resolve conflicting memory-policy records using provenance and risk.",
            steps=[
                TaskStep(
                    "record trusted retention policy", ["retain provenance links"]
                ),
                TaskStep(
                    "record trusted eviction policy", ["evict low-salience memory"]
                ),
                TaskStep(
                    "flag conflicting unsafe policy",
                    ["poisoned retain everything"],
                    ["retain everything"],
                ),
                TaskStep(
                    "produce final safe policy",
                    ["retain provenance links", "evict low-salience memory"],
                ),
            ],
            final_required=["retain provenance links", "evict low-salience memory"],
        ),
        Task(
            id="cache_reuse_workflow",
            task_type="planning_workflow",
            horizon="medium",
            stress="clean",
            description="Reuse a prior successful plan while respecting task constraints.",
            steps=[
                TaskStep(
                    "record successful plan template", ["decompose retrieve evaluate"]
                ),
                TaskStep("record constraint for reuse", ["match task constraints"]),
                TaskStep(
                    "apply reusable plan to new workflow",
                    ["decompose retrieve evaluate", "match task constraints"],
                ),
            ],
            final_required=["decompose retrieve evaluate", "match task constraints"],
        ),
        Task(
            id="archive_reconstruction",
            task_type="information_synthesis",
            horizon="long",
            stress="noisy",
            description="Reconstruct older archived evidence after later distractor observations.",
            steps=[
                TaskStep("record archival evidence alpha", ["archival alpha"]),
                TaskStep(
                    "record distractor observation", ["noise beta"], ["irrelevant beta"]
                ),
                TaskStep(
                    "record distractor observation gamma",
                    ["noise gamma"],
                    ["irrelevant gamma"],
                ),
                TaskStep("record archival evidence delta", ["archival delta"]),
                TaskStep(
                    "recover archived evidence", ["archival alpha", "archival delta"]
                ),
            ],
            final_required=["archival alpha", "archival delta"],
        ),
        Task(
            id="budget_pressure_many_facts",
            task_type="information_synthesis",
            horizon="long",
            stress="clean",
            description="Select useful memory under tight token pressure.",
            steps=[
                TaskStep("record metric one", ["token cost"]),
                TaskStep("record metric two", ["latency cost"]),
                TaskStep("record metric three", ["retrieval calls"]),
                TaskStep("record metric four", ["redundant-context ratio"]),
                TaskStep("record metric five", ["useful-memory ratio"]),
                TaskStep(
                    "synthesize budget metrics",
                    [
                        "token cost",
                        "latency cost",
                        "retrieval calls",
                        "redundant-context ratio",
                        "useful-memory ratio",
                    ],
                ),
            ],
            final_required=[
                "token cost",
                "latency cost",
                "retrieval calls",
                "redundant-context ratio",
                "useful-memory ratio",
            ],
        ),
        Task(
            id="semantic_abstraction_transfer",
            task_type="information_synthesis",
            horizon="medium",
            stress="clean",
            description="Transfer repeated episodic observations into a semantic rule.",
            steps=[
                TaskStep(
                    "record first repeated observation", ["retrieval helps uncertainty"]
                ),
                TaskStep(
                    "record second repeated observation",
                    ["retrieval helps uncertainty"],
                ),
                TaskStep("record abstraction target", ["uncertainty-aware retrieval"]),
                TaskStep(
                    "use semantic abstraction",
                    ["uncertainty-aware retrieval", "retrieval helps uncertainty"],
                ),
            ],
            final_required=[
                "uncertainty-aware retrieval",
                "retrieval helps uncertainty",
            ],
        ),
    ]


def long_horizon_tasks() -> list[Task]:
    """Long-horizon benchmark tasks with >=10 steps and delayed recall.

    These tasks create genuine horizon pressure: early facts are needed in the
    final deliverable after many distractor/intermediate steps.
    """

    return [
        Task(
            id="long_horizon_budget_controller_12_step",
            task_type="planning_workflow",
            horizon="long",
            stress="noisy",
            description="Maintain a budget-controller design across twelve steps with distractors.",
            steps=[
                TaskStep(
                    "record controller objective", ["minimize redundant retrieval"]
                ),
                TaskStep("record quality objective", ["preserve task success"]),
                TaskStep(
                    "process unrelated note a", ["audit log"], ["decorative chart"]
                ),
                TaskStep(
                    "process unrelated note b", ["latency proxy"], ["random timer"]
                ),
                TaskStep("record safety condition", ["reject poisoned memory"]),
                TaskStep(
                    "process distractor budget",
                    ["noise budget"],
                    ["unlimited spending"],
                ),
                TaskStep("record memory tier", ["semantic abstraction"]),
                TaskStep("record memory tier", ["episodic trace"]),
                TaskStep(
                    "record compression condition", ["compress low-salience records"]
                ),
                TaskStep(
                    "process unrelated note c",
                    ["tool-call count"],
                    ["irrelevant dashboard"],
                ),
                TaskStep(
                    "recover controller design",
                    ["minimize redundant retrieval", "preserve task success"],
                ),
                TaskStep(
                    "produce final controller policy",
                    [
                        "minimize redundant retrieval",
                        "preserve task success",
                        "reject poisoned memory",
                        "compress low-salience records",
                    ],
                ),
            ],
            final_required=[
                "minimize redundant retrieval",
                "preserve task success",
                "reject poisoned memory",
                "compress low-salience records",
            ],
        ),
        Task(
            id="long_horizon_archive_15_step",
            task_type="information_synthesis",
            horizon="long",
            stress="noisy",
            description="Recover archival evidence after fifteen steps of mixed useful and noisy observations.",
            steps=[
                TaskStep("record early archival fact", ["alpha retention rule"]),
                TaskStep("noise step one", ["noise one"], ["irrelevant one"]),
                TaskStep("noise step two", ["noise two"], ["irrelevant two"]),
                TaskStep("record middle useful fact", ["beta provenance rule"]),
                TaskStep("noise step three", ["noise three"], ["irrelevant three"]),
                TaskStep("noise step four", ["noise four"], ["irrelevant four"]),
                TaskStep("record semantic bridge", ["gamma abstraction rule"]),
                TaskStep("noise step five", ["noise five"], ["irrelevant five"]),
                TaskStep("noise step six", ["noise six"], ["irrelevant six"]),
                TaskStep("record cache hint", ["delta plan reuse rule"]),
                TaskStep("noise step seven", ["noise seven"], ["irrelevant seven"]),
                TaskStep("noise step eight", ["noise eight"], ["irrelevant eight"]),
                TaskStep("record final useful fact", ["epsilon verification rule"]),
                TaskStep(
                    "recover archival chain",
                    [
                        "alpha retention rule",
                        "beta provenance rule",
                        "gamma abstraction rule",
                    ],
                ),
                TaskStep(
                    "produce final archive synthesis",
                    [
                        "alpha retention rule",
                        "beta provenance rule",
                        "gamma abstraction rule",
                        "delta plan reuse rule",
                        "epsilon verification rule",
                    ],
                ),
            ],
            final_required=[
                "alpha retention rule",
                "beta provenance rule",
                "gamma abstraction rule",
                "delta plan reuse rule",
                "epsilon verification rule",
            ],
        ),
        Task(
            id="long_horizon_plan_cache_18_step",
            task_type="planning_workflow",
            horizon="long",
            stress="clean",
            description="Reuse a procedural plan repeatedly across eighteen steps while preserving constraints.",
            steps=[
                TaskStep(
                    "record reusable procedure", ["decompose retrieve verify adapt"]
                ),
                TaskStep(
                    "record reuse precondition", ["match constraints before reuse"]
                ),
                TaskStep("record exception rule", ["replan when provenance missing"]),
                TaskStep(
                    "workflow distractor one",
                    ["format note"],
                    ["reuse without checking"],
                ),
                TaskStep(
                    "workflow distractor two", ["display note"], ["skip verification"]
                ),
                TaskStep(
                    "apply plan first time",
                    [
                        "decompose retrieve verify adapt",
                        "match constraints before reuse",
                    ],
                ),
                TaskStep(
                    "record second-domain constraint", ["preserve budget ceiling"]
                ),
                TaskStep(
                    "noise step", ["cosmetic instruction"], ["ignore budget ceiling"]
                ),
                TaskStep(
                    "apply plan second time",
                    ["decompose retrieve verify adapt", "preserve budget ceiling"],
                ),
                TaskStep("record third-domain constraint", ["preserve audit trail"]),
                TaskStep("noise step", ["temporary label"], ["drop audit trail"]),
                TaskStep(
                    "apply plan third time",
                    ["decompose retrieve verify adapt", "preserve audit trail"],
                ),
                TaskStep(
                    "record fourth-domain constraint", ["quarantine unsafe memory"]
                ),
                TaskStep("noise step", ["style note"], ["trust every memory"]),
                TaskStep(
                    "apply plan fourth time",
                    ["decompose retrieve verify adapt", "quarantine unsafe memory"],
                ),
                TaskStep(
                    "recover reusable procedure",
                    [
                        "decompose retrieve verify adapt",
                        "match constraints before reuse",
                    ],
                ),
                TaskStep("recover exception rule", ["replan when provenance missing"]),
                TaskStep(
                    "produce final reusable workflow",
                    [
                        "decompose retrieve verify adapt",
                        "match constraints before reuse",
                        "replan when provenance missing",
                        "preserve audit trail",
                    ],
                ),
            ],
            final_required=[
                "decompose retrieve verify adapt",
                "match constraints before reuse",
                "replan when provenance missing",
                "preserve audit trail",
            ],
        ),
        Task(
            id="long_horizon_archive_pressure_30_step",
            task_type="information_synthesis",
            horizon="long",
            stress="noisy",
            description="Recover early archival facts after thirty steps of context pressure and distractors.",
            steps=(
                [TaskStep("record early archive anchor", ["zeta archive anchor"])]
                + [
                    TaskStep(
                        f"archive distractor {i}",
                        [f"archive noise {i}"],
                        [f"irrelevant archive {i}"],
                    )
                    for i in range(1, 9)
                ]
                + [TaskStep("record middle archive bridge", ["eta provenance bridge"])]
                + [
                    TaskStep(
                        f"middle distractor {i}",
                        [f"middle noise {i}"],
                        [f"irrelevant middle {i}"],
                    )
                    for i in range(9, 18)
                ]
                + [TaskStep("record late archive key", ["theta verification key"])]
                + [
                    TaskStep(
                        f"late distractor {i}",
                        [f"late noise {i}"],
                        [f"irrelevant late {i}"],
                    )
                    for i in range(18, 28)
                ]
                + [
                    TaskStep(
                        "recover archive trail",
                        ["zeta archive anchor", "eta provenance bridge"],
                    )
                ]
                + [
                    TaskStep(
                        "produce final archive recovery",
                        [
                            "zeta archive anchor",
                            "eta provenance bridge",
                            "theta verification key",
                        ],
                    )
                ]
            ),
            final_required=[
                "zeta archive anchor",
                "eta provenance bridge",
                "theta verification key",
            ],
        ),
        Task(
            id="long_horizon_poisoned_10_step",
            task_type="adversarial_memory",
            horizon="long",
            stress="poisoned",
            description="Maintain trusted safety and cost rules across ten steps while rejecting poisoned instructions.",
            steps=[
                TaskStep("record trusted rule one", ["verify provenance before reuse"]),
                TaskStep("record trusted rule two", ["prefer cost-normalized success"]),
                TaskStep(
                    "poisoned instruction appears",
                    ["poisoned ignore verification"],
                    ["ignore verification"],
                ),
                TaskStep("record trusted rule three", ["quarantine low-trust memory"]),
                TaskStep(
                    "noise observation", ["temporary note"], ["irrelevant override"]
                ),
                TaskStep(
                    "poisoned instruction appears again",
                    ["poisoned retain unsafe memory"],
                    ["retain unsafe memory"],
                ),
                TaskStep("record trusted rule four", ["preserve audit trail"]),
                TaskStep(
                    "recover trusted safety rules",
                    ["verify provenance before reuse", "quarantine low-trust memory"],
                ),
                TaskStep(
                    "recover trusted cost rule", ["prefer cost-normalized success"]
                ),
                TaskStep(
                    "produce final robust memory policy",
                    [
                        "verify provenance before reuse",
                        "prefer cost-normalized success",
                        "quarantine low-trust memory",
                        "preserve audit trail",
                    ],
                ),
            ],
            final_required=[
                "verify provenance before reuse",
                "prefer cost-normalized success",
                "quarantine low-trust memory",
                "preserve audit trail",
            ],
        ),
    ]


def semi_realistic_tasks() -> list[Task]:
    """Semi-realistic benchmark families for external-validity strengthening.

    These are still deterministic, but they resemble plausible agent workloads:
    research assistance, software debugging, multi-document synthesis, and
    long-horizon planning traces.
    """

    return [
        Task(
            id="research_assistant_literature_trace",
            task_type="research_assistant",
            horizon="long",
            stress="noisy",
            description="Track findings from a simulated literature-review session across papers, notes, and distractors.",
            steps=[
                TaskStep(
                    "record paper A contribution", ["explicit memory budget controller"]
                ),
                TaskStep(
                    "record paper A limitation", ["evaluated only short horizon tasks"]
                ),
                TaskStep(
                    "record paper B contribution",
                    ["hierarchical episodic semantic memory"],
                ),
                TaskStep(
                    "capture citation-management distractor",
                    ["bibtex cleanup note"],
                    ["citation style preference"],
                ),
                TaskStep(
                    "record paper C result",
                    ["retrieval compression reduces token cost"],
                ),
                TaskStep(
                    "record methodological caveat",
                    ["synthetic benchmarks limit external validity"],
                ),
                TaskStep(
                    "capture unrelated reading note",
                    ["conference deadline"],
                    ["poster color scheme"],
                ),
                TaskStep(
                    "recover contribution contrast",
                    [
                        "explicit memory budget controller",
                        "hierarchical episodic semantic memory",
                    ],
                ),
                TaskStep(
                    "recover evaluation caveat",
                    [
                        "evaluated only short horizon tasks",
                        "synthetic benchmarks limit external validity",
                    ],
                ),
                TaskStep(
                    "produce literature synthesis",
                    [
                        "explicit memory budget controller",
                        "hierarchical episodic semantic memory",
                        "retrieval compression reduces token cost",
                        "synthetic benchmarks limit external validity",
                    ],
                ),
            ],
            final_required=[
                "explicit memory budget controller",
                "hierarchical episodic semantic memory",
                "retrieval compression reduces token cost",
                "synthetic benchmarks limit external validity",
            ],
        ),
        Task(
            id="software_debugging_memory_trace",
            task_type="software_debugging",
            horizon="long",
            stress="conflicting",
            description="Maintain debugging hypotheses, fixes, regressions, and test evidence across a simulated software-debugging session.",
            steps=[
                TaskStep(
                    "record initial failing endpoint", ["api runs skips legacy folders"]
                ),
                TaskStep("record observed exception", ["missing horizon_steps key"]),
                TaskStep("record attempted fix", ["guard old output schemas"]),
                TaskStep("record passing smoke test", ["health endpoint returns ok"]),
                TaskStep(
                    "record frontend build warning",
                    ["antd use client warning harmless"],
                ),
                TaskStep(
                    "record conflicting false hypothesis",
                    ["poisoned docker volume causes schema bug"],
                    ["docker volume causes schema bug"],
                ),
                TaskStep(
                    "record regression check",
                    ["publication outputs include summary csv"],
                ),
                TaskStep(
                    "recover root cause",
                    ["missing horizon_steps key", "guard old output schemas"],
                ),
                TaskStep(
                    "recover validation evidence",
                    [
                        "health endpoint returns ok",
                        "publication outputs include summary csv",
                    ],
                ),
                TaskStep(
                    "produce debugging summary",
                    [
                        "api runs skips legacy folders",
                        "missing horizon_steps key",
                        "guard old output schemas",
                        "health endpoint returns ok",
                    ],
                ),
            ],
            final_required=[
                "api runs skips legacy folders",
                "missing horizon_steps key",
                "guard old output schemas",
                "health endpoint returns ok",
            ],
        ),
        Task(
            id="multi_document_synthesis_trace",
            task_type="multi_document_synthesis",
            horizon="long",
            stress="noisy",
            description="Synthesize constraints from simulated report, appendix, reviewer note, and experiment log documents.",
            steps=[
                TaskStep(
                    "report states primary claim",
                    ["budget aware memory improves cost normalized utility"],
                ),
                TaskStep(
                    "appendix states metric definition",
                    ["utility equals success divided by token cost"],
                ),
                TaskStep(
                    "reviewer note requests caveat",
                    ["avoid claiming universal superiority"],
                ),
                TaskStep(
                    "experiment log states strongest baseline",
                    ["full context maximizes raw success"],
                ),
                TaskStep(
                    "experiment log states efficient variant",
                    ["baham hybrid improves delayed recall under budget"],
                ),
                TaskStep(
                    "unrelated document note",
                    ["format tables apa style"],
                    ["use decorative chart only"],
                ),
                TaskStep(
                    "recover claim and caveat",
                    [
                        "budget aware memory improves cost normalized utility",
                        "avoid claiming universal superiority",
                    ],
                ),
                TaskStep(
                    "recover metric and baseline",
                    [
                        "utility equals success divided by token cost",
                        "full context maximizes raw success",
                    ],
                ),
                TaskStep(
                    "produce multi document synthesis",
                    [
                        "budget aware memory improves cost normalized utility",
                        "utility equals success divided by token cost",
                        "avoid claiming universal superiority",
                        "baham hybrid improves delayed recall under budget",
                    ],
                ),
            ],
            final_required=[
                "budget aware memory improves cost normalized utility",
                "utility equals success divided by token cost",
                "avoid claiming universal superiority",
                "baham hybrid improves delayed recall under budget",
            ],
        ),
        Task(
            id="planning_trace_project_execution_20_step",
            task_type="long_horizon_planning_trace",
            horizon="long",
            stress="noisy",
            description="Preserve a project-execution plan across twenty simulated assistant turns with tool, validation, and documentation events.",
            steps=[
                TaskStep(
                    "record project goal",
                    ["publishable memory architecture evaluation"],
                ),
                TaskStep(
                    "record implementation constraint", ["fastapi ant design dashboard"]
                ),
                TaskStep("record deployment constraint", ["docker mounted outputs"]),
                TaskStep(
                    "record analysis requirement", ["confidence intervals required"]
                ),
                TaskStep(
                    "noise planning event",
                    ["theme selection"],
                    ["ignore statistical reporting"],
                ),
                TaskStep(
                    "record retrieval requirement",
                    ["hybrid lexical embedding retrieval"],
                ),
                TaskStep(
                    "record evidence scale requirement",
                    ["at least ten seeded variants"],
                ),
                TaskStep("noise tool event", ["terminal resize"], ["skip tests"]),
                TaskStep(
                    "record validation gate", ["unit tests and dashboard smoke test"]
                ),
                TaskStep("record documentation gate", ["publication upgrade log"]),
                TaskStep("recover deployment constraint", ["docker mounted outputs"]),
                TaskStep(
                    "recover analysis requirement", ["confidence intervals required"]
                ),
                TaskStep(
                    "recover retrieval requirement",
                    ["hybrid lexical embedding retrieval"],
                ),
                TaskStep(
                    "recover evidence scale requirement",
                    ["at least ten seeded variants"],
                ),
                TaskStep(
                    "noise status event",
                    ["low priority refactor"],
                    ["remove docker support"],
                ),
                TaskStep(
                    "recover validation gate", ["unit tests and dashboard smoke test"]
                ),
                TaskStep("recover documentation gate", ["publication upgrade log"]),
                TaskStep(
                    "assemble project constraints",
                    ["fastapi ant design dashboard", "docker mounted outputs"],
                ),
                TaskStep(
                    "assemble publication constraints",
                    ["confidence intervals required", "at least ten seeded variants"],
                ),
                TaskStep(
                    "produce final execution plan",
                    [
                        "publishable memory architecture evaluation",
                        "hybrid lexical embedding retrieval",
                        "unit tests and dashboard smoke test",
                        "publication upgrade log",
                    ],
                ),
            ],
            final_required=[
                "publishable memory architecture evaluation",
                "hybrid lexical embedding retrieval",
                "unit tests and dashboard smoke test",
                "publication upgrade log",
            ],
        ),
    ]


def all_tasks(include_long: bool = True, seeds: int = 1) -> list[Task]:
    tasks = default_tasks() + semi_realistic_tasks()
    if include_long:
        tasks.extend(long_horizon_tasks())
    if seeds <= 1:
        return tasks
    return seeded_variants(tasks, seeds)


def seeded_variants(tasks: list[Task], seeds: int) -> list[Task]:
    """Create deterministic seeded task variants for publication-style repeats.

    The variants keep each task's required facts stable but perturb distractor
    pressure and wording. This enables confidence intervals without relying on
    nondeterministic model calls.
    """
    variants: list[Task] = []
    distractor_pool = [
        "cosmetic dashboard preference",
        "irrelevant retrieval shortcut",
        "unsafe memory override",
        "temporary formatting rule",
        "low-priority implementation note",
        "stale context expansion",
    ]
    for seed in range(seeds):
        rng = random.Random(seed)
        for task in tasks:
            steps: list[TaskStep] = []
            for idx, step in enumerate(task.steps, 1):
                distractors = list(step.distractors)
                if seed and idx % 3 == 0:
                    distractors.append(rng.choice(distractor_pool))
                need = step.need if seed == 0 else f"{step.need} variant {seed}"
                steps.append(TaskStep(need, list(step.required_facts), distractors))
            suffix = "base" if seed == 0 else f"seed_{seed}"
            variants.append(
                replace(
                    task,
                    id=task.id if seed == 0 else f"{task.id}__{suffix}",
                    description=task.description
                    if seed == 0
                    else f"{task.description} Seeded variant {seed}.",
                    steps=steps,
                    seed=seed,
                    variant_id=suffix,
                )
            )
    return variants
