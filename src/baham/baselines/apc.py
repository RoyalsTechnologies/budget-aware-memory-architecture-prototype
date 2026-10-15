"""Agentic Plan Caching, paper-faithful (`apc_paper`).

Implements Zhang et al., "Agentic Plan Caching: Test-Time Memory for Fast and
Cost-Efficient LLM Agents" (arXiv 2506.14852v2, ``docs/AgentPlanCaching.pdf``)
under ``docs/BASELINES_PAPER_FAITHFUL_SPEC.md``.

Episode flow (Alg. 1):

1. A cheap LM extracts one intent keyword from the task (§3.1, App. B.4.3).
2. Exact-match lookup in the persistent plan cache (§3.2 "Exact Matching v.
   Fuzzy Matching"; fuzzy matching is rejected).
3. The Plan-Act loop:
   - Miss (Alg. 3, Fig. 2b): ``plan, o <- PlannerLM(q, responses)`` with the
     large LM.
   - Hit (Alg. 2, Fig. 2a): ``plan, o <- LightLM(q, template, responses)``,
     where the small LM adapts the next template item with the App. B.4.5
     prompt.
   - Either way, the planner is called again after every actor response. One
     actor step is one ``ActorLM(q, ctx, plan)`` execution. Its response is the
     action taken plus the observation received, including a harness refusal
     of a finish.
4. After a scored-successful miss only (§3.1, Alg. 3 l. 11-14), the execution
   log becomes a template in two steps (§3.1, Fig. 2c):
   - the log is the sequence of (plan message, actor response) pairs, then o;
   - a rule-based filter runs first, then the App. B.4.4 LLM filter.
   The template is stored under the keyword in an LRU cache (§4.4, Table 4)
   that persists across tasks (§1, Alg. 1 "Updated Cache C'").

Prompt provenance:

- B.4.3 keyword prompt: verbatim.
- B.4.4 filter prompt: verbatim, except the example variables "company name or
  fiscal year". These are replaced by this domain's equivalents.
- B.4.5 adaptation prompt: verbatim, except the example task type
  "data-intensive reasoning questions". It is replaced by this domain's.
- Planner prompt: written here. The paper uses the Minion protocol's prompts
  (App. B.4.1) without reproducing them. Its two modes follow the planner
  turns printed in App. D:
  - the first round decomposes the task and formulates a focused message;
  - later rounds assess what was gathered, whether it is sufficient, what is
    missing, and how to derive the answer.

Departures forced by the setting are listed in ``APCPolicy``'s docstring.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import BaselinePolicy

if TYPE_CHECKING:
    from ..agents.base import AgentStepLog, RealMemoryAgent

# §4.4, Table 4: the paper explores capacities 1, 10, 20, 50 and 100 with LRU
# eviction. 100 is the configuration behind the main FinanceBench result:
# Table 4's size-100 row ($1.86, 85.50%) is the APC result in Fig. 4 and
# Table 2. The paper also notes that capacity beyond the number of unique task
# keywords "offers minimal benefit".
DEFAULT_CAPACITY = 100

# App. B.2: "For all experiments, we set temperature to 0". This covers APC's
# own LM calls. The actor keeps the shared harness temperature.
APC_TEMPERATURE = 0.0

# App. B.4.3, verbatim.
KEYWORD_PROMPT = (
    "Can you help me summarize what is the 'task' or 'keyword' describing the "
    "higher-level goal or intent of this query? Please answer only with the "
    "task / keyword, which must be independent from problem-specific details.\n"
    "{query}"
)

# App. B.4.4, verbatim except the parenthetical example variables ("company
# name or fiscal year" -> this domain's account and market variables).
FILTER_PROMPT = (
    "You will see a filtered JSON trace that shows the complete workflow of how "
    "a planner language model solves a complex task by collaborating with an "
    "actor language model. Clean up the element of each item in the workflow, "
    "so that we can reuse this trace as a reference template (independent from "
    "problem-specific variables like account balance, currency, instrument "
    "names or indicator values) when we meet similar tasks later.\n"
    "Requirements:\n"
    '(1) the first element in each "workflow" item can only be "message", '
    '"output", or "answer",\n'
    "(2) the task and the workflow should not contain problem-specific details "
    "or numbers, and\n"
    "(3) return the result in JSON format that can be parsed by Python's "
    "json.loads().\n"
    "IMPORTANT: The workflow must maintain the sequence of "
    "message->loop(output->message/answer) to ensure proper functioning. "
    'Always start with a "message" and end with an "answer".\n'
    "JSON trace: {trace}"
)

# App. B.4.5, verbatim except the example task type ("data-intensive reasoning
# questions" -> multi-phase forex portfolio-management workflows).
ADAPT_PROMPT = (
    "You are an intelligent language model that works with another model to "
    "solve complex tasks, like multi-phase forex portfolio-management "
    "workflows.\n"
    "Please construct a follow-up action plan (in the form of a message) based "
    "on the task and the reference template.\n"
    "Reference task: {cached_task}\n"
    "Reference follow-up action plan (as a message): "
    "{next_item_in_cached_template}\n"
    "Your task is to adapt the reference follow-up message to the current "
    "context, maintaining the same inquiry structure but customizing it for "
    "the specific details of the current question and model output. Make sure "
    "the message asks for information not contained in past messages.\n"
    'Format your response as a JSON object with a "reasoning" field set to '
    '"N/A" and a "message" field containing your action plan message.\n'
    "Current task: {task}\n"
    "Past action plans (as messages): {past_messages}\n"
    "Past actor responses: {past_actor_responses}\n"
    "Current message:"
)

# Planner prompt (written here; App. B.4.1 cites the Minion prompts without
# reproducing them). Its two modes follow the planner turns printed in App. D.
# Its input is (q, responses), as in Alg. 3 l. 3 and l. 9.
PLANNER_PROMPT = (
    "You are the planner language model in a Plan-Act agent. You do not call "
    "tools. An actor language model executes each message you write: it makes "
    "one tool call (or finishes) and you receive its response, i.e. the action "
    "it took and the result it observed.\n"
    "If there are no actor responses yet: decompose the task, explain each "
    "component, and formulate a focused message asking the actor for the "
    "first piece of information.\n"
    "Otherwise assess: 1. what information we have gathered; 2. whether it is "
    "sufficient to answer the task; 3. if not sufficient, what specific "
    "information is missing, and formulate a focused message asking the actor "
    "for it; 4. if sufficient, how we would derive the answer, and give the "
    "final answer the task asks for.\n"
    "Return only a JSON object of the form "
    '{"reasoning": "<your analysis>", "decision": "request_additional_info" or '
    '"provide_final_answer", "message": "<next message to the actor>", '
    '"answer": "<final answer>"}\n'
    "Task: {task}\n"
    "Tools the actor can call:\n{tools}\n"
    "Actor responses so far (oldest first): {responses}"
)

ADDENDUM = (
    "Agentic Plan Caching: at every step a planner sends you a message under "
    "'Retrieved memory'. Execute that message with one tool call. When the "
    "message gives the planner's final output, call finish with it as "
    "final_answer."
)

RELAY_PREFIX = (
    "The planner has produced the final output. "
    "Call finish now with this as final_answer:\n"
)

WORKFLOW_KINDS = ("message", "output", "answer")
# Rule-based filter (§3.1 step 1): observation excerpt length in the trace.
_OBSERVATION_EXCERPT_CHARS = 300


def _fill(template: str, **values: str) -> str:
    """Substitute ``{name}`` placeholders (prompts contain literal JSON braces)."""
    out = template
    for name, value in values.items():
        out = out.replace("{" + name + "}", value)
    return out


def normalize_keyword(raw: str) -> str:
    """Normalise an extracted keyword: trimmed and lower-cased (spec, "Cache key").

    Only presentation is normalised: the first non-empty line, surrounding
    whitespace, wrapping quotes/markdown and a trailing full stop are removed,
    and internal whitespace is collapsed. No stemming, synonyms or similarity
    are applied, so lookup stays the exact match of §3.2.
    """
    line = next((ln for ln in str(raw).splitlines() if ln.strip()), "")
    text = " ".join(line.split()).strip().strip("\"'`*").strip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    return text.lower()


def _extract_json_object(text: str) -> Any:
    """Parse a JSON object from LM output, tolerating markdown fences or prose.

    Parsing tolerance only: the content must still be valid JSON (App. B.4.4
    requirement (3) asks for ``json.loads``-parsable output).
    """
    body = str(text).strip()
    if body.startswith("```"):
        body = re.sub(r"^```(?:json)?\s*", "", body)
        body = re.sub(r"\s*```$", "", body)
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        pass
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(body[start : end + 1])
    except json.JSONDecodeError:
        return None


def parse_template(raw: str) -> dict[str, Any] | None:
    """Validate the B.4.4 filter output as a plan template; None if invalid.

    Requires the App. B.4.4 structure: a ``workflow`` list whose items start
    with "message", "output" or "answer", beginning with a message and ending
    with an answer. A one-key ``{"message": "..."}`` item is accepted as the
    same item. No unfiltered fallback exists: an invalid filter output writes
    nothing, because caching the unfiltered trace would cache instance details
    that §3.1 says the filter removes.
    """
    obj = _extract_json_object(raw)
    if not isinstance(obj, dict):
        return None
    workflow = obj.get("workflow")
    if not isinstance(workflow, list) or not workflow:
        return None
    items: list[list[str]] = []
    for item in workflow:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            kind, text = str(item[0]).strip().lower(), item[1]
        elif isinstance(item, dict) and len(item) == 1:
            ((kind, text),) = item.items()
            kind = str(kind).strip().lower()
        else:
            return None
        if kind not in WORKFLOW_KINDS:
            return None
        if not isinstance(text, str):
            text = json.dumps(text)
        items.append([kind, text])
    if items[0][0] != "message" or items[-1][0] != "answer":
        return None
    task = obj.get("task")
    return {"task": task if isinstance(task, str) else "", "workflow": items}


def template_id(keyword: str, template: dict[str, Any]) -> str:
    """Content hash identifying a cached template (for per-episode logging)."""
    digest = hashlib.sha256(
        json.dumps([keyword, template], sort_keys=True).encode("utf-8")
    ).hexdigest()
    return digest[:12]


def _render_step_response(entries: list[AgentStepLog]) -> str:
    """One actor response: the action(s) of one step and what was observed.

    A refused finish is a response too. Its observation is the harness's
    refusal message, e.g. the horizon floor.
    """
    parts: list[str] = []
    for log in entries:
        if log.action == "blocked_finish":
            parts.append(f"finish refused -> {log.observation}")
        elif log.action == "parse_error":
            parts.append(f"invalid output -> {log.observation}")
        else:
            args = json.dumps(log.args or {}, sort_keys=True)
            parts.append(f"{log.action} {args} -> {log.observation}")
    return "\n".join(parts) if parts else "(no response)"


class PlanCache:
    """The (keyword, plan template) store C of Alg. 1, LRU-evicted (§4.4).

    Lookup is exact dictionary membership (§3.2; §4.4: "our cache uses Python's
    built-in dictionary"). Insertion order is recency order, least recently
    used first. A hit moves the entry to the most-recent end. An insertion at
    capacity evicts the least recently used entry (§4.4, Table 4: "a simple
    LRU eviction policy").

    With ``path`` set, the cache persists as JSON across tasks, which is the
    test-time memory of §1 / Alg. 1. ``load`` creates the file if it is absent.
    Each ``save`` writes a temporary file in the same directory and renames it
    over the target, so a crash cannot leave a half-written cache.
    """

    def __init__(self, path: Path | None, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("APC cache capacity must be >= 1")
        self.path = Path(path) if path is not None else None
        self.capacity = int(capacity)
        self._entries: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def load(self) -> None:
        """Read the cache file in recency order, creating it if absent."""
        if self.path is None:
            return
        if not self.path.exists():
            self._entries = OrderedDict()
            self.save()
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self._entries = OrderedDict(
            (str(entry["keyword"]), entry) for entry in data.get("entries", [])
        )

    def save(self) -> None:
        """Persist atomically (temporary file, then ``os.replace``)."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "apc_paper_plan_cache/v1",
            "eviction": "lru",
            "capacity": self.capacity,
            # Least recently used first.
            "entries": list(self._entries.values()),
        }
        fd, tmp = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=f".{self.path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def lookup(self, keyword: str) -> dict[str, Any] | None:
        """Exact-match lookup (Alg. 1 l. 2). A hit refreshes LRU recency."""
        if keyword not in self._entries:
            return None
        self._entries.move_to_end(keyword)
        return self._entries[keyword]

    def insert(self, keyword: str, entry: dict[str, Any]) -> list[str]:
        """Store a template (Alg. 3 l. 14). Returns the keywords evicted by LRU."""
        self._entries[keyword] = entry
        self._entries.move_to_end(keyword)
        evicted: list[str] = []
        while len(self._entries) > self.capacity:
            old, _ = self._entries.popitem(last=False)
            evicted.append(old)
        return evicted

    def keywords(self) -> list[str]:
        """Cached keywords, least recently used first."""
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


class APCPolicy(BaselinePolicy):
    """Agentic Plan Caching (Zhang et al. 2025), Alg. 1-3, over the shared ReAct actor.

    Models (§4.1). The paper's large planner LM (GPT-4o) is ``agent.model``.
    The small planner LM (Llama-3.1-8B) is ``small_model``. The keyword
    extraction and cache generation LM (GPT-4o-mini) is ``cache_model``, which
    defaults to ``small_model``.

    Plan-Act loop, mapped onto the shared harness:

    - One actor step is one ``ActorLM(q, ctx, plan)`` execution.
    - Its response is the action taken and the observation received. A
      harness refusal of a finish counts as a response.
    - Before each step, the planner runs on q and all responses so far:
      ``PlannerLM`` on a miss (Alg. 3 l. 3, l. 9), ``LightLM`` on a hit
      (Alg. 2 l. 2, l. 7).
    - Its output becomes that step's message to the actor.

    Departures forced by the setting (each also stated in the report):

    - *Model pair.* Only one large and one small model are available, so the
      paper's separate cheap model for keywords and filtering (GPT-4o-mini)
      coincides with the small planner (spec "Departures").
    - *Final output relayed by the actor.* In Alg. 2-3, the planner's final
      output o ends the loop directly. The shared harness ends an episode only
      when the actor emits ``finish``, and the step cap, horizon floor and
      scoring are shared. So when the planner returns o, that step's message
      tells the actor to call finish with o as ``final_answer``. If the
      harness refuses the finish, the refusal is the actor's response and the
      loop continues.
    """

    def __init__(
        self,
        cache_path: Path | None = None,
        small_model: str = "llama3.2:1b",
        capacity: int = DEFAULT_CAPACITY,
        cache_model: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the policy over the cache at ``cache_path`` (Alg. 1 input C)."""
        self.cache = PlanCache(cache_path, capacity)
        self.small_model = small_model
        self.cache_model = cache_model or small_model
        self._extra_options = dict(kwargs)
        self._started = False
        self._scored = False
        self.keyword = ""
        self.hit: bool | None = None
        self.used_template_id: str | None = None
        self.written_template_id: str | None = None
        self.write_status = "pending"
        self.evicted: list[str] = []
        self.plan_source = ""
        self.planner_model = ""
        self.planner_unparsed = 0
        self._template: dict[str, Any] | None = None
        self._template_items: list[list[str]] = []
        self._template_pos = 0
        # One entry per actor step: {"step", "kind": "message"|"final", "text"}.
        # For kind "final", text is the planner's o.
        self._rounds: list[dict[str, Any]] = []
        # Actor responses for the steps before the latest round, oldest first.
        self._responses: list[str] = []
        self._final_answer: str | None = None
        self.filter_prompt: str | None = None

    # -- hooks ---------------------------------------------------------------

    def system_prompt_addendum(self) -> str:
        """Tells the actor that each step's message comes from the planner (§2.1, Fig. 1a)."""
        return ADDENDUM

    def step_context(
        self, agent: RealMemoryAgent, step: int, logs: list[AgentStepLog]
    ) -> tuple[str, list[str]]:
        """One planner round per actor step (Alg. 2 l. 2-7; Alg. 3 l. 3-9).

        Step 1 runs Alg. 1: keyword extraction, exact lookup, then the initial
        ``plan, o``. At every later step, the responses of all earlier steps
        are rebuilt from the harness logs, and ``PlannerLM(q, responses)``
        (miss) or ``LightLM(q, template, responses)`` (hit) gives the next
        ``plan, o``.

        The result is this step's memory block. The actor's full transcript is
        unchanged (``build_messages`` is not overridden), so earlier messages
        and responses stay in its context as before.
        """
        if not self._started:
            self._begin_episode(agent)
        self._responses = self._responses_from_logs(logs)
        if self.hit:
            kind, text = self._light_lm(agent)
        else:
            kind, text = self._planner_lm(agent)
        self._rounds.append({"step": step, "kind": kind, "text": text})
        k = len(self._rounds)
        source = (
            f"small planner, cached template {self.used_template_id}"
            if self.hit
            else "large planner"
        )
        if kind == "final":
            block = f"APC planner (round {k}, {source}):\n{RELAY_PREFIX}{text}"
        else:
            block = f"APC planner message (round {k}, {source}):\n{text}"
        return block, [f"apc_round:{k}"]

    def on_finish(self, agent: RealMemoryAgent, final_answer: str) -> None:
        """Record the final output o accepted by the harness (Alg. 3 l. 11: log ∪ {o})."""
        self._final_answer = final_answer

    def on_scored(self, agent: RealMemoryAgent, success: bool) -> None:
        """Template generation and cache update, on a correct miss only (§3.1; Alg. 3 l. 12-14).

        §3.1: "In the case of a cache miss, once the agent successfully
        completes execution with correct outputs, the system generates a plan
        template". Hits (Alg. 2 returns C unchanged) and failed runs write
        nothing. Generation has two steps (§3.1, Fig. 2c): (1) a rule-based
        filter over the execution log, then (2) the App. B.4.4 LLM filter that
        removes context-specific elements such as entity names and numbers.
        """
        if self._scored or not self._started:
            return
        self._scored = True
        if self.hit:
            self.write_status = "not_written:hit"
            return
        if not success:
            self.write_status = "not_written:failed_run"
            return
        if not self.keyword:
            self.write_status = "not_written:empty_keyword"
            return
        if self._final_answer is None:
            # B.4.4: a template must "end with an answer".
            self.write_status = "not_written:no_final_answer"
            return
        trace = self._rule_based_trace(agent.goal)
        self.filter_prompt = _fill(
            FILTER_PROMPT, trace=json.dumps(trace, ensure_ascii=False)
        )
        raw = agent.aux_llm(
            [{"role": "user", "content": self.filter_prompt}],
            role="apc_filter",
            model=self.cache_model,
            temperature=APC_TEMPERATURE,
        )
        template = parse_template(raw)
        if template is None:
            self.write_status = "not_written:filter_output_invalid"
            return
        tid = template_id(self.keyword, template)
        self.cache.load()  # the file is the source of truth across instances
        self.evicted = self.cache.insert(
            self.keyword,
            {"keyword": self.keyword, "template_id": tid, "template": template},
        )
        self.cache.save()
        self.written_template_id = tid
        self.write_status = "written"

    def metadata(self) -> dict[str, Any]:
        """Per-episode APC facts: keyword, hit/miss, cache size and template ids."""
        return {
            "keyword": self.keyword,
            "hit": self.hit,
            "cache_size": len(self.cache),
            "capacity": self.cache.capacity,
            "template_id": self.used_template_id,
            "written_template_id": self.written_template_id,
            "write_status": self.write_status,
            "evicted": list(self.evicted),
            "plan_source": self.plan_source,
            "planner_rounds": len(self._rounds),
            "final_output_rounds": sum(
                1 for r in self._rounds if r["kind"] == "final"
            ),
            "planner_unparsed": self.planner_unparsed,
            "planner_model": self.planner_model,
            "small_model": self.small_model,
            "cache_model": self.cache_model,
            "cache_path": str(self.cache.path) if self.cache.path else None,
        }

    # -- Plan stage ----------------------------------------------------------

    def _begin_episode(self, agent: RealMemoryAgent) -> None:
        """Alg. 1 l. 1-2: extract the keyword and look it up by exact match."""
        self._started = True
        self.cache.load()
        self.keyword = self._extract_keyword(agent)
        entry = self.cache.lookup(self.keyword) if self.keyword else None
        if entry is not None:
            self.hit = True
            self.used_template_id = str(entry.get("template_id", ""))
            # LRU recency is cache state. Persist it so the next task sees it.
            # The template itself is never rewritten on a hit (Alg. 2).
            self.cache.save()
            self._template = entry["template"]
            # LightLM walks the template's plan items, one per round. The
            # "output" items are expected actor responses, not plans.
            self._template_items = [
                item
                for item in self._template.get("workflow", [])
                if item[0] in ("message", "answer")
            ]
            self.plan_source = "small_adapter"
            self.planner_model = self.small_model
        else:
            self.hit = False
            self.plan_source = "large_planner"
            self.planner_model = agent.model or ""

    def _extract_keyword(self, agent: RealMemoryAgent) -> str:
        """§3.1, App. B.4.3: a cost-effective LM extracts the intent keyword (Alg. 1 l. 1)."""
        raw = agent.aux_llm(
            [{"role": "user", "content": _fill(KEYWORD_PROMPT, query=agent.goal)}],
            role="apc_keyword",
            model=self.cache_model,
            temperature=APC_TEMPERATURE,
        )
        return normalize_keyword(raw)

    @staticmethod
    def _responses_from_logs(logs: list[AgentStepLog]) -> list[str]:
        """All actor responses so far, one per completed step, oldest first."""
        by_step: dict[int, list[AgentStepLog]] = {}
        for log in logs:
            by_step.setdefault(int(log.step), []).append(log)
        if not by_step:
            return []
        last = max(by_step)
        return [
            _render_step_response(by_step.get(s, [])) for s in range(1, last + 1)
        ]

    def _planner_lm(self, agent: RealMemoryAgent) -> tuple[str, str]:
        """Cache miss: ``plan, o <- PlannerLM(q, responses)`` with the large LM (Alg. 3 l. 3, l. 9).

        Returns ``("final", o)`` when the planner gives the final output, and
        ``("message", plan)`` otherwise.
        """
        prompt = _fill(
            PLANNER_PROMPT,
            task=agent.goal,
            tools=agent._tool_catalog(),
            responses=json.dumps(self._responses, ensure_ascii=False),
        )
        raw = agent.aux_llm(
            [{"role": "user", "content": prompt}],
            role="apc_planner",
            model=agent.model,
            temperature=APC_TEMPERATURE,
        )
        obj = _extract_json_object(raw)
        if isinstance(obj, dict):
            decision = str(obj.get("decision", "")).strip().lower()
            answer = str(obj.get("answer") or "").strip()
            message = str(obj.get("message") or "").strip()
            if decision == "provide_final_answer" and answer:
                return "final", answer
            if message:
                return "message", message
            if answer:
                return "final", answer
        # Unstructured planner output: pass it to the actor as the message.
        self.planner_unparsed += 1
        return "message", str(raw).strip()

    def _light_lm(self, agent: RealMemoryAgent) -> tuple[str, str]:
        """Cache hit: ``plan, o <- LightLM(q, template, responses)`` (Alg. 2 l. 2, l. 7; App. B.4.5).

        Each round adapts the next plan item of the cached template, with the
        App. B.4.5 prompt, the plans issued so far and all actor responses so
        far. When the next item is the template's ``answer``, the adapted
        result is the final output o (App. D: the last cached round derives
        the answer). After the answer item, a refused finish re-adapts that
        same item.
        """
        assert self._template is not None
        items = self._template_items or [["answer", ""]]
        kind, text = items[min(self._template_pos, len(items) - 1)]
        self._template_pos += 1
        past_messages = [
            (RELAY_PREFIX + r["text"]) if r["kind"] == "final" else r["text"]
            for r in self._rounds
        ]
        prompt = _fill(
            ADAPT_PROMPT,
            cached_task=str(self._template.get("task", "")),
            next_item_in_cached_template=text,
            task=agent.goal,
            past_messages=json.dumps(past_messages, ensure_ascii=False),
            past_actor_responses=json.dumps(self._responses, ensure_ascii=False),
        )
        raw = agent.aux_llm(
            [{"role": "user", "content": prompt}],
            role="apc_adapter",
            model=self.small_model,
            temperature=APC_TEMPERATURE,
        )
        obj = _extract_json_object(raw)
        adapted = ""
        if isinstance(obj, dict) and isinstance(obj.get("message"), str):
            adapted = obj["message"].strip()
        if not adapted:
            adapted = str(raw).strip() or text
        return ("final" if kind == "answer" else "message"), adapted

    # -- Template generation, step 1 (rule-based filter) ---------------------

    def _rule_based_trace(self, goal: str) -> dict[str, Any]:
        """§3.1 step (1): the Alg. 3 execution log, without verbose reasoning.

        The log is each round's (plan message, actor response) pair, in order,
        then o (Alg. 3 l. 8, l. 11). It is written in the JSON-trace shape B.4.4
        expects: ``task`` plus a ``workflow`` of message/output/answer items.

        Rules applied:

        - The planner's ``reasoning`` and the actor's ``thought`` never enter
          the log.
        - Each response's observation is whitespace-collapsed and cut to a
          300-character excerpt.
        - A final-output round is written as the message the actor received.
        - The accepted finish closes the log as the ``answer``. If its round
          was the planner's o, the ``answer`` is that o, and the relay
          instruction is omitted: in Alg. 3, o is appended directly, without a
          plan. The harness's final-answer salvage, which appends observed
          evidence to every finish, is therefore not part of o.
        - If the actor finished without a planner o, the accepted final answer
          stands in for o.
        """
        workflow: list[list[str]] = []
        rounds = self._rounds
        answer = self._final_answer or ""
        for idx, rnd in enumerate(rounds):
            is_last = idx == len(rounds) - 1
            message = (
                RELAY_PREFIX + rnd["text"] if rnd["kind"] == "final" else rnd["text"]
            )
            if is_last:
                if rnd["kind"] == "message":
                    workflow.append(["message", message])
                else:
                    answer = rnd["text"]
                break
            workflow.append(["message", message])
            response = self._responses[idx] if idx < len(self._responses) else ""
            excerpt = " ".join(response.split())[:_OBSERVATION_EXCERPT_CHARS]
            workflow.append(["output", excerpt or "(no response)"])
        if not workflow:
            workflow.append(["message", goal])
        workflow.append(["answer", answer])
        return {"task": goal, "workflow": workflow}
