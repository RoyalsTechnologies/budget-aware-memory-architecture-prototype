"""Agentic Plan Caching, paper-faithful (`apc_paper`).

Implements Zhang et al., "Agentic Plan Caching: Test-Time Memory for Fast and
Cost-Efficient LLM Agents" (arXiv 2506.14852v2, ``docs/AgentPlanCaching.pdf``)
under ``docs/BASELINES_PAPER_FAITHFUL_SPEC.md``.

Episode flow (Alg. 1):

1. A cheap LM extracts one intent keyword from the task (§3.1, App. B.4.3).
2. Exact-match lookup in the persistent plan cache (§3.2 "Exact Matching v.
   Fuzzy Matching"; fuzzy matching is rejected).
3. The Plan-Act loop runs ``while o is None``:
   - Miss (Alg. 3, Fig. 2b): ``plan, o <- PlannerLM(q, responses)``. The large
     LM plays the Minion supervisor (§4.1, App. B.4.1).
   - Hit (Alg. 2, Fig. 2a): ``plan, o <- LightLM(q, template, responses)``.
     The small LM adapts the next template item with the App. B.4.5 prompt.
   - The planner is called again after every actor response.
   - One actor step is one ``ActorLM(q, ctx, plan)`` execution. Its response
     is the action taken plus the observation received.
   - Once o is issued, no further LM call is made in the episode.
4. After a scored-successful miss whose final answer relays o (§3.1, Alg. 3
   l. 11-14), the execution log becomes a template in two steps (§3.1,
   Fig. 2c):
   - the log is the (plan message, actor response) pairs, then o;
   - a rule-based filter runs first, then the App. B.4.4 LLM filter.
   The template is stored under the keyword in an LRU cache (§4.4, Table 4)
   that persists across tasks (§1, Alg. 1 "Updated Cache C'").

Prompt provenance:

- B.4.3, B.4.4 and B.4.5 come from the paper.
  - B.4.3 is verbatim.
  - B.4.4 and B.4.5 are verbatim except one example phrase each: B.4.4's
    "company name or fiscal year" and B.4.5's "data-intensive reasoning
    questions". These are replaced by this domain's equivalents.
- The planner prompts are the Minion protocol's supervisor prompts, which the
  paper uses (App. B.4.1: "the same prompts from the Minion protocol").
  - Source: HazyResearch/minions, ``minions/prompts/minion.py`` (MIT
    licence).
  - The prompts are ``SUPERVISOR_INITIAL_PROMPT``, ``REMOTE_SYNTHESIS_COT``,
    ``REMOTE_SYNTHESIS_FINAL`` and ``SUPERVISOR_FINAL_PROMPT``.
  - They are sequenced as in ``minions/minion.py``: one supervisor chat; per
    worker response, a CoT call then a synthesis call; on the last round, the
    final prompt.
  - They are verbatim except two domain adaptations, marked ``[adapted]``.
    The worker is described as a language model that calls tools, not "a
    small language model that has read the entire content". The tool catalog
    is listed.

Departures forced by the setting are listed in ``APCPolicy``'s docstring.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import BaselinePolicy, InternalAction

if TYPE_CHECKING:
    from ..agents.base import AgentStepLog, RealMemoryAgent

# §4.4, Table 4: the paper explores capacities 1, 10, 20, 50 and 100 with LRU
# eviction. 100 is the configuration behind the main FinanceBench result:
# Table 4's size-100 row ($1.86, 85.50%) is the APC result in Fig. 4 and
# Table 2. The paper also notes that capacity beyond the number of unique task
# keywords "offers minimal benefit".
DEFAULT_CAPACITY = 100

# §4.1: "We set the maximum number of iterations to be 10" (Minion max_rounds).
DEFAULT_MAX_ROUNDS = 10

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

# Minion protocol supervisor prompts (HazyResearch/minions,
# minions/prompts/minion.py; App. B.4.1). Verbatim except the lines marked
# [adapted]. Python-format double braces are written as single braces here
# because placeholders are filled by ``_fill``.
SUPERVISOR_INITIAL_PROMPT = (
    "We need to perform the following task.\n\n"
    "### Task\n{task}\n\n"
    "### Instructions\n"
    # [adapted] original: "You will not have direct access to the context, but
    # you can chat with a small language model that has read the entire content."
    "You will not have direct access to the context, but you can chat with a "
    "language model that can call the following tools to obtain it:\n{tools}\n\n"
    "Let's use an incremental, step-by-step approach to ensure we fully "
    "decompose the task before proceeding. Please follow these steps:\n\n"
    "1. Decompose the Task:\n"
    "   Break down the overall task into its key components or sub-tasks. "
    "Identify what needs to be done and list these sub-tasks.\n\n"
    "2. Explain Each Component:\n"
    "   For each sub-task, briefly explain why it is important and what you "
    "expect it to achieve. This helps clarify the reasoning behind your "
    "breakdown.\n\n"
    "3. Formulate a Focused Message:\n"
    # [adapted] original: "...to send to the small language model."
    "   Based on your breakdown, craft a single, clear message to send to the "
    "language model. This message should represent one focused sub-task "
    "derived from your decomposition.\n\n"
    "4. Conclude with a Final Answer:  \n"
    "   After your reasoning, please provide a **concise final answer** that "
    "directly and conclusively addresses the original task. Make sure this "
    "final answer includes all the specific details requested in the task.\n\n"
    "Your output should be in the following JSON format:\n\n"
    "```json\n"
    "{\n"
    '    "reasoning": "<your detailed, step-by-step breakdown here>",\n'
    # [adapted] original: "...to the small language model>"
    '    "message": "<your final, focused message to the language model>"\n'
    "}\n"
)

SUPERVISOR_COT_PROMPT = (  # Minion REMOTE_SYNTHESIS_COT
    "\n"
    # [adapted] original: "from the small language model"
    "Here is the response from the language model:\n\n"
    "### Response\n{response}\n\n\n"
    "### Instructions\n"
    "Analyze the response and think-step-by-step to determine if you have "
    "enough information to answer the question.\n\n"
    "Think about:\n"
    "1. What information we have gathered\n"
    "2. Whether it is sufficient to answer the question\n"
    "3. If not sufficient, what specific information is missing\n"
    "4. If sufficient, how we would calculate or derive the answer\n\n"
)

SUPERVISOR_SYNTHESIS_PROMPT = (  # Minion REMOTE_SYNTHESIS_FINAL
    "Here is the detailed response from the step-by-step reasoning phase.\n\n"
    "### Detailed Response\n{response}\n\n"
    "### Instructions\n"
    "Based on the detailed reasoning above, synthesize a clear and informative "
    "final answer that directly addresses the task with all the specific "
    "details required. In your final answer, please:\n\n"
    "1. Summarize the key findings and reasoning steps.\n"
    "2. Clearly state the conclusive answer, incorporating the important "
    "details.\n"
    "3. Ensure the final answer is self-contained and actionable.\n\n"
    "If you determine that you have gathered enough information to fully "
    "answer the task, output the following JSON with your final answer:\n\n"
    "```json\n"
    "{\n"
    '    "decision": "provide_final_answer", \n'
    '    "answer": "<your detailed, conclusive final answer here>"\n'
    "}\n"
    "```\n\n"
    # [adapted] original: "request the small language model to do additional work"
    "Otherwise, if the task is not complete, request the language model to do "
    "additional work, by outputting the following:\n\n"
    "```json\n"
    "{\n"
    '    "decision": "request_additional_info",\n'
    # [adapted] original: "<your message to the small language model>"
    '    "message": "<your message to the language model>"\n'
    "}\n"
    "```\n\n"
)

SUPERVISOR_FINAL_PROMPT = (  # Minion SUPERVISOR_FINAL_PROMPT, verbatim
    "The Worker replied with:\n\n"
    "{response}\n\n"
    "This is your final round. You must provide a final answer in JSON. No "
    "further questions are allowed.\n\n"
    "Please respond in the following format:\n"
    "<briefly think about the information you have and the question you need "
    "to answer>\n"
    "```json\n"
    "{\n"
    '    "decision": "provide_final_answer",\n'
    '    "answer": "<your final answer>"\n'
    "}\n"
    "```\n"
)

ADDENDUM = (
    "Agentic Plan Caching: at every step a planner sends you a message under "
    "'Retrieved memory'. Execute that message with one tool call. Only the "
    "planner decides when the task is complete: when its message gives the "
    "final output, call finish with exactly that text as final_answer."
)

RELAY_PREFIX = (
    "The planner has produced the final output. "
    "Call finish now with exactly this as final_answer:\n"
)

PREMATURE_FINISH_ACTION = "apc_finish_refused"
PREMATURE_FINISH_OBSERVATION = (
    "Finish refused: the planner has not issued the final output yet, so the "
    "task is not complete. Execute the planner's current message instead."
)

WORKFLOW_KINDS = ("message", "output", "answer")
# Rule-based filter (§3.1 step 1): observation excerpt length in the trace.
_OBSERVATION_EXCERPT_CHARS = 300
# Observation fields whose string values name an entity (account, broker,
# instrument, currency) that a template must not carry (§3.1, B.4.4).
_ENTITY_FIELDS = {"instrument", "symbol", "currency", "id", "alias", "broker", "login", "name"}
_PAIR_RE = re.compile(r"\b([A-Z]{3})_([A-Z]{3})\b")
# An answer label echoed from the B.4.3 wording ("the 'task' or 'keyword'").
_KEYWORD_LABEL_RE = re.compile(
    r"^(?:the\s+)?(?:task\s*(?:/|or)\s*keyword|keyword\s*(?:/|or)\s*task|"
    r"keyword|task|intent)\s*(?:is)?\s*[:=]\s*",
    re.IGNORECASE,
)
_FILTER_RAW_HEAD_CHARS = 200


def _fill(template: str, **values: str) -> str:
    """Substitute ``{name}`` placeholders (prompts contain literal JSON braces)."""
    out = template
    for name, value in values.items():
        out = out.replace("{" + name + "}", value)
    return out


def _norm_text(text: str) -> str:
    return " ".join(str(text).lower().split())


def normalize_keyword(raw: str) -> str:
    """Normalise an extracted keyword: trimmed and lower-cased (spec, "Cache key").

    Only presentation is normalised. Normalisation:

    - keeps the first non-empty line;
    - removes an echoed answer label taken from the B.4.3 prompt wording
      (e.g. "task/keyword:", "keyword:", "task:");
    - removes wrapping quotes/markdown and a trailing full stop;
    - collapses internal whitespace.

    No stemming, synonyms, truncation or similarity are applied, so lookup
    stays the exact match of §3.2.
    """
    line = next((ln for ln in str(raw).splitlines() if ln.strip()), "")
    text = " ".join(line.split()).strip().strip("\"'`*").strip()
    for _ in range(2):  # a label may itself be quoted or bolded
        text = _KEYWORD_LABEL_RE.sub("", text, count=1).strip().strip("\"'`*").strip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    return text.lower()


def _extract_json_object(text: str) -> Any:
    """Parse a JSON object from LM output, tolerating markdown fences or prose.

    Parsing tolerance only: the content must still be valid JSON (App. B.4.4
    requirement (3) asks for ``json.loads``-parsable output). The Minion
    protocol parses supervisor output the same way (``_extract_json``).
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


def entity_tokens(goal: str, observations: list[str]) -> set[str]:
    """Instrument and entity tokens of the source task (B.4.4: entity names to remove).

    The tokens are:
    - currency pairs in the goal or observations, e.g. ``EUR_USD``, in their
      ``EURUSD`` and ``EUR/USD`` spellings, plus each currency code;
    - the string values of entity fields in JSON observations: instrument,
      symbol, currency, account id/alias/login/name and broker.
    """
    tokens: set[str] = set()
    texts = [goal, *observations]
    for text in texts:
        for base, quote in _PAIR_RE.findall(str(text)):
            tokens.update(
                {f"{base}_{quote}", f"{base}{quote}", f"{base}/{quote}", base, quote}
            )

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in _ENTITY_FIELDS and isinstance(value, str) and value.strip():
                    tokens.add(value.strip())
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for obs in observations:
        try:
            walk(json.loads(obs))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return {t for t in tokens if len(t) >= 2}


def template_rejection(
    template: dict[str, Any], trace: dict[str, Any], entities: set[str]
) -> str | None:
    """Why a filtered template still carries instance details, or None if clean.

    Enforces what the B.4.4 filter is for (§3.1: it "removes context-specific
    elements (e.g., entity names, numeric values)"). A template is rejected
    when it echoes the trace or the source task, when it contains any digit
    (B.4.4 requirement (2): no "numbers"), or when it contains a source entity
    token. Currency codes match as whole words, case-sensitively; other tokens
    match case-insensitively as substrings.
    """
    if template["workflow"] == trace["workflow"] or (
        _norm_text(template.get("task", "")) == _norm_text(trace["task"])
    ):
        return "echo"
    blob = template.get("task", "") + "\n" + "\n".join(t for _, t in template["workflow"])
    if re.search(r"\d", blob):
        return "digits"
    lowered = blob.lower()
    for token in sorted(entities):
        if re.fullmatch(r"[A-Z]{3}", token):
            if re.search(rf"(?<![A-Za-z]){token}(?![A-Za-z])", blob):
                return "entity"
        elif token.lower() in lowered:
            return "entity"
    return None


def _parse_decision(raw: str) -> tuple[str, str] | None:
    """Read a Minion supervisor decision: ``("final", o)``, ``("message", plan)`` or None.

    The semantics are Minion's: ``provide_final_answer`` carries the final
    answer, and ``request_additional_info`` carries the next message.
    Formatting variants are tolerated:

    - "provide final answer" spellings of the decision;
    - a final decision whose text sits under ``message``;
    - an ``answer`` key with no decision and no message.
    """
    obj = _extract_json_object(raw)
    if not isinstance(obj, dict):
        return None
    decision = re.sub(r"[\s\-]+", "_", str(obj.get("decision", "")).strip().lower())
    answer = str(obj.get("answer") or "").strip()
    message = str(obj.get("message") or "").strip()
    if decision.startswith("provide_final"):
        return ("final", answer or message) if (answer or message) else None
    if message:
        return "message", message
    if answer and not decision.startswith("request"):
        return "final", answer
    return None


def template_id(keyword: str, template: dict[str, Any]) -> str:
    """Content hash identifying a cached template (for per-episode logging)."""
    digest = hashlib.sha256(
        json.dumps([keyword, template], sort_keys=True).encode("utf-8")
    ).hexdigest()
    return digest[:12]


def _render_step_response(entries: list[AgentStepLog]) -> str:
    """One actor response: the action(s) of one step and what was observed.

    A refused finish is a response too. Its observation is the refusal
    message, from the harness or the planner gate.
    """
    parts: list[str] = []
    for log in entries:
        if log.action in ("blocked_finish", PREMATURE_FINISH_ACTION):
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
    """Agentic Plan Caching (Zhang et al. 2025), Alg. 1-3, over the shared actor.

    Models (§4.1):

    - The large planner LM (GPT-4o in the paper) is ``agent.model``.
    - The small planner LM (Llama-3.1-8B) is ``small_model``.
    - The keyword-extraction and cache-generation LM (GPT-4o-mini) is
      ``cache_model``, which defaults to ``small_model``.

    Plan-Act loop (Alg. 2-3) on the shared harness:

    - One actor step is one ``ActorLM(q, ctx, plan)``. Its response is the
      action plus the observation received.
    - Before each step, the planner is called with the responses since its
      last call.
    - The planner (Minion supervisor chat) or LightLM (B.4.5) returns either
      the next message or the final output o.
    - Only o ends the loop. A finish attempted before o is refused by
      ``on_model_output``, and that refusal is a response.
    - After o, no LM is called again. A horizon-floor refusal of the relayed
      finish is a protocol refusal, so the next step re-relays o. Only a
      substantive refusal (any other finish blocker) reopens the loop.

    Departures (each forced by the setting; also in the report):

    - *Actor model.* The actor is the shared agent model (llama3.2:3b), the
      same for every architecture, because the comparison requires an
      identical actor. The paper's actor is the small model (Llama-3.1-8B,
      §4.1).
    - *Planner models.* The large and small planners are llama3.2:3b and
      llama3.2:1b, not GPT-4o and Llama-3.1-8B. The keyword/filter model
      coincides with the small planner. The paper's GAIA setup does the same:
      GPT-4o-mini is both the small planner and the keyword/cache model
      (§4.1, §4.2).
    - *Final output relayed by the actor.* The shared harness ends an episode
      only on the actor's ``finish``. The planner's o is therefore relayed:
      the step's message tells the actor to finish with exactly o.
    - *Correctness gate.* The scored answer is the actor's own final answer.
      Caching requires it to be scored successful and to contain o
      (normalised: case and whitespace). Otherwise "successfully completes
      execution with correct outputs" (§3.1) would not be established for
      the planner's o.
    - *Cost.* Cost is reported as total tokens plus a per-role, per-model
      breakdown (``token_breakdown``), not price-weighted as in §4.1 /
      App. B.2.
    - *Planner prompts.* The planner prompts are Minion's, with two domain
      adaptations (module docstring).
    """

    def __init__(
        self,
        cache_path: Path | None = None,
        small_model: str = "llama3.2:1b",
        capacity: int = DEFAULT_CAPACITY,
        cache_model: str | None = None,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        **kwargs: Any,
    ) -> None:
        """Build the policy over the cache at ``cache_path`` (Alg. 1 input C)."""
        self.cache = PlanCache(cache_path, capacity)
        self.cache_ephemeral = cache_path is None
        if self.cache_ephemeral:
            warnings.warn(
                "APCPolicy has no cache_path: the plan cache is ephemeral (lives "
                "only in this policy instance), so nothing persists across tasks "
                "and no cache hit can occur (Alg. 1 needs a persistent C).",
                RuntimeWarning,
                stacklevel=2,
            )
        self.small_model = small_model
        self.cache_model = cache_model or small_model
        self.max_rounds = max(1, int(max_rounds))
        self._extra_options = dict(kwargs)
        self._started = False
        self._scored = False
        self.keyword = ""
        self.hit: bool | None = None
        self.used_template_id: str | None = None
        self.written_template_id: str | None = None
        self.write_status = "pending"
        self.template_rejection: str | None = None
        self.evicted: list[str] = []
        self.plan_source = ""
        self.planner_model = ""
        self.planner_unparsed = 0
        self.relay_steps = 0
        self.premature_finish_refusals = 0
        self.loop_reopened = 0
        # Minion supervisor chat (miss only): the planner's whole conversation.
        self._chat: list[dict[str, str]] = []
        self._template: dict[str, Any] | None = None
        self._template_items: list[list[str]] = []
        self._template_pos = 0
        # One entry per planner round:
        #   {"step", "kind": "message"|"final", "text", "response": str | None}
        # For kind "final", text is o. "response" is the actor response(s)
        # fed back to the planner after this round.
        self._rounds: list[dict[str, Any]] = []
        self._o: str | None = None
        self._fed_through = 0  # last step whose response reached the planner
        self._step_logs: dict[int, list[AgentStepLog]] = {}
        self._observations: list[str] = []
        self._final_answer: str | None = None
        self.filter_prompt: str | None = None
        self.filter_raw_len: int | None = None
        self.filter_raw_head: str | None = None

    # -- hooks ---------------------------------------------------------------

    def system_prompt_addendum(self) -> str:
        """Tells the actor that it executes the planner's messages (§2.1, Fig. 1a)."""
        return ADDENDUM

    def step_context(
        self, agent: RealMemoryAgent, step: int, logs: list[AgentStepLog]
    ) -> tuple[str, list[str]]:
        """One planner round per actor step while o is None (Alg. 2 l. 2-8; Alg. 3 l. 3-10).

        - Step 1 runs Alg. 1: keyword extraction, exact lookup, then the
          initial ``plan, o``.
        - Each later step first feeds the actor's response(s) since the last
          round back to the planner. ``PlannerLM`` (miss) or ``LightLM`` (hit)
          then returns the next ``plan, o``.
        - Once o is issued, the step re-relays o with no LM call. A
          substantive finish refusal is the exception (see the class
          docstring).

        The result is this step's memory block. The actor's full transcript is
        unchanged (``build_messages`` is not overridden).
        """
        if not self._started:
            self._begin_episode(agent)
        self._ingest(logs)
        pending_steps = list(range(self._fed_through + 1, step))
        if self._o is not None:
            if not self._substantive_refusal(agent, pending_steps):
                self.relay_steps += 1
                return self._relay_block(), [f"apc_relay:{len(self._rounds)}"]
            # A non-protocol blocker refused the relayed o: the loop reopens.
            self.loop_reopened += 1
            self._o = None
        response = "\n".join(
            _render_step_response(self._step_logs.get(s, [])) for s in pending_steps
        )
        if self._rounds:
            self._rounds[-1]["response"] = response
        self._fed_through = step - 1
        if self.hit:
            kind, text = self._light_lm(agent)
        else:
            kind, text = self._planner_lm(agent, response)
        self._rounds.append({"step": step, "kind": kind, "text": text, "response": None})
        k = len(self._rounds)
        if kind == "final":
            self._o = text
            return self._relay_block(), [f"apc_round:{k}"]
        source = (
            f"small planner, cached template {self.used_template_id}"
            if self.hit
            else "large planner"
        )
        return f"APC planner message (round {k}, {source}):\n{text}", [f"apc_round:{k}"]

    def on_model_output(
        self, agent: RealMemoryAgent, step: int, action_obj: dict[str, Any]
    ) -> InternalAction | None:
        """Only the planner's o ends the loop (Alg. 2 l. 4, Alg. 3 l. 5: ``while o is None``).

        A finish before the planner has issued o is refused. The refusal is
        that step's actor response, and the planner sees it next round.
        """
        if not self._started or self._o is not None:
            return None
        if str(action_obj.get("action", "")).strip().lower() != "finish":
            return None
        self.premature_finish_refusals += 1
        return InternalAction(PREMATURE_FINISH_ACTION, {}, PREMATURE_FINISH_OBSERVATION)

    def on_finish(self, agent: RealMemoryAgent, final_answer: str) -> None:
        """Record the actor's accepted final answer, which relays o (Alg. 3 l. 11)."""
        self._final_answer = final_answer

    def on_scored(self, agent: RealMemoryAgent, success: bool) -> None:
        """Template generation and cache update, on a correct miss only (§3.1; Alg. 3 l. 12-14).

        §3.1: "In the case of a cache miss, once the agent successfully
        completes execution with correct outputs, the system generates a plan
        template".

        Nothing is written for a hit (Alg. 2 returns C unchanged). Nothing is
        written when the run failed, when no o was issued, or when the scored
        final answer does not contain o.

        Generation has two steps (§3.1, Fig. 2c):

        1. a rule-based filter over the execution log;
        2. the App. B.4.4 LLM filter, which removes context-specific elements
           such as entity names and numbers.

        The filter's output is rejected if it echoes the trace, keeps a digit,
        or keeps a source entity token (``template_rejection``).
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
        if self._o is None or not self._rounds or self._rounds[-1]["kind"] != "final":
            self.write_status = "not_written:no_planner_output"
            return
        # §3.1 "correct outputs" refers to the planner's output o, so the
        # scored answer must BE o (normalised): if the actor appended or
        # changed text, a success could come from the actor's additions.
        if self._final_answer is None or _norm_text(self._o) != _norm_text(
            self._final_answer
        ):
            self.write_status = "not_written:answer_does_not_relay_o"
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
        # Log the filter's raw output shape so invalid outputs can be diagnosed.
        self.filter_raw_len = len(str(raw))
        self.filter_raw_head = str(raw)[:_FILTER_RAW_HEAD_CHARS]
        template = parse_template(raw)
        if template is None:
            self.write_status = "not_written:filter_output_invalid"
            return
        reason = template_rejection(
            template, trace, entity_tokens(agent.goal, self._observations)
        )
        if reason is not None:
            self.template_rejection = reason
            self.write_status = f"not_written:filter_{reason}"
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
        """Per-episode APC facts: keyword, hit/miss, cache size, template ids, loop counts."""
        return {
            "keyword": self.keyword,
            "hit": self.hit,
            "cache_size": len(self.cache),
            "capacity": self.cache.capacity,
            "cache_ephemeral": self.cache_ephemeral,
            "cache_path": str(self.cache.path) if self.cache.path else None,
            "template_id": self.used_template_id,
            "written_template_id": self.written_template_id,
            "write_status": self.write_status,
            "template_rejected": int(self.template_rejection is not None),
            "template_rejection": self.template_rejection,
            "filter_raw_len": self.filter_raw_len,
            "filter_raw_head": self.filter_raw_head,
            "evicted": list(self.evicted),
            "plan_source": self.plan_source,
            "planner_rounds": len(self._rounds),
            "final_output_issued": self._o is not None,
            "relay_steps": self.relay_steps,
            "premature_finish_refusals": self.premature_finish_refusals,
            "loop_reopened": self.loop_reopened,
            "planner_unparsed": self.planner_unparsed,
            "max_rounds": self.max_rounds,
            "planner_model": self.planner_model,
            "small_model": self.small_model,
            "cache_model": self.cache_model,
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

    def _ingest(self, logs: list[AgentStepLog]) -> None:
        """Index the harness logs by step (the actor's responses) and keep raw observations."""
        self._step_logs = {}
        for log in logs:
            self._step_logs.setdefault(int(log.step), []).append(log)
        self._observations = [str(log.observation or "") for log in logs]

    def _substantive_refusal(
        self, agent: RealMemoryAgent, steps: list[int]
    ) -> bool:
        """Whether a relayed finish was refused for a reason other than the horizon floor.

        The horizon floor refuses every finish at a step below
        ``min(horizon_floor, max_steps)``. It is checked first in the shared
        harness, so such a refusal is protocol only and says nothing to the
        planner. Any other ``blocked_finish`` (the required-tool or rule gate;
        both are off in strict comparison) is substantive.
        """
        floor = min(int(agent.horizon_floor), int(agent.max_steps))
        for s in steps:
            for log in self._step_logs.get(s, []):
                if log.action == "blocked_finish" and not (floor > 0 and s < floor):
                    return True
        return False

    def _relay_block(self) -> str:
        """The step's message when the planner has issued o (relay to the actor's finish)."""
        source = "small planner" if self.hit else "large planner"
        return f"APC planner ({source}, final output):\n{RELAY_PREFIX}{self._o}"

    def _call_planner(self, agent: RealMemoryAgent) -> str:
        raw = agent.aux_llm(
            list(self._chat),
            role="apc_planner",
            model=agent.model,
            temperature=APC_TEMPERATURE,
        )
        self._chat.append({"role": "assistant", "content": raw})
        return raw

    def _planner_lm(self, agent: RealMemoryAgent, response: str) -> tuple[str, str]:
        """Cache miss: ``plan, o <- PlannerLM(q, responses)``, the Minion supervisor (Alg. 3 l. 3, l. 9).

        The supervisor is one chat over the episode, so every call sees q and
        all earlier responses (``minions/minion.py``). The sequence is:

        - Initial: ``SUPERVISOR_INITIAL_PROMPT``, which returns a message.
        - Per actor response: ``REMOTE_SYNTHESIS_COT`` (App. D's four-point
          assessment), then ``REMOTE_SYNTHESIS_FINAL``, which returns a
          decision. That is two charged large-LM calls per round, as in
          Minion.
        - On the ``max_rounds``-th response (§4.1: 10):
          ``SUPERVISOR_FINAL_PROMPT``, which forces o.

        Returns ``("final", o)`` or ``("message", plan)``.
        """
        if not self._chat:
            self._chat.append(
                {
                    "role": "user",
                    "content": _fill(
                        SUPERVISOR_INITIAL_PROMPT,
                        task=agent.goal,
                        tools=agent._tool_catalog(),
                    ),
                }
            )
            raw = self._call_planner(agent)
            obj = _extract_json_object(raw)
            if isinstance(obj, dict) and str(obj.get("message") or "").strip():
                return "message", str(obj["message"]).strip()
            self.planner_unparsed += 1
            return "message", str(raw).strip()

        if len(self._rounds) >= self.max_rounds:
            self._chat.append(
                {"role": "user", "content": _fill(SUPERVISOR_FINAL_PROMPT, response=response)}
            )
            raw = self._call_planner(agent)
            obj = _extract_json_object(raw)
            answer = str(obj.get("answer") or "").strip() if isinstance(obj, dict) else ""
            if not answer:
                self.planner_unparsed += 1
                answer = str(raw).strip()
            return "final", answer

        self._chat.append(
            {"role": "user", "content": _fill(SUPERVISOR_COT_PROMPT, response=response)}
        )
        cot = self._call_planner(agent)
        self._chat.append(
            {"role": "user", "content": _fill(SUPERVISOR_SYNTHESIS_PROMPT, response=cot)}
        )
        raw = self._call_planner(agent)
        parsed = _parse_decision(raw)
        if parsed is not None:
            return parsed
        self.planner_unparsed += 1
        return "message", str(raw).strip()

    def _light_lm(self, agent: RealMemoryAgent) -> tuple[str, str]:
        """Cache hit: ``plan, o <- LightLM(q, template, responses)`` (Alg. 2 l. 2, l. 7; App. B.4.5).

        Each round adapts the next plan item of the cached template. The B.4.5
        prompt carries the plans issued so far and all actor responses so far.
        When the next item is the template's ``answer``, the adapted result is
        o (App. D: the last cached round derives the answer). If the loop
        reopens after o, the answer item is adapted again.
        """
        assert self._template is not None
        items = self._template_items or [["answer", ""]]
        kind, text = items[min(self._template_pos, len(items) - 1)]
        self._template_pos += 1
        past_messages = [
            (RELAY_PREFIX + r["text"]) if r["kind"] == "final" else r["text"]
            for r in self._rounds
        ]
        past_responses = [r["response"] for r in self._rounds if r["response"] is not None]
        prompt = _fill(
            ADAPT_PROMPT,
            cached_task=str(self._template.get("task", "")),
            next_item_in_cached_template=text,
            task=agent.goal,
            past_messages=json.dumps(past_messages, ensure_ascii=False),
            past_actor_responses=json.dumps(past_responses, ensure_ascii=False),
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
            self.planner_unparsed += 1
            adapted = str(raw).strip() or text
        return ("final" if kind == "answer" else "message"), adapted

    # -- Template generation, step 1 (rule-based filter) ---------------------

    def _rule_based_trace(self, goal: str) -> dict[str, Any]:
        """§3.1 step (1): the Alg. 3 execution log up to o, without verbose reasoning.

        The log is each planner round's (message, actor response) pair, then
        the o that ended the loop (Alg. 3 l. 8, l. 11). It is written as the
        JSON trace B.4.4 expects: ``task`` plus a ``workflow`` of
        message/output/answer items.

        Rules applied:

        - Supervisor reasoning and CoT, and the actor's ``thought``, never
          enter the log.
        - Each response is whitespace-collapsed and cut to a 300-character
          excerpt.
        - Re-relays of o after protocol refusals are not planner rounds, and
          they are not logged.
        - An o that was later reopened is logged as the message the actor
          received, followed by the refusal.
        """
        workflow: list[list[str]] = []
        for rnd in self._rounds[:-1]:
            message = (
                RELAY_PREFIX + rnd["text"] if rnd["kind"] == "final" else rnd["text"]
            )
            workflow.append(["message", message])
            excerpt = " ".join(str(rnd["response"] or "").split())
            workflow.append(
                ["output", excerpt[:_OBSERVATION_EXCERPT_CHARS] or "(no response)"]
            )
        if not workflow:
            workflow.append(["message", goal])
        workflow.append(["answer", self._rounds[-1]["text"]])
        return {"task": goal, "workflow": workflow}
