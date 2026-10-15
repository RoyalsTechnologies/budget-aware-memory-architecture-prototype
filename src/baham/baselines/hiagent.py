"""Paper-faithful HiAgent (Hu et al., arXiv 2408.09559): ``hiagent_paper``.

Binding specification: ``docs/BASELINES_PAPER_FAITHFUL_SPEC.md`` (HiAgent).
Every mechanism below cites the passage it implements; every departure from
the paper is listed under "Departures" with the reason the setting forces it.

Mechanisms (paper passage -> code):

- Subgoal before action (§3.1 step 1, §3.2; App. B.2 protocol: "Subgoal:
  subgoal Action: action" only when starting a subgoal, "Action: action"
  while working on it) -> ``system_prompt_addendum`` and ``on_model_output``.
  A non-empty JSON ``subgoal`` field is emitted only when a new subgoal starts;
  its presence is the boundary (the current subgoal is complete) and its
  absence means "continue the current subgoal". Strings are never compared.
- Working memory m_t = (g_0, s_0, ..., g_{n-1}, s_{n-1}, g_n, a_n0, o_n1, ...)
  (§3.1 step 3, §3.2) -> ``build_messages`` / ``_working_memory``. Completed
  subgoals' action-observation pairs are "obscured" and replaced by s_i; only
  the current subgoal keeps its pairs. No other transcript reaches the LLM.
- Observation summarisation s_i = S(g_i, o_0, a_0, ..., o_t) by an LLM that
  also assesses whether g_i was achieved (§3.3, prompt quoted verbatim) ->
  ``_summarise``: one charged ``agent.aux_llm`` call per completed subgoal,
  role ``hiagent_summarizer``, same model and same temperature as the policy
  (§4.1: one LLM, one temperature, serves as policy and summariser).
- Trajectory retrieval (§3.1 step 4 m'_t, §3.4; App. B.2 ``retrieve(subgoal_id)``)
  -> ``on_model_output`` handles the model's ``retrieve`` action as an
  ``InternalAction``; subgoal q's raw pairs replace s_q at position q in m_t.

Departures (each forced by the setting):

1. JSON carrier for the B.2 protocol. The shared harness parses one JSON
   object per step, so "Subgoal: g" becomes a ``subgoal`` field written only on
   the turn that starts g, and a bare "Action: a" turn is a JSON turn without
   that field. The semantics are B.2's, literally: presence of the field is the
   boundary, so re-stating the same (or a paraphrased) subgoal opens a new
   subgoal. B.2's "You cannot output two subgoals consecutively" holds
   structurally: every JSON turn carries exactly one action. The addendum gives
   a placeholder format example of the two turn types (not a task
   demonstration). The shared JSON protocol also has a ``thought`` field that
   B.2 lacks; it is never stored in m_t. If the harness's relaxed parser has to
   salvage malformed JSON, a ``subgoal`` field may be lost and the turn then
   counts as a continuation.
2. No in-context task demonstration (harness-wide). App. B.2 includes one
   worked tyreworld episode (§4.1: "one in-context example for each task").
   The shared harness gives no architecture a task demonstration, so HiAgent
   gets none either. The §3.3 summariser prompt's ``{example}`` slot is left
   empty because the paper does not publish its content.
3. Lifetime of a retrieved trajectory. Placement follows §3.1 literally
   (m'_t = (g_0, s_0, ..., g_q, a_q0, o_q0, ..., g_n, a_n0, o_n0, ...)):
   subgoal q's raw pairs replace s_q at position q, and the retrieve action's
   own observation only confirms the substitution. The paper does not say how
   long q stays expanded; here it stays expanded until the next subgoal begins.
4. Lazy summaries. §3.1 summarises "upon the LLM's determination that a
   particular subgoal has been fulfilled". The summary is first needed by the
   next LLM call, so it is produced there (``build_messages``), not in
   ``on_model_output``. Every LLM call sees the same context either way; the
   only effect is that no summary is bought when the episode ends (finish or
   step cap) before another LLM call could read it. A subgoal still open at
   finish, or closed by the finishing turn, is never summarised.
5. Harness feedback as observations. A step whose action reaches no tool (a
   refused finish, a horizon-floor tick, an exhausted JSON-parse retry) has no
   ``on_observation`` call; the harness's message is recorded as that action's
   observation, as the paper's environment returns "The action is not valid
   ..." (App. B.1/B.2). Tool observations use the exact text the shared harness
   presents to every non-BA-HAM architecture (raw, up to 4,000 characters, or
   the harness's shared compaction for the two composite tools), read back from
   the transcript.
6. Unstated subgoals. If the model acts before stating any subgoal, its pairs
   are held in an unnamed subgoal that the first stated subgoal names (B.2
   requires the subgoal first, so those pairs belong to it); counted in
   ``metadata()['unstated_subgoal_steps']``. If the model never states a
   subgoal, every pair stays in one open subgoal, nothing is summarised, and
   HiAgent degenerates to STANDARD (the full action-observation history; it
   differs only in not replaying the model's own JSON turns).
7. Budget regime has no effect. The paper has no token budget, so HiAgent's
   m_t is never capped or truncated by the budget regime; summariser input is
   not truncated either. The regime reaches HiAgent only through shared harness
   text (the goal message).
8. Temperature. §4.1 runs policy and summariser at temperature 0. Here both
   use the experiment's policy temperature (``agent.temperature``), preserving
   the paper's one-model, one-temperature design. The model is the
   experiment's model, not gpt-4-turbo.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import BaselinePolicy, InternalAction

if TYPE_CHECKING:
    from ..agents.base import AgentStepLog, RealMemoryAgent


SUMMARIZER_ROLE = "hiagent_summarizer"

# §3.3, quoted verbatim from the paper ("The example prompt is as follows").
# The paper's {example} slot is filled with nothing: its content is not
# published (module docstring, departure 2).
SUMMARIZER_PROMPT = """You are an advanced AI system tasked with summarizing \
and analyzing a series of action-observation pairs (trajectories) and \
determining whether a specific subgoal has been met.
Your goal is to create a summary that captures all essential information, \
decisions, and outcomes from the given trajectories, and indicate whether the \
subgoal has been met based on the summarized observations.
If there are no valid actions taken, you need to analyze the reason.
### Instructions:
1. Provide a summarized observation related to the subgoal in a concise manner.
2. Determine whether the subgoal has been met.
3. Do not output anything except whether summary and subgoal are met. Your \
output should be only one line. Do not output things like '##Summary', \
'##Summary and Analysis'.
{example}
##Trajectory
{formatted_trajectory}
##Subgoal:
{subgoal}
###Output:"""

# App. B.2 "Note", carried by the shared JSON protocol (departure 1). The
# sentences keep the paper's wording wherever the protocol allows; the format
# example uses placeholders only (no task demonstration, departure 2).
SYSTEM_PROMPT_ADDENDUM = """HiAgent working memory (subgoals).
Note: A subgoal is a milestone goal that you need to complete in order to \
achieve the final goal. When there is an unfinished subgoal, you need to ground \
the given subgoal to corresponding executable actions for solving the given \
task: output the JSON action WITHOUT a "subgoal" field. When there is no \
current subgoal or you believe the previous subgoal has been completed (based \
on past actions and observations), you need to output the next subgoal to be \
completed and its first action: add a "subgoal" field to that JSON response \
only. Writing a "subgoal" field always starts a new subgoal and marks the \
previous one as completed, so never repeat it while you are still working on \
the same subgoal. You cannot output two subgoals consecutively: every subgoal \
comes with its first action. Detailed trajectory information \
(action-observation pairs) of previously satisfied subgoals will be hidden for \
context efficiency and replaced by a summarized observation. If you believe \
that the detailed trajectory information of a particular subgoal is crucial \
for the current subgoal, you can use action "retrieve" with args \
{"subgoal_id": <id>} to obtain the detailed trajectory information.
Format (placeholders, not a solution):
Turn that starts a new subgoal:
{"thought": "...", "subgoal": "<next subgoal>", "action": "<tool_name>", "args": {...}}
Turn that continues the current subgoal:
{"thought": "...", "action": "<tool_name>", "args": {...}}
Turn that retrieves the detailed trajectory of subgoal 1:
{"thought": "...", "action": "retrieve", "args": {"subgoal_id": 1}}"""

_RETRIEVE_CALL = re.compile(r"^retrieve\s*\(\s*(\d+)\s*\)$", re.IGNORECASE)


@dataclass
class _Pair:
    """One action-observation pair (a_t, o_{t+1}) of a subgoal (§2.1, §3.1)."""

    step: int
    action: str
    args: dict[str, Any]
    observation: str

    def render(self) -> str:
        """App. B.2 line format: "Action: ..." then "Observation: ..."."""
        args = json.dumps(self.args, sort_keys=True) if self.args else ""
        action = f"{self.action} {args}".strip()
        return f"Action: {action}\nObservation: {self.observation}"


@dataclass
class _Subgoal:
    """A subgoal g_i with its action-observation pairs and summary s_i (§3.2)."""

    id: int
    goal: str
    pairs: list[_Pair] = field(default_factory=list)
    completed: bool = False
    summary: str | None = None

    def label(self) -> str:
        return self.goal or "(not stated)"

    def trajectory(self) -> str:
        """The subgoal's raw action-observation pairs, as §3.3 and §3.4 use them."""
        return "\n".join(pair.render() for pair in self.pairs)


class HiAgentPolicy(BaselinePolicy):
    """Subgoal-based hierarchical working memory (Hu et al., §3.1-§3.4, App. B.2).

    Owns HiAgent's memory: the list of subgoals g_i with their raw
    action-observation pairs and, once completed, their summaries s_i. Builds
    the LLM context as m_t (§3.1) instead of the chat transcript.
    """

    def __init__(self, **_kwargs: Any) -> None:
        """No paper hyperparameters exist for HiAgent's memory (§3, §4.1)."""
        self.subgoals: list[_Subgoal] = []
        self.summaries_made = 0
        self.empty_summaries = 0
        self.retrieve_calls = 0
        self.retrieve_errors = 0
        self.unstated_subgoal_steps = 0
        self.harness_feedback_pairs = 0
        self._step = 0
        self._new_step = False
        self._prompt_index: int | None = None
        self._observed_step: int | None = None
        self._last_output: tuple[int, str, dict[str, Any]] | None = None
        # Completed subgoals whose raw pairs currently replace their summary in
        # m_t (§3.1 m'_t); cleared when the next subgoal begins.
        self._expanded: set[int] = set()

    # ------------------------------------------------------------------ prompt
    def system_prompt_addendum(self) -> str:
        """App. B.2 "Note" on subgoals and retrieve(subgoal_id), in JSON form (§3.1 (1))."""
        return SYSTEM_PROMPT_ADDENDUM

    # ------------------------------------------------------------- subgoals
    @property
    def current(self) -> _Subgoal | None:
        """g_n, the subgoal being worked on (§3.2), or None before the first one."""
        if self.subgoals and not self.subgoals[-1].completed:
            return self.subgoals[-1]
        return None

    def _start_subgoal(self, goal: str) -> _Subgoal:
        subgoal = _Subgoal(id=len(self.subgoals) + 1, goal=goal)
        self.subgoals.append(subgoal)
        return subgoal

    def on_model_output(
        self, agent: RealMemoryAgent, step: int, action_obj: dict[str, Any]
    ) -> InternalAction | None:
        """Subgoal boundaries (§3.1 (1)-(3), §3.2, App. B.2) and model-issued retrieve (§3.4).

        §3.2: "at each time step, the LLM can either generate the next action
        for the current subgoal or generate a new subgoal when it determines
        that the existing subgoal has been accomplished". B.2: a subgoal is
        output only when the next one starts ("Subgoal: subgoal Action:
        action"), otherwise "Action: action". So a non-empty ``subgoal`` field
        is the boundary: it completes g_n (its summary s_n is produced before
        the next LLM call; departure 4) and opens g_{n+1}, to which this
        output's action belongs. Its absence continues g_n. Strings are not
        compared, and the ``thought`` is never consulted. ``retrieve`` (B.2
        ``retrieve(subgoal_id)``) is handled here as an internal action.
        """
        action = str(action_obj.get("action", "") or "").strip()
        args = action_obj.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        self._last_output = (step, action, dict(args))

        raw = action_obj.get("subgoal")
        stated = " ".join(str(raw).split()) if raw not in (None, "") else ""
        current = self.current
        if stated:
            if current is None:
                self._start_subgoal(stated)
            elif not current.goal:
                current.goal = stated  # departure 6: name the unnamed chunk
            else:
                current.completed = True
                self._expanded.clear()
                self._start_subgoal(stated)

        subgoal_id = self._retrieve_target(action, args)
        if subgoal_id is None:
            return None
        self.retrieve_calls += 1
        return InternalAction(
            "retrieve", {"subgoal_id": subgoal_id}, self._retrieve(subgoal_id)
        )

    @staticmethod
    def _retrieve_target(action: str, args: dict[str, Any]) -> Any:
        """Parse ``retrieve`` with ``{"subgoal_id": i}`` or App. B.2's ``retrieve(i)``."""
        match = _RETRIEVE_CALL.match(action)
        if match:
            return int(match.group(1))
        if action.lower() != "retrieve":
            return None
        for key in ("subgoal_id", "id", "subgoal"):
            if key in args:
                return args[key]
        return ""

    def _retrieve(self, subgoal_id: Any) -> str:
        """§3.4: "recall the complete action-observation pairs for that subgoal"."""
        completed = [s for s in self.subgoals if s.completed]
        ids = ", ".join(str(s.id) for s in completed) or "none yet"
        try:
            wanted = int(subgoal_id)
        except (TypeError, ValueError):
            self.retrieve_errors += 1
            return (
                f"retrieve error: subgoal_id must be an integer, got "
                f"{subgoal_id!r}. Completed subgoal ids: {ids}."
            )
        target = next((s for s in completed if s.id == wanted), None)
        if target is None:
            self.retrieve_errors += 1
            return (
                f"retrieve error: subgoal {wanted} is not a completed subgoal. "
                f"Completed subgoal ids: {ids}."
            )
        # §3.1: "if the qth subgoal is retrieved, we input the detailed
        # action-observation pairs into the context rather than the summarized
        # observation, i.e. m'_t = (g0, s0, ..., gq, aq0, oq0, ..., gn, an0, ...)".
        # The pairs therefore replace s_q at subgoal q's own position in m_t;
        # the action's observation only confirms the substitution.
        self._expanded.add(target.id)
        return (
            f"Trajectory of Subgoal {target.id} is retrieved: its detailed "
            f"action-observation pairs now replace its summarized observation "
            f"in working memory until the next subgoal begins."
        )

    def on_observation(
        self,
        agent: RealMemoryAgent,
        step: int,
        action: str,
        args: dict[str, Any],
        observation: str,
        thought: str,
    ) -> None:
        """Append (a_t, o_{t+1}) to the current subgoal's pairs (§3.1 m_t, §3.2).

        A ``retrieve`` action is appended too, as the current subgoal's
        action; the retrieved pairs themselves sit at the retrieved subgoal's
        position in m_t (§3.1 m'_t) until the next subgoal begins. ``thought`` is
        not stored: m_t holds subgoals, actions and observations only (§3.1).
        """
        self._append_pair(_Pair(step, action, dict(args or {}), observation))
        self._observed_step = step
        self._last_output = None

    def _append_pair(self, pair: _Pair) -> None:
        current = self.current
        if current is None:
            current = self._start_subgoal("")  # departure 6
        if not current.goal:
            self.unstated_subgoal_steps += 1
        current.pairs.append(pair)

    # ---------------------------------------------------------- summarising
    def _summarise(self, agent: RealMemoryAgent, subgoal: _Subgoal) -> None:
        """s_i = S(g_i, o_0, a_0, ..., o_t) with the §3.3 prompt, one charged LLM call.

        §3.3: the summary synthesises the subgoal's actions and observations and
        assesses "whether the current subgoal has been achieved". §4.1: one LLM
        serves as policy and summariser at one temperature (0 in the paper);
        here both use the experiment's policy temperature (departure 8).
        """
        prompt = SUMMARIZER_PROMPT.format(
            example="",
            formatted_trajectory=subgoal.trajectory(),
            subgoal=subgoal.label(),
        )
        text = agent.aux_llm(
            [{"role": "user", "content": prompt}],
            role=SUMMARIZER_ROLE,
            temperature=agent.temperature,
        ).strip()
        self.summaries_made += 1
        if not text:
            # Recorded, not repaired: substituting the last observation is the
            # paper's "w/o OS" ablation (§5.1), not HiAgent.
            self.empty_summaries += 1
        subgoal.summary = text

    def _ensure_summaries(self, agent: RealMemoryAgent) -> None:
        for subgoal in self.subgoals:
            if subgoal.completed and subgoal.summary is None:
                self._summarise(agent, subgoal)

    # ----------------------------------------------------------- the context
    def step_context(
        self, agent: RealMemoryAgent, step: int, logs: list[AgentStepLog]
    ) -> tuple[str, list[str]]:
        """No retrieval block: HiAgent's memory is the context itself (§3.1 m_t)."""
        self._step = step
        self._new_step = True
        return "", []

    def _absorb_previous_step(self, messages: list[dict[str, str]]) -> None:
        """Bring the last step's observation into m_t as the harness showed it.

        Departure 5: tool observations take the shared harness's presented text;
        an action that reached no tool takes the harness's reply as its
        observation.
        """
        if self._prompt_index is None:
            return
        segment = messages[self._prompt_index + 1 : len(messages) - 1]
        prev_step = self._step - 1
        if self._observed_step == prev_step:
            current = self.current
            pair = current.pairs[-1] if current and current.pairs else None
            if pair is None or pair.action == "retrieve":
                return
            prefix = f"Tool `{pair.action}` result:\n"
            for message in reversed(segment):
                content = message.get("content", "")
                if message.get("role") == "user" and content.startswith(prefix):
                    pair.observation = content[len(prefix) :]
                    break
            return
        if not segment or segment[-1].get("role") != "user":
            return
        reply = segment[-1].get("content", "")
        if reply.startswith("System: "):
            reply = reply[len("System: ") :]
        if self._last_output is not None and self._last_output[0] == prev_step:
            _, action, args = self._last_output
        else:
            action, args = "(invalid output)", {}
        self._append_pair(_Pair(prev_step, action or "(no action)", args, reply))
        self.harness_feedback_pairs += 1
        self._last_output = None

    def _working_memory(self) -> str:
        """m_t (§3.1) in App. B.2's layout.

        Completed subgoals appear as "i Subgoal: g_i" / "Observation: s_i";
        the current subgoal as "n Subgoal: g_n" followed by its full
        action-observation pairs.
        """
        blocks: list[str] = []
        for subgoal in self.subgoals:
            head = f"{subgoal.id} Subgoal: {subgoal.label()}"
            if subgoal.completed and subgoal.id in self._expanded:
                body = subgoal.trajectory() or "(no action-observation pairs)"
                blocks.append(f"{head}\n{body}")  # m'_t (§3.1)
            elif subgoal.completed:
                summary = subgoal.summary or "(empty summary)"
                blocks.append(f"{head}\nObservation: {summary}")
            else:
                body = subgoal.trajectory()
                blocks.append(f"{head}\n{body}" if body else head)
        return "\n".join(blocks)

    def build_messages(
        self, agent: RealMemoryAgent, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """The LLM context is HiAgent's working memory m_t, not the transcript (§3.1, §3.2).

        [system prompt, task goal, m_t, the current step's turn]. §3.1:
        completed subgoals' pairs are obscured and substituted with s_i; the
        current subgoal keeps every pair. The current step's turn is the step
        prompt plus any same-step JSON-retry turns.
        """
        if self._new_step:
            self._new_step = False
            self._absorb_previous_step(messages)
            self._prompt_index = len(messages) - 1
        self._ensure_summaries(agent)
        context = list(messages[:2])
        memory = self._working_memory()
        if memory:
            context.append({"role": "user", "content": memory})
        start = self._prompt_index if self._prompt_index is not None else 2
        context.extend(messages[max(start, 2) :])
        return context

    def on_finish(self, agent: RealMemoryAgent, final_answer: str) -> None:
        """Episode end: an open subgoal is not summarised; no later step reads s_n (§3.1 (3))."""

    def metadata(self) -> dict[str, Any]:
        """Per-episode HiAgent facts: subgoals, summaries made, retrieve calls (§3.2-§3.4)."""
        return {
            "subgoals": len(self.subgoals),
            "completed_subgoals": sum(1 for s in self.subgoals if s.completed),
            "summaries_made": self.summaries_made,
            "empty_summaries": self.empty_summaries,
            "retrieve_calls": self.retrieve_calls,
            "retrieve_errors": self.retrieve_errors,
            "unstated_subgoal_steps": self.unstated_subgoal_steps,
            "harness_feedback_pairs": self.harness_feedback_pairs,
            "subgoal_trace": [
                {
                    "id": s.id,
                    "subgoal": s.goal,
                    "pairs": len(s.pairs),
                    "completed": s.completed,
                    "summary": s.summary,
                }
                for s in self.subgoals
            ],
        }
