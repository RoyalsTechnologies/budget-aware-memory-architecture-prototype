"""Log and load BA-HAM retrieve decisions for offline imitation + REINFORCE.

Each real-agent episode writes one JSON file under ``outputs/rl/trajectories/``
with per-retrieve state features, expert (utility) action, policy action, and
an episode-level shaped return used by REINFORCE.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT


def default_trajectories_dir() -> Path:
    env = os.getenv("BAHAM_RL_TRAJECTORIES", "").strip()
    if env:
        return Path(env)
    return PROJECT_ROOT / "outputs" / "rl" / "trajectories"


def rl_logging_enabled() -> bool:
    """Default on for live agents; off under pytest unless BAHAM_RL_LOG=1.

    Set ``BAHAM_RL_LOG=0`` to disable retrieve trajectory logging in demos.
    """
    flag = os.getenv("BAHAM_RL_LOG", "").strip().lower()
    if os.getenv("PYTEST_CURRENT_TEST"):
        return flag in {"1", "true", "yes", "on"}
    if flag:
        return flag not in {"0", "false", "no", "off"}
    return True


def shaped_return(success: float, token_cost: int) -> float:
    """Episode return aligned with synthetic train thrift shaping."""
    quality = float(success)
    thrift = 700.0 / (700.0 + max(0, int(token_cost)))
    if quality >= 1.0:
        return quality * thrift + 0.40
    if quality >= 0.5:
        return 0.45 * quality * thrift
    return 0.15 * quality * thrift


@dataclass
class RetrieveStepLog:
    step: int
    query: str
    state: list[float]
    mask: list[bool]
    expert_index: int
    policy_index: int
    used_fallback: bool
    route: str
    k: int
    maintenance: str


@dataclass
class EpisodeTrajectory:
    run_id: str
    agent_type: str
    architecture: str
    budget_regime: str
    goal: str = ""
    success: float = 0.0
    token_cost: int = 0
    episode_return: float = 0.0
    steps: list[RetrieveStepLog] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "baham_rl_episode_v1",
            "run_id": self.run_id,
            "agent_type": self.agent_type,
            "architecture": self.architecture,
            "budget_regime": self.budget_regime,
            "goal": self.goal,
            "success": self.success,
            "token_cost": self.token_cost,
            "episode_return": self.episode_return,
            "steps": [asdict(s) for s in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeTrajectory:
        steps = [
            RetrieveStepLog(
                step=int(s["step"]),
                query=str(s.get("query", "")),
                state=[float(x) for x in s["state"]],
                mask=[bool(x) for x in s["mask"]],
                expert_index=int(s["expert_index"]),
                policy_index=int(s["policy_index"]),
                used_fallback=bool(s.get("used_fallback", False)),
                route=str(s.get("route", "mixed")),
                k=int(s.get("k", 1)),
                maintenance=str(s.get("maintenance", "noop")),
            )
            for s in data.get("steps") or []
        ]
        return cls(
            run_id=str(data.get("run_id", "")),
            agent_type=str(data.get("agent_type", "")),
            architecture=str(data.get("architecture", "")),
            budget_regime=str(data.get("budget_regime", "balanced")),
            goal=str(data.get("goal", "")),
            success=float(data.get("success", 0.0)),
            token_cost=int(data.get("token_cost", 0)),
            episode_return=float(data.get("episode_return", 0.0)),
            steps=steps,
        )


class TrajectoryBuffer:
    """In-memory buffer for one agent run; flushed on finalize."""

    def __init__(
        self,
        *,
        run_id: str,
        architecture: str,
        budget_regime: str,
        agent_type: str = "",
        goal: str = "",
        out_dir: Path | None = None,
    ):
        self.run_id = run_id
        self.architecture = architecture
        self.budget_regime = budget_regime
        self.agent_type = agent_type
        self.goal = goal
        self.out_dir = out_dir or default_trajectories_dir()
        self.steps: list[RetrieveStepLog] = []
        self.path: Path | None = None

    def record(
        self,
        *,
        step: int,
        query: str,
        state: list[float],
        mask: list[bool],
        expert_index: int,
        policy_index: int,
        used_fallback: bool,
        route: str,
        k: int,
        maintenance: str,
    ) -> None:
        self.steps.append(
            RetrieveStepLog(
                step=step,
                query=query[:500],
                state=list(state),
                mask=list(mask),
                expert_index=expert_index,
                policy_index=policy_index,
                used_fallback=used_fallback,
                route=route,
                k=k,
                maintenance=maintenance,
            )
        )

    def finalize(self, *, success: bool | float, token_cost: int) -> Path | None:
        if not self.steps:
            return None
        if isinstance(success, bool):
            success_f = 1.0 if success else 0.0
        else:
            success_f = float(success)
        episode = EpisodeTrajectory(
            run_id=self.run_id,
            agent_type=self.agent_type,
            architecture=self.architecture,
            budget_regime=self.budget_regime,
            goal=self.goal[:300],
            success=success_f,
            token_cost=int(token_cost),
            episode_return=shaped_return(success_f, int(token_cost)),
            steps=self.steps,
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{self.run_id}.json"
        path.write_text(json.dumps(episode.to_dict(), indent=2), encoding="utf-8")
        self.path = path
        return path


def load_episodes(path: Path) -> list[EpisodeTrajectory]:
    """Load episode JSON files from a file or directory."""
    paths: list[Path]
    if path.is_file():
        paths = [path]
    elif path.is_dir():
        paths = sorted(path.glob("*.json"))
    else:
        return []
    episodes: list[EpisodeTrajectory] = []
    for p in paths:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("kind") != "baham_rl_episode_v1":
            continue
        ep = EpisodeTrajectory.from_dict(data)
        if ep.steps:
            episodes.append(ep)
    return episodes


def imitation_batch_from_episodes(
    episodes: list[EpisodeTrajectory],
) -> tuple[list[list[float]], list[int], list[list[bool]]]:
    """Expert labels for behavior cloning."""
    states: list[list[float]] = []
    actions: list[int] = []
    masks: list[list[bool]] = []
    for ep in episodes:
        for step in ep.steps:
            states.append(step.state)
            actions.append(step.expert_index)
            masks.append(step.mask)
    return states, actions, masks


def reinforce_batch_from_episodes(
    episodes: list[EpisodeTrajectory],
) -> tuple[list[list[tuple[list[float], int, list[bool]]]], list[list[float]]]:
    """Policy actions + per-step returns for REINFORCE."""
    trajs: list[list[tuple[list[float], int, list[bool]]]] = []
    returns: list[list[float]] = []
    for ep in episodes:
        traj = [
            (step.state, step.policy_index, step.mask) for step in ep.steps
        ]
        if not traj:
            continue
        trajs.append(traj)
        returns.append([ep.episode_return] * len(traj))
    return trajs, returns
