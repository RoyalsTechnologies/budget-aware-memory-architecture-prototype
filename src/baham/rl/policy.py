"""Pure-Python linear-softmax policy for BA-HAM discrete memory actions."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .actions import N_ACTIONS
from .state import STATE_DIM


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


@dataclass
class LinearSoftmaxPolicy:
    """Categorical policy: π(a|s) ∝ exp(W_a · s + b_a)."""

    weights: list[list[float]]
    bias: list[float]
    state_dim: int = STATE_DIM
    n_actions: int = N_ACTIONS

    @classmethod
    def random(cls, seed: int = 0, scale: float = 0.05) -> LinearSoftmaxPolicy:
        rng = random.Random(seed)
        weights = [
            [rng.uniform(-scale, scale) for _ in range(STATE_DIM)]
            for _ in range(N_ACTIONS)
        ]
        bias = [0.0] * N_ACTIONS
        return cls(weights=weights, bias=bias)

    def logits(
        self, state: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        if len(state) != self.state_dim:
            raise ValueError(f"Expected state dim {self.state_dim}, got {len(state)}")
        out = [
            _dot(self.weights[i], state) + self.bias[i] for i in range(self.n_actions)
        ]
        if mask is not None:
            for i, ok in enumerate(mask):
                if not ok:
                    out[i] = -1e9
        return out

    def probs(
        self, state: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        return _softmax(self.logits(state, mask))

    def sample(
        self,
        state: Sequence[float],
        mask: Sequence[bool] | None = None,
        rng: random.Random | None = None,
    ) -> int:
        rng = rng or random.Random()
        probs = self.probs(state, mask)
        r = rng.random()
        cum = 0.0
        for i, p in enumerate(probs):
            cum += p
            if r <= cum:
                return i
        return max(range(len(probs)), key=lambda i: probs[i])

    def greedy(self, state: Sequence[float], mask: Sequence[bool] | None = None) -> int:
        logits = self.logits(state, mask)
        return max(range(len(logits)), key=lambda i: logits[i])

    def log_prob(
        self, state: Sequence[float], action: int, mask: Sequence[bool] | None = None
    ) -> float:
        probs = self.probs(state, mask)
        p = max(probs[action], 1e-12)
        return math.log(p)

    def reinforce_update(
        self,
        trajectories: list[list[tuple[list[float], int, list[bool]]]],
        returns: list[list[float]],
        *,
        lr: float = 0.05,
    ) -> float:
        """One REINFORCE epoch. Returns mean absolute parameter update."""
        grad_w = [[0.0] * self.state_dim for _ in range(self.n_actions)]
        grad_b = [0.0] * self.n_actions
        n = 0
        for traj, rets in zip(trajectories, returns):
            for (state, action, mask), G in zip(traj, rets):
                probs = self.probs(state, mask)
                for a in range(self.n_actions):
                    if mask is not None and not mask[a]:
                        continue
                    indicator = 1.0 if a == action else 0.0
                    coeff = (indicator - probs[a]) * G
                    for d in range(self.state_dim):
                        grad_w[a][d] += coeff * state[d]
                    grad_b[a] += coeff
                n += 1
        if n == 0:
            return 0.0
        total = 0.0
        for a in range(self.n_actions):
            for d in range(self.state_dim):
                step = lr * grad_w[a][d] / n
                self.weights[a][d] += step
                total += abs(step)
            step_b = lr * grad_b[a] / n
            self.bias[a] += step_b
            total += abs(step_b)
        return total / max(1, self.n_actions * (self.state_dim + 1))

    def imitate(
        self,
        states: list[list[float]],
        actions: list[int],
        masks: list[list[bool]],
        *,
        lr: float = 0.1,
        epochs: int = 20,
    ) -> float:
        """Supervised cross-entropy toward expert (heuristic) actions."""
        if not states:
            return 0.0
        last_loss = 0.0
        for _ in range(epochs):
            grad_w = [[0.0] * self.state_dim for _ in range(self.n_actions)]
            grad_b = [0.0] * self.n_actions
            loss = 0.0
            for state, action, mask in zip(states, actions, masks):
                probs = self.probs(state, mask)
                loss += -math.log(max(probs[action], 1e-12))
                for a in range(self.n_actions):
                    if not mask[a]:
                        continue
                    coeff = (1.0 if a == action else 0.0) - probs[a]
                    for d in range(self.state_dim):
                        grad_w[a][d] += coeff * state[d]
                    grad_b[a] += coeff
            n = len(states)
            for a in range(self.n_actions):
                for d in range(self.state_dim):
                    self.weights[a][d] += lr * grad_w[a][d] / n
                self.bias[a] += lr * grad_b[a] / n
            last_loss = loss / n
        return last_loss

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": "baham_linear_softmax_v1",
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "weights": self.weights,
            "bias": self.bias,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LinearSoftmaxPolicy:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kind") != "baham_linear_softmax_v1":
            raise ValueError(f"Unsupported policy checkpoint: {path}")
        if data["state_dim"] != STATE_DIM or data["n_actions"] != N_ACTIONS:
            raise ValueError(
                f"Checkpoint dims mismatch: got state={data['state_dim']} "
                f"actions={data['n_actions']}, expected {STATE_DIM}/{N_ACTIONS}"
            )
        return cls(weights=data["weights"], bias=data["bias"])
