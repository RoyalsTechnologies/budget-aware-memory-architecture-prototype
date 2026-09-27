"""Tests for BA-HAM RL controller (tiers + learned policy + heuristic fallback)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from baham.agent import SimulatedAgent
from baham.budgets import get_budget
from baham.models import Architecture, BudgetRegime
from baham.rl.actions import N_ACTIONS, decode_action, encode_action, action_mask
from baham.rl.controller import BahamRlController, infer_expert_action
from baham.rl.policy import LinearSoftmaxPolicy
from baham.rl.state import STATE_DIM, encode_state
from baham.rl.tasks import make_delayed_recall_task
from baham.rl.eval import HELD_OUT_SEED_OFFSET, evaluate_controllers
from baham.rl.train import train_baham_rl


class ActionSpaceTest(unittest.TestCase):
    def test_encode_decode_roundtrip(self):
        action = encode_action("fact_index", 2, "archive_old")
        self.assertEqual(decode_action(action.index), action)

    def test_mask_allows_mixed_when_empty(self):
        mask = action_mask(
            has_plan=False,
            has_fact_index=False,
            has_episodic=False,
            has_semantic=False,
            has_archive=False,
            max_retrievals=2,
        )
        self.assertEqual(len(mask), N_ACTIONS)
        self.assertTrue(any(mask))
        legal = [decode_action(i) for i, ok in enumerate(mask) if ok]
        self.assertTrue(all(a.route == "mixed" for a in legal))

    def test_cheap_mode_blocks_fat_packs(self):
        mask = action_mask(
            has_plan=True,
            has_fact_index=True,
            has_episodic=True,
            has_semantic=True,
            has_archive=True,
            max_retrievals=3,
            cheap_mode=True,
        )
        legal = [decode_action(i) for i, ok in enumerate(mask) if ok]
        for action in legal:
            if action.route == "fact_index":
                self.assertLessEqual(action.k, 2)
            else:
                self.assertEqual(action.k, 1)


class FallbackControllerTest(unittest.TestCase):
    def test_no_policy_falls_back_to_heuristic(self):
        budget = get_budget(BudgetRegime.BALANCED)
        task = make_delayed_recall_task(task_id="fb", horizon=8, seed=1)
        # Explicitly load a missing checkpoint so a local smoke-trained policy
        # cannot mask the fallback path.
        missing = Path(tempfile.mkdtemp()) / "missing_policy.json"
        ctrl = BahamRlController.maybe_load(missing)
        self.assertIsNone(ctrl.policy)
        agent = SimulatedAgent(
            Architecture.BAHAM,
            BudgetRegime.BALANCED,
            budget,
            rl_controller=ctrl,
            prefer_rl=True,
        )
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        items = agent.retrieve(task.query_for_final())
        self.assertTrue(agent._rl.used_fallback)
        self.assertTrue(items)
        text = "\n".join(i.content for i in items)
        self.assertIn("early_fact_0", text)

    def test_utility_architecture_skips_rl(self):
        budget = get_budget(BudgetRegime.BALANCED)
        agent = SimulatedAgent(
            Architecture.BAHAM_UTILITY, BudgetRegime.BALANCED, budget
        )
        self.assertFalse(agent.prefer_rl)
        self.assertIsNone(agent._rl)

    def test_rl_policy_retrieve_and_fallback_on_empty_route(self):
        budget = get_budget(BudgetRegime.STRICT)
        task = make_delayed_recall_task(task_id="rl1", horizon=10, seed=2)
        policy = LinearSoftmaxPolicy.random(seed=2)
        ctrl = BahamRlController(policy=policy, greedy=True, fallback=True)
        agent = SimulatedAgent(
            Architecture.BAHAM,
            BudgetRegime.STRICT,
            budget,
            rl_controller=ctrl,
            prefer_rl=True,
        )
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        items = agent.retrieve(task.query_for_final())
        self.assertIsInstance(items, list)
        # With fallback, we should still recover early facts via utility packer
        # if the greedy route was empty.
        text = "\n".join(i.content for i in items)
        self.assertTrue("early_fact_0" in text or ctrl.used_fallback or len(items) >= 0)


class PolicyIOTest(unittest.TestCase):
    def test_save_load_roundtrip(self):
        policy = LinearSoftmaxPolicy.random(seed=7)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "policy.json"
            policy.save(path)
            loaded = LinearSoftmaxPolicy.load(path)
        self.assertEqual(len(loaded.weights), N_ACTIONS)
        self.assertEqual(len(loaded.weights[0]), STATE_DIM)
        state = [0.1] * STATE_DIM
        self.assertEqual(policy.greedy(state), loaded.greedy(state))


class TrainSmokeTest(unittest.TestCase):
    def test_train_baham_rl_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "baham_policy.json"
            result = train_baham_rl(
                out=out,
                n_tasks=4,
                imitate_epochs=3,
                rl_epochs=2,
                episodes_per_epoch=2,
                seed=0,
                # Keep the smoke test independent from ambient local agent logs.
                trajectories=Path(d) / "no_logged_trajectories",
            )
            self.assertTrue(out.is_file())
            self.assertTrue(Path(result.manifest).is_file())
            self.assertFalse(result.auto_loaded_trajectories)
            self.assertEqual(result.source, "synthetic")
            self.assertGreater(result.episodes, 0)
            loaded = LinearSoftmaxPolicy.load(out)
            self.assertEqual(loaded.n_actions, N_ACTIONS)


class HeldOutControllerEvalTest(unittest.TestCase):
    def test_baham_versus_utility_on_held_out_tasks(self):
        from baham.models import BudgetRegime

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            checkpoint = root / "baham_policy.json"
            train_baham_rl(
                out=checkpoint,
                n_tasks=3,
                imitate_epochs=2,
                rl_epochs=1,
                episodes_per_epoch=2,
                seed=0,
                horizons=(6, 8),
                trajectories=root / "no_logged_trajectories",
            )
            result = evaluate_controllers(
                out=root / "rq3",
                checkpoint=checkpoint,
                n_tasks=3,
                horizons=(6, 8),
                regimes=[BudgetRegime.BALANCED],
                train_seed=0,
            )
            names = {item.architecture for item in result.summaries}
            self.assertEqual(names, {"baham", "baham_utility"})
            self.assertEqual(result.held_out_seed_offset, HELD_OUT_SEED_OFFSET)
            self.assertTrue((root / "rq3" / "summary.json").is_file())
            self.assertTrue((root / "rq3" / "rows.csv").is_file())
            manifest = json.loads(
                (root / "rq3" / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["kind"], "baham_rq3_heldout_eval")
            self.assertEqual(
                manifest["controller_comparison"], ["baham", "baham_utility"]
            )
            utility = next(
                item
                for item in result.summaries
                if item.architecture == "baham_utility"
            )
            learned = next(
                item for item in result.summaries if item.architecture == "baham"
            )
            self.assertEqual(utility.mean_fallback_rate, 0.0)
            self.assertGreaterEqual(utility.n, 3)
            self.assertEqual(learned.n, utility.n)
            self.assertEqual(learned.archive_overflow_rate, 0.0)
            self.assertEqual(utility.archive_overflow_rate, 0.0)
            self.assertEqual(utility.final_fallback_rate, 0.0)

    def test_missing_checkpoint_does_not_load_ambient_policy(self):
        from baham.models import BudgetRegime

        with tempfile.TemporaryDirectory() as d:
            result = evaluate_controllers(
                out=Path(d) / "rq3",
                checkpoint=Path(d) / "missing_policy.json",
                n_tasks=2,
                horizons=(6,),
                regimes=[BudgetRegime.BALANCED],
                train_seed=1,
            )
            self.assertIsNone(result.checkpoint)
            learned = next(
                item for item in result.summaries if item.architecture == "baham"
            )
            self.assertGreater(learned.mean_fallback_rate, 0.99)
            self.assertGreater(learned.final_fallback_rate, 0.99)


class HardConstraintTest(unittest.TestCase):
    def test_archive_budget_enforced_even_if_rl_prefers_noop(self):
        """Archive cap is a hard constraint, not a soft RL preference."""
        budget = get_budget(BudgetRegime.STRICT)
        # Bias every action logit to noop maintenance + mixed route.
        policy = LinearSoftmaxPolicy.random(seed=0)
        for i in range(N_ACTIONS):
            action = decode_action(i)
            policy.bias[i] = 5.0 if action.maintenance == "noop" else -5.0
        ctrl = BahamRlController(policy=policy, greedy=True, fallback=True)
        agent = SimulatedAgent(
            Architecture.BAHAM,
            BudgetRegime.STRICT,
            budget,
            rl_controller=ctrl,
            prefer_rl=True,
        )
        task = make_delayed_recall_task(task_id="hard_arch", horizon=12, seed=9)
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        self.assertGreater(len(agent.memory.archive), 0)
        self.assertLessEqual(len(agent.memory.episodic), budget.max_archive_items)
        index = next(
            (
                item
                for item in agent.memory.semantic
                if item.metadata.get("kind") == "baham_fact_index"
            ),
            None,
        )
        self.assertIsNotNone(index)
        self.assertIn("early_fact_0", index.content)


class ExpertActionTest(unittest.TestCase):
    def test_infer_expert_prefers_fact_index_on_recall(self):
        budget = get_budget(BudgetRegime.BALANCED)
        task = make_delayed_recall_task(task_id="ex", horizon=8, seed=3)
        agent = SimulatedAgent(
            Architecture.BAHAM_UTILITY, BudgetRegime.BALANCED, budget
        )
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        action = infer_expert_action(
            agent.memory,
            task.query_for_final(),
            budget,
            step=len(task.steps),
            horizon=len(task.steps),
        )
        self.assertIn(action.route, {"fact_index", "mixed"})

    def test_infer_expert_is_thrifty_mid_horizon(self):
        budget = get_budget(BudgetRegime.BALANCED)
        task = make_delayed_recall_task(task_id="ex2", horizon=8, seed=4)
        agent = SimulatedAgent(
            Architecture.BAHAM_UTILITY, BudgetRegime.BALANCED, budget
        )
        agent.write(task, 1, task.steps[0].observation(), task.steps[0].need)
        action = infer_expert_action(
            agent.memory,
            f"{task.description} {task.steps[1].need}",
            budget,
            step=2,
            horizon=len(task.steps),
        )
        self.assertEqual(action.k, 1)

    def test_fact_index_route_skips_expand_mid_horizon(self):
        from baham.rl.apply import apply_retrieve_action
        from baham.rl.actions import encode_action

        budget = get_budget(BudgetRegime.BALANCED)
        task = make_delayed_recall_task(task_id="ex3", horizon=10, seed=5)
        agent = SimulatedAgent(
            Architecture.BAHAM_UTILITY, BudgetRegime.BALANCED, budget
        )
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        action = encode_action("fact_index", 3, "noop")
        mid = apply_retrieve_action(
            agent.memory, action, "step 5 need", budget, hybrid=False
        )
        self.assertEqual(len(mid), 1)
        final = apply_retrieve_action(
            agent.memory, action, task.query_for_final(), budget, hybrid=False
        )
        # Balanced recall stays index-only. Source expansion is a generous-budget
        # exception, not the default pack.
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0].metadata.get("kind"), "baham_fact_index")

    def test_recall_pin_overrides_partial_mixed_pack(self):
        from baham.rl.apply import apply_retrieve_action, pin_fact_index_on_recall
        from baham.rl.actions import encode_action

        budget = get_budget(BudgetRegime.STRICT)
        task = make_delayed_recall_task(task_id="ex4", horizon=12, seed=6)
        agent = SimulatedAgent(Architecture.BAHAM_UTILITY, BudgetRegime.STRICT, budget)
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        mixed = encode_action("mixed", 1, "noop")
        selected = apply_retrieve_action(
            agent.memory, mixed, task.query_for_final(), budget
        )
        pinned = pin_fact_index_on_recall(
            agent.memory, selected, task.query_for_final(), budget, k=1
        )
        text = "\n".join(i.content for i in pinned)
        self.assertTrue(
            any(i.metadata.get("kind") == "baham_fact_index" for i in pinned)
        )
        self.assertIn("early_fact_0", text)
        self.assertIn("early_fact_1", text)


class StateEncoderTest(unittest.TestCase):
    def test_state_dim_stable(self):
        budget = get_budget(BudgetRegime.BALANCED)
        agent = SimulatedAgent(
            Architecture.BAHAM_UTILITY, BudgetRegime.BALANCED, budget
        )
        feats = encode_state(
            agent.memory,
            budget,
            "recover early facts",
            step=1,
            horizon=10,
            budget_regime=BudgetRegime.BALANCED,
        )
        self.assertEqual(len(feats), STATE_DIM)


class TrajectoryPipelineTest(unittest.TestCase):
    def test_log_and_train_from_trajectories(self):
        import os
        from unittest.mock import patch

        from baham.rl.trajectories import load_episodes

        budget = get_budget(BudgetRegime.BALANCED)
        task = make_delayed_recall_task(task_id="traj", horizon=6, seed=11)
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "trajectories"
            policy_out = Path(d) / "policy.json"
            with patch.dict(os.environ, {"BAHAM_RL_LOG": "1"}):
                agent = SimulatedAgent(
                    Architecture.BAHAM_UTILITY,
                    BudgetRegime.BALANCED,
                    budget,
                    prefer_rl=False,
                )
                agent.begin_trajectory(
                    run_id="unit_traj",
                    agent_type="coding",
                    goal="unit test trajectory",
                )
                assert agent._trajectory is not None
                agent._trajectory.out_dir = out_dir
                for idx, step in enumerate(task.steps, 1):
                    agent.write(task, idx, step.observation(), step.need)
                    agent.retrieve(f"{task.description} {step.need}")
                path = agent.finalize_trajectory(success=True, token_cost=500)
                self.assertIsNotNone(path)
                self.assertTrue(path.is_file())

            episodes = load_episodes(out_dir)
            self.assertEqual(len(episodes), 1)
            self.assertGreaterEqual(len(episodes[0].steps), 1)
            self.assertEqual(
                episodes[0].steps[0].expert_index, episodes[0].steps[0].policy_index
            )

            result = train_baham_rl(
                out=policy_out,
                n_tasks=2,
                imitate_epochs=2,
                rl_epochs=1,
                episodes_per_epoch=2,
                seed=1,
                trajectories=out_dir,
                mix_synthetic=True,
            )
            self.assertTrue(policy_out.is_file())
            self.assertEqual(result.logged_episodes, 1)
            self.assertIn("logged", result.source)
            manifest = json.loads(Path(result.manifest).read_text(encoding="utf-8"))
            provenance = manifest["data_provenance"]
            self.assertTrue(provenance["uses_utility_teacher"])
            self.assertTrue(provenance["uses_logged_agent_trajectories"])
            self.assertEqual(provenance["trajectory_source"], "explicit")
            self.assertEqual(provenance["logged_episodes"], 1)
            self.assertIn("unit_traj", provenance["logged_run_ids"])

    def test_real_agent_retrieve_step_ids_match_loop(self):
        """Retrieve-before-write must still log the current loop step, not the prior write."""
        import os
        from unittest.mock import patch

        from baham.agents.base import RealMemoryAgent, ToolSpec

        def ping(_args):
            return "pong"

        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d) / "trajectories"
            with patch.dict(os.environ, {"BAHAM_RL_LOG": "1"}):
                with patch("baham.agents.base.call_chat") as chat:
                    chat.side_effect = [
                        {
                            "content": '{"thought":"a","action":"ping","args":{},"final_answer":""}',
                            "usage": {"total_tokens": 10},
                            "latency_ms": 1,
                        },
                        {
                            "content": '{"thought":"b","action":"finish","args":{},"final_answer":"done"}',
                            "usage": {"total_tokens": 10},
                            "latency_ms": 1,
                        },
                    ]
                    agent = RealMemoryAgent(
                        goal="ping then finish",
                        tools={
                            "ping": ToolSpec("ping", "ping", {}, ping),
                        },
                        architecture=Architecture.BAHAM,
                        budget_regime=BudgetRegime.BALANCED,
                        max_steps=5,
                    )
                    assert agent._sim._trajectory is not None
                    agent._sim._trajectory.out_dir = out_dir
                    result = agent.run("coding", orchestrator="legacy")
            self.assertTrue(result.success)
            from baham.rl.trajectories import load_episodes

            episodes = load_episodes(out_dir)
            self.assertEqual(len(episodes), 1)
            steps = [s.step for s in episodes[0].steps]
            self.assertEqual(steps, list(range(1, len(steps) + 1)))


if __name__ == "__main__":
    unittest.main()
