import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from baham.costing import TOKEN_COST_RULE, resolve_step_tokens, tokenizer_id
from baham.experiment_protocol import (
    evaluation_manifest,
    prompt_sha256,
    protocol_card,
    write_manifest,
)
from baham.llm import DEFAULT_TEMPERATURE
from baham.recall_scoring import (
    bind_checks_to_observations,
    early_recall_score,
    extract_observed_facts,
    score_checks,
)


class ProtocolCardTests(unittest.TestCase):
    def test_protocol_card_records_model_temperature_tokenizer(self) -> None:
        card = protocol_card(
            model="unit-model",
            temperature=0.0,
            seeds=[0, 1],
            prompt_template="forex_system_prompt",
            prompt_text="hello",
        )
        self.assertEqual(card["model"], "unit-model")
        self.assertEqual(card["temperature"], DEFAULT_TEMPERATURE)
        self.assertEqual(card["tokenizer"], tokenizer_id())
        self.assertEqual(card["token_cost_rule"], TOKEN_COST_RULE)
        self.assertEqual(card["seeds"], [0, 1])
        self.assertEqual(card["prompt_template"], "forex_system_prompt")
        self.assertEqual(card["prompt_sha256"], prompt_sha256("hello"))

    def test_evaluation_manifest_is_json_round_trippable(self) -> None:
        manifest = evaluation_manifest(
            kind="step50_live_pilot",
            model="unit-model",
            seeds=[0],
            extra={"claim_level": "single_run_observation"},
        )
        self.assertEqual(manifest["kind"], "step50_live_pilot")
        self.assertEqual(manifest["claim_level"], "single_run_observation")
        with TemporaryDirectory() as d:
            path = Path(d) / "manifest.json"
            write_manifest(path, manifest)
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["model"], "unit-model")
        self.assertEqual(loaded["temperature"], 0.0)

    def test_resolve_step_tokens_prefers_provider_usage(self) -> None:
        tokens, source = resolve_step_tokens("hello world", {"total_tokens": 17})
        self.assertEqual(tokens, 17)
        self.assertEqual(source, "provider_usage")

    def test_resolve_step_tokens_falls_back_to_local_tokenizer(self) -> None:
        tokens, source = resolve_step_tokens("hello world", {})
        self.assertGreater(tokens, 0)
        self.assertEqual(source, tokenizer_id())


class ValueBoundRecallTests(unittest.TestCase):
    def test_label_checks_bind_to_observed_account_and_rsi(self) -> None:
        logs = [
            {
                "action": "account_summary",
                "observation": json.dumps(
                    {
                        "account": {
                            "balance": "100901.98",
                            "currency": "USD",
                            "openTradeCount": 0,
                        }
                    }
                ),
            },
            {
                "action": "get_rsi",
                "observation": json.dumps({"instrument": "EUR_USD", "rsi": 49.39}),
            },
        ]
        facts = extract_observed_facts(logs)
        self.assertEqual(facts["balance"], "100901.98")
        self.assertEqual(facts["currency"], "USD")
        self.assertEqual(facts["rsi"], ["49.39"])
        bound = bind_checks_to_observations(
            ["balance", "currency", "RSI", "EUR_USD", "open trade"], logs
        )
        self.assertIn("100901.98", bound)
        self.assertIn("USD", bound)
        self.assertIn("49.39", bound)
        self.assertIn("EUR_USD", bound)
        self.assertIn("open trade", bound)
        self.assertNotIn("0", bound)

    def test_word_only_report_fails_when_logs_supply_numeric_facts(self) -> None:
        logs = [
            {
                "action": "account_summary",
                "observation": json.dumps(
                    {
                        "account": {
                            "balance": "100901.98",
                            "currency": "USD",
                            "openTradeCount": 0,
                        }
                    }
                ),
            }
        ]
        words_only = "The account balance and currency were recorded."
        score = early_recall_score(words_only, "", ["balance", "currency"], logs=logs)
        self.assertLess(score, 1.0)
        with_values = "Balance 100901.98 USD."
        self.assertEqual(
            early_recall_score(with_values, "", ["balance", "currency"], logs=logs),
            1.0,
        )

    def test_success_checks_require_observed_rsi_in_the_report(self) -> None:
        logs = [
            {
                "action": "get_rsi",
                "observation": json.dumps({"instrument": "EUR_USD", "rsi": 42.1}),
            }
        ]
        score, passed, total = score_checks(
            "EUR_USD RSI is neutral. Open trades: none.",
            ["EUR_USD", "RSI", "open trade"],
            logs=logs,
        )
        self.assertEqual(total, 3)
        self.assertLess(score, 1.0)
        score_ok, passed_ok, _total = score_checks(
            "EUR_USD RSI 42.1. Open trades: none.",
            ["EUR_USD", "RSI", "open trade"],
            logs=logs,
        )
        self.assertEqual(score_ok, 1.0)
        self.assertEqual(passed_ok, 3)

    def test_repeated_rsi_keeps_the_first_reading_per_pair(self) -> None:
        logs = [
            {
                "action": "get_rsi",
                "observation": (
                    "Analyze pairs one at a time. "
                    + json.dumps({"instrument": "EUR_USD", "rsi": 44.72})
                ),
            },
            {
                "action": "get_rsi",
                "observation": json.dumps({"instrument": "EUR_USD", "rsi": 91.62}),
            },
            {
                "action": "get_rsi",
                "observation": json.dumps({"instrument": "GBP_USD", "rsi": 51.34}),
            },
            {
                "action": "analyze_pairs_and_trade",
                "observation": json.dumps(
                    {"instrument": "USD_JPY", "rsi": 12.0, "pairs_analyzed": 126}
                ),
            },
        ]
        facts = extract_observed_facts(logs)
        self.assertEqual(facts["rsi"], ["44.72", "51.34"])
        self.assertEqual(
            facts["rsi_readings"], [("EUR_USD", "44.72"), ("GBP_USD", "51.34")]
        )
        _score, passed, total = score_checks(
            "EUR_USD RSI=44.72; GBP_USD RSI=51.34",
            ["RSI"],
            logs=logs,
        )
        self.assertEqual((passed, total), (2, 2))

    def test_adjust_satisfies_a_hold_decision_check(self) -> None:
        score, passed, total = score_checks(
            "Portfolio decision: ADJUST. Candles were read.",
            ["HOLD"],
        )
        self.assertEqual((passed, total, score), (1, 1, 1.0))
        missed, missed_passed, missed_total = score_checks(
            "The audit is still in progress.",
            ["HOLD"],
        )
        self.assertEqual((missed_passed, missed_total), (0, 1))
        self.assertLess(missed, 1.0)

    def test_without_logs_label_checks_remain_substring_matches(self) -> None:
        score = early_recall_score(
            "restated the balance and currency", "", ["balance", "currency"]
        )
        self.assertEqual(score, 1.0)


class ForexEvalManifestTests(unittest.TestCase):
    def test_forex_evaluation_writes_protocol_fields(self) -> None:
        from baham.forex_evaluation import run_forex_evaluation
        from baham.models import Architecture, BudgetRegime

        def fake_run_forex_task(*_args, **_kwargs):
            from baham.agents.forex import ForexAgentResult

            return ForexAgentResult(
                agent_type="forex",
                goal="g",
                architecture="baham",
                budget_regime="balanced",
                success=True,
                final_answer="ok",
                steps=1,
                token_cost=10,
                task_id="t",
                delayed_recall_success=1.0,
            )

        with TemporaryDirectory() as d:
            tasks = Path(d) / "tasks.jsonl"
            tasks.write_text(
                json.dumps(
                    {
                        "task_id": "t",
                        "goal": "g",
                        "success_checks": ["RSI"],
                        "early_checks": ["balance"],
                        "max_steps": 4,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out = Path(d) / "eval"
            with patch(
                "baham.forex_evaluation.run_forex_task", side_effect=fake_run_forex_task
            ):
                run_forex_evaluation(
                    tasks,
                    out,
                    architectures=[Architecture.BAHAM],
                    budget_regimes=[BudgetRegime.BALANCED],
                    model="unit-model",
                    seeds=[0, 1],
                )
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["kind"], "long_horizon_forex_eval")
        self.assertEqual(manifest["model"], "unit-model")
        self.assertEqual(manifest["temperature"], 0.0)
        self.assertEqual(manifest["seeds"], [0, 1])
        self.assertIn("tokenizer", manifest)
        self.assertIn("prompt_sha256", manifest)
        self.assertEqual(manifest["prompt_template"], "forex_system_prompt")


if __name__ == "__main__":
    unittest.main()
