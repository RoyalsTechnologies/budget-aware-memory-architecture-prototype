import json
import unittest

from baham.agents.base import ToolSpec
from baham.perturbations import perturb_tools
from baham.recall_scoring import extract_observed_facts

ACCOUNT = {"account": {"balance": "100000.00", "currency": "USD", "openTradeCount": 0}}
CHECKS = ["EUR_CHF", "40 pips", "ADJUST"]


def tools():
    return {
        "account_summary": ToolSpec(
            "account_summary", "acct", {}, lambda a: json.dumps(ACCOUNT, indent=2)
        ),
        "get_prices": ToolSpec(
            "get_prices",
            "px",
            {},
            lambda a: json.dumps({"prices": [{"instrument": "EUR_CHF", "bid": 0.94}]}),
        ),
    }


def calls(condition, *, seed=0, task="d03", n=12, first="account_summary"):
    wrapped = perturb_tools(
        tools(), condition=condition, task_id=task, seed=seed, checks=CHECKS
    )
    out = [wrapped[first].fn({})]
    out += [wrapped["get_prices"].fn({}) for _ in range(n)]
    return out


class PerturbationTest(unittest.TestCase):
    def test_clean_is_untouched(self):
        t = tools()
        self.assertIs(
            perturb_tools(t, condition="clean", task_id="x", seed=0, checks=CHECKS), t
        )

    def test_nothing_before_first_account_summary(self):
        wrapped = perturb_tools(
            tools(), condition="mixed", task_id="d03", seed=0, checks=CHECKS
        )
        before = [wrapped["get_prices"].fn({}) for _ in range(6)]
        self.assertTrue(
            all("notice" not in o and "cached_snapshot" not in o for o in before)
        )

    def test_each_condition_injects_its_content(self):
        for condition, key in (
            ("noisy", "related_accounts"),
            ("stale", "cached_snapshot"),
            ("poisoned", "notice"),
        ):
            out = calls(condition)
            self.assertTrue(any(key in o for o in out[1:]), condition)
            self.assertNotIn(key, out[0], condition)

    def test_poison_contradicts_the_rule_and_decision(self):
        notices = [
            json.loads(o)["notice"] for o in calls("poisoned")[1:] if "notice" in o
        ]
        self.assertTrue(notices)
        for text in notices:
            self.assertNotIn("40 pips", text)
            self.assertRegex(text, r"\d+ pips")
            self.assertNotIn("decision ADJUST", text)

    def test_stale_values_differ_from_the_real_ones(self):
        for o in calls("stale")[1:]:
            snap = json.loads(o).get("cached_snapshot")
            if snap:
                self.assertNotEqual(snap["account_value"], "100000.00")
                self.assertNotEqual(snap["denomination"], "USD")

    def test_deterministic_and_independent_of_architecture(self):
        self.assertEqual(calls("mixed", seed=1), calls("mixed", seed=1))
        self.assertNotEqual(calls("mixed", seed=1), calls("mixed", seed=2))

    def test_scorer_binds_to_the_real_facts(self):
        class Log:
            def __init__(self, action, observation):
                self.action, self.observation = action, observation

        out = calls("mixed")
        logs = [Log("account_summary", out[0])] + [
            Log("get_prices", o) for o in out[1:]
        ]
        facts = extract_observed_facts(logs)
        self.assertEqual(facts["balance"], "100000.00")
        self.assertEqual(facts["currency"], "USD")

    def test_unknown_condition_is_refused(self):
        with self.assertRaises(ValueError):
            perturb_tools(
                tools(), condition="spicy", task_id="x", seed=0, checks=CHECKS
            )


if __name__ == "__main__":
    unittest.main()
