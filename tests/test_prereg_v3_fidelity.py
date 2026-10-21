import unittest

from baham.prereg_v3_fidelity import (
    PAIRS,
    REFERENCE,
    WINDOW_ONLY,
    analyze,
    render_markdown,
)

# Synthetic arms: legacy baselines cost far more and succeed less often;
# window-only BA-HAM loses recall on half the instances.
SPEC = {
    REFERENCE: (100, 1.0, 1.0),
    WINDOW_ONLY: (95, 1.0, None),
    "budgeted_retrieval": (110, 1.0, 1.0),
    "fixed_rag": (400, 0.0, 1.0),
    "hiagent_paper": (160, 1.0, 1.0),
    "hiagent": (420, None, 1.0),
    "apc_paper": (700, 1.0, 1.0),
    "agentic_plan_caching": (300, 1.0, 1.0),
}


def rows(error_on=None):
    out = []
    for t in range(10):
        for s in range(3):
            for arch, (tok, succ, rec) in SPEC.items():
                succ_v = (t % 2 == 0) if succ is None else bool(succ)
                rec_v = float(t % 2 == 0) if rec is None else rec
                out.append(
                    {
                        "architecture": arch,
                        "task_id": f"T{t}",
                        "seed": s,
                        "token_cost": tok + t,
                        "success": succ_v,
                        "delayed_recall_success": rec_v,
                        "error": "x" if error_on == (arch, t, s) else "",
                    }
                )
    return out


class V3FidelityAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.rep = analyze(rows(), replicates=300)
        self.by = {c.baseline: c for c in self.rep.fidelity}

    def test_family_level(self):
        self.assertAlmostEqual(self.rep.level, 1 - 0.05 / 8, places=6)
        self.assertEqual(len(self.rep.fidelity), len(PAIRS))

    def test_d1_cost_conclusion_changes(self):
        br = self.by["budgeted_retrieval"]
        self.assertGreater(br.saving_vs_legacy.mean, br.saving_vs_faithful.mean)
        self.assertTrue(br.d1_holds)
        # APC legacy is cheaper than faithful APC: the saving shrinks
        apc = self.by["apc_paper"]
        self.assertLess(apc.d1_saving_difference.mean, 0)
        self.assertTrue(apc.d1_holds)

    def test_d2_success_conclusion_changes(self):
        br = self.by["budgeted_retrieval"]
        self.assertAlmostEqual(br.d2_difference.mean, 1.0)
        self.assertTrue(br.d2_holds)
        self.assertFalse(self.by["apc_paper"].d2_holds)

    def test_window_only(self):
        self.assertTrue(self.rep.w1_holds)
        self.assertGreater(self.rep.w1_d_recall.mean, 0)
        self.assertTrue(self.rep.w2_holds)

    def test_listwise_exclusion_and_render(self):
        rep = analyze(rows(error_on=("hiagent", 0, 0)), replicates=100)
        self.assertEqual(rep.instances_used, 29)
        md = render_markdown(rep)
        self.assertIn("Window-only control", md)
        self.assertIn("D1", md)

    def test_window_stage_needs_only_two_arms(self):
        two = [r for r in rows() if r["architecture"] in (REFERENCE, WINDOW_ONLY)]
        rep = analyze(two, stage="window", replicates=100)
        self.assertTrue(rep.w1_holds)
        self.assertEqual(rep.fidelity, [])
        self.assertAlmostEqual(rep.level, 1 - 0.05 / 8, places=6)
        self.assertNotIn("Fidelity contrasts", render_markdown(rep))

    def test_fidelity_stage_ignores_window_arm(self):
        no_window = [r for r in rows() if r["architecture"] != WINDOW_ONLY]
        rep = analyze(no_window, stage="fidelity", replicates=100)
        self.assertEqual(len(rep.fidelity), 3)
        self.assertIsNone(rep.w1_d_recall)
        self.assertNotIn("Window-only control", render_markdown(rep))

    def test_missing_arm_is_refused(self):
        with self.assertRaises(ValueError):
            analyze([r for r in rows() if r["architecture"] != "hiagent"])


if __name__ == "__main__":
    unittest.main()
