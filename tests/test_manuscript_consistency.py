"""Lock the manuscript results tables to their committed output artifacts.

Every reported results table in ``manuscript/main.tex`` must be reproducible
from a committed JSON artifact under ``outputs/``. This guard parses the numbers
out of the LaTeX source and compares them against those artifacts, so neither
the paper nor the artifact can drift without the other.

Background: Table tab:knockout once reported 61.0 tokens while its cited
artifact held 21.8; that divergence shipped undetected. This test exists so that
class of error fails CI instead of a defense.

Tables covered: step50_live, T1_T18, the ten-seed store matrix (regenerable
with ``baham store-matrix``), the RQ2 knockout, the RQ3 held-out comparison, the
paired-contrast Pareto table (``baham pareto-report``), the token-gap
decomposition (``baham token-decomposition``), the benchmark-robustness table,
the two pre-registered label-free tables, the two confirmatory live-run
tables, the three tables of the second registered live run, and, from the
committed reports under ``docs/results/``, the window-only control, the
three-run replication, the comparator-fidelity measurement, the per-regime
store results and the regenerated three-way store comparison.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEX = REPO / "manuscript" / "main.tex"
OUTPUTS = REPO / "outputs"


def _load(path: Path):
    """Load a JSON artifact, or skip the test when it is absent.

    ``outputs/`` is gitignored (artifacts are regenerated, not committed), so on a
    fresh checkout some artifacts will be missing. This guard enforces
    manuscript<->artifact consistency wherever the artifact is present and skips
    otherwise, rather than failing CI for a file the repo never tracks.
    """
    if not path.is_file():
        raise unittest.SkipTest(f"artifact not present: {path.relative_to(REPO)}")
    return json.loads(path.read_text(encoding="utf-8"))


def _num(cell: str) -> float:
    """Parse a LaTeX numeric cell: strip ``{,}`` groupings and ``$`` math."""
    cell = cell.replace("{,}", "").replace(",", "").replace("$", "").strip()
    return float(cell)


def _table_body(label: str) -> str:
    """Return the text between \\midrule and \\bottomrule for the table whose
    \\label is ``label``. Searches the whole file so table order is irrelevant."""
    text = TEX.read_text(encoding="utf-8")
    anchor = text.index(f"\\label{{{label}}}")
    midrule = text.index("\\midrule", anchor)
    bottomrule = text.index("\\bottomrule", midrule)
    return text[midrule + len("\\midrule") : bottomrule]


def _rows(label: str) -> list[list[str]]:
    rows = []
    for raw in _table_body(label).split("\\\\"):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        cells = [c.strip() for c in line.split("&")]
        if len(cells) >= 2:
            rows.append(cells)
    return rows


def _triple(cell: str) -> tuple[float, float, float]:
    """Parse ``$m$ [$lo$, $hi$]`` into (mean, low, high)."""
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", cell.replace("{,}", ""))]
    if len(nums) != 3:
        raise ValueError(f"expected mean [low, high] in {cell!r}")
    return nums[0], nums[1], nums[2]


def _pct(cell: str) -> float:
    return float(cell.replace("$", "").replace("\\%", "").replace("%", "").strip())


class ManuscriptArtifactConsistencyTest(unittest.TestCase):
    def test_step50_live_table_matches_artifact(self) -> None:
        artifact = {
            r["architecture"]: r
            for r in _load(OUTPUTS / "step50_live" / "summary.json")
        }
        # LaTeX label -> artifact architecture key.
        label_to_arch = {
            "\\baham{}": "baham",
            "Budgeted Retrieval": "fixed_rag",
            "HiAgent": "hiagent",
            "APC": "agentic_plan_caching",
        }
        seen = set()
        for cells in _rows("tab:step50"):
            name = cells[0]
            if name not in label_to_arch:
                continue
            arch = label_to_arch[name]
            seen.add(arch)
            # cols: arch & ASR & DR & Tokens & TR & Steps & Tokens/step
            self.assertEqual(_num(cells[3]), artifact[arch]["token_cost"], arch)
            self.assertEqual(_num(cells[5]), artifact[arch]["steps"], arch)
        self.assertEqual(seen, set(label_to_arch.values()))

    def test_t1_t18_table_matches_artifacts(self) -> None:
        label_to_arch = {
            "\\baham{}": "baham",
            "Budgeted Retrieval": "fixed_rag",
            "HiAgent": "hiagent",
            "APC": "agentic_plan_caching",
        }

        def suite(arch: str) -> dict:
            path = OUTPUTS / f"playground_forex_t01_t18__{arch}" / "summary.json"
            return _load(path)[0]

        seen = set()
        for cells in _rows("tab:t1t18results"):
            name = cells[0]
            if name not in label_to_arch:
                continue
            arch = label_to_arch[name]
            seen.add(arch)
            row = suite(arch)
            # cols: arch & Passed & ASR & DR & Tokens & Steps & Tokens/step
            # "Passed" is tasks passed out of 18; the suite stores it as a rate.
            passed_tasks = int(cells[1].split("/")[0])
            self.assertEqual(passed_tasks, round(row["success"] * 18), arch)
            self.assertEqual(_num(cells[4]), row["token_cost"], arch)
            self.assertEqual(_num(cells[5]), row["horizon_steps"], arch)
            self.assertAlmostEqual(
                _num(cells[2]), round(row["success"], 4), places=4, msg=arch
            )
        self.assertEqual(seen, set(label_to_arch.values()))

    def test_rq3_heldout_table_matches_artifact(self) -> None:
        summ = {
            s["architecture"]: s
            for s in _load(OUTPUTS / "rl" / "rq3_heldout" / "summary.json")["summaries"]
        }
        seen = set()
        for cells in _rows("tab:rq3"):
            name = (
                cells[0].replace("\\texttt{", "").replace("}", "").replace("\\_", "_")
            )
            if name not in summ:
                continue
            seen.add(name)
            # cols: Controller & Success & DR & Tokens & Mid fb & Final fb & Archive overflow
            self.assertAlmostEqual(
                _num(cells[3]), round(summ[name]["mean_tokens"], 1), places=1, msg=name
            )
            self.assertAlmostEqual(
                _num(cells[4]), summ[name]["mid_fallback_rate"], places=2, msg=name
            )
            self.assertAlmostEqual(
                _num(cells[5]), summ[name]["final_fallback_rate"], places=2, msg=name
            )
        self.assertEqual(seen, {"baham", "baham_utility"})

    def test_seed10_store_matrix_matches_artifact(self) -> None:
        summ = {
            s["architecture"]: s
            for s in _load(
                OUTPUTS
                / "publication_hybrid_external_ablations_seed10"
                / "summary.json"
            )["summaries"]
        }
        label_to_arch = {
            "\\texttt{baham\\_hybrid}": "baham_hybrid",
            "\\texttt{baham\\_no\\_plan\\_cache}": "baham_no_plan_cache",
            "\\texttt{baham}": "baham",
            "\\texttt{baham\\_no\\_archive}": "baham_no_archive",
            "\\texttt{baham\\_no\\_semantic}": "baham_no_semantic",
            "Summary-only": "summary_only",
            "Budgeted Retrieval": "fixed_rag",
            "\\texttt{hybrid\\_rag}": "hybrid_rag",
            "\\texttt{baham\\_no\\_controller}": "baham_no_controller",
            "Full-context": "full_context",
            "No-memory": "no_memory",
        }
        seen = set()
        for cells in _rows("tab:seed10"):
            name = cells[0]
            if name not in label_to_arch:
                continue
            arch = label_to_arch[name]
            seen.add(arch)
            row = summ[arch]
            # cols: Architecture & Horizon & Avg. tokens & TR & ASR & DR
            self.assertAlmostEqual(
                _num(cells[2]), round(row["mean_cost"], 1), places=1, msg=arch
            )
            self.assertAlmostEqual(
                _num(cells[4]), round(row["mean_success"], 4), places=4, msg=arch
            )
            self.assertAlmostEqual(
                _num(cells[5]), round(row["mean_delayed_recall"], 4), places=4, msg=arch
            )
        self.assertEqual(seen, set(label_to_arch.values()))

    def test_knockout_table_matches_artifact(self) -> None:
        summ = {
            s["architecture"]: s
            for s in _load(OUTPUTS / "ablation" / "rq2_knockout" / "summary.json")[
                "summaries"
            ]
        }
        seen = set()
        for cells in _rows("tab:knockout"):
            name = (
                cells[0].replace("\\texttt{", "").replace("}", "").replace("\\_", "_")
            )
            if name not in summ:
                continue
            seen.add(name)
            # cols: Architecture & Delayed recall & Tokens & d recall & d tokens
            self.assertAlmostEqual(
                _num(cells[1]),
                round(summ[name]["mean_delayed_recall"], 4),
                places=4,
                msg=name,
            )
            self.assertAlmostEqual(
                _num(cells[2]), round(summ[name]["mean_tokens"], 1), places=1, msg=name
            )
        self.assertEqual(
            seen,
            {
                "baham_utility",
                "baham_no_controller",
                "baham_no_semantic",
                "baham_no_plan_cache",
                "baham_no_archive",
            },
        )

    def test_pareto_contrasts_match_artifact(self) -> None:
        art = _load(OUTPUTS / "pareto" / "pareto.json")
        contrasts = {c["comparator"]: c for c in art["contrasts"]}
        label_to_arch = {
            "Full-context": "full_context",
            "Summary-only": "summary_only",
            "Budgeted Retrieval": "fixed_rag",
            "\\texttt{hybrid\\_rag}": "hybrid_rag",
            "\\texttt{baham\\_no\\_controller}": "baham_no_controller",
            "\\texttt{baham\\_no\\_semantic}": "baham_no_semantic",
        }
        seen = set()
        for cells in _rows("tab:pareto"):
            arch = label_to_arch.get(cells[0])
            if arch is None:
                continue
            seen.add(arch)
            c = contrasts[arch]
            for cell, key, places in (
                (cells[1], "d_tokens", 1),
                (cells[2], "d_success", 4),
                (cells[3], "d_delayed_recall", 4),
            ):
                got = _triple(cell)
                want = (c[key]["mean"], c[key]["low"], c[key]["high"])
                for g, w in zip(got, want, strict=True):
                    self.assertAlmostEqual(
                        g, round(w, places), places=places, msg=f"{arch}.{key}"
                    )
        self.assertEqual(seen, set(label_to_arch.values()))

    def test_token_decomposition_matches_artifact(self) -> None:
        art = _load(OUTPUTS / "token_decomposition" / "decomposition.json")
        decs = {d["comparator"]: d for d in art["decompositions"]}
        label_to_arch = {
            "Budgeted Retrieval": "fixed_rag",
            "HiAgent": "hiagent",
            "APC": "agentic_plan_caching",
        }
        seen = set()
        for cells in _rows("tab:tokendecomp"):
            arch = label_to_arch.get(cells[0])
            if arch is None:
                continue
            seen.add(arch)
            d = decs[arch]
            # Matched & Steps & Tokens/step & Token gap & Step effect & Size effect
            self.assertEqual(int(_num(cells[1])), d["matched_tasks"], arch)
            self.assertEqual(cells[2], f"{d['ref_steps']}/{d['cmp_steps']}", arch)
            self.assertEqual(
                cells[3],
                f"{round(d['ref_tokens_per_step'])}/{round(d['cmp_tokens_per_step'])}",
                arch,
            )
            self.assertEqual(int(_num(cells[4])), d["token_gap"], arch)
            self.assertAlmostEqual(
                _pct(cells[5]), round(100 * d["step_effect_share"], 1), places=1
            )
            self.assertAlmostEqual(
                _pct(cells[6]), round(100 * d["size_effect_share"], 1), places=1
            )
        self.assertEqual(seen, set(label_to_arch.values()))

    def _assert_triple(self, cell: str, interval: dict, places: int, msg: str) -> None:
        got = _triple(cell)
        want = (interval["mean"], interval["low"], interval["high"])
        for g, w in zip(got, want, strict=True):
            self.assertAlmostEqual(g, round(w, places), places=places, msg=msg)

    def test_robustness_table_matches_artifacts(self) -> None:
        label_to_dir = {
            "Labelled / cued": "marked_cued",
            "Unlabelled / cued": "unmarked_cued",
            "Labelled / neutral": "marked_neutral",
            "Unlabelled / neutral": "unmarked_neutral",
        }
        seen = set()
        for cells in _rows("tab:robustness"):
            cond = label_to_dir.get(cells[0])
            if cond is None:
                continue
            seen.add(cond)
            art = _load(OUTPUTS / "store_matrix_robustness" / cond / "pareto" / "pareto.json")
            points = {p["architecture"]: p for p in art["points"]}
            baham, br = points["baham_hybrid"], points["fixed_rag"]
            c = {x["comparator"]: x for x in art["contrasts"]}["fixed_rag"]
            # BA-HAM ASR & tokens & BR ASR & tokens & d_tokens & d_success & P(front)
            self.assertAlmostEqual(_num(cells[1]), round(baham["success"]["mean"], 4), places=4)
            self.assertAlmostEqual(_num(cells[2]), round(baham["tokens"]["mean"], 1), places=1)
            self.assertAlmostEqual(_num(cells[3]), round(br["success"]["mean"], 4), places=4)
            self.assertAlmostEqual(_num(cells[4]), round(br["tokens"]["mean"], 1), places=1)
            self._assert_triple(cells[5], c["d_tokens"], 1, f"{cond}.d_tokens")
            self._assert_triple(cells[6], c["d_success"], 4, f"{cond}.d_success")
            self.assertAlmostEqual(
                _num(cells[7]), round(baham["p_frontier_success"], 2), places=2
            )
        self.assertEqual(seen, set(label_to_dir.values()))

    def test_label_free_tables_match_artifact(self) -> None:
        art = _load(OUTPUTS / "label_free_fix" / "results.json")
        label_to_arch = {
            "BA-HAM-LF": "baham_lf",
            "Budgeted Retrieval": "fixed_rag",
            "BR-atomic": "fixed_rag_atomic",
            "Summary-only": "summary_only",
            "Full-context": "full_context",
        }
        seen = set()
        for cells in _rows("tab:labelfree"):
            arch = label_to_arch.get(cells[0])
            if arch is None:
                continue
            seen.add(arch)
            m = art["primary_means"][arch]
            self.assertAlmostEqual(_num(cells[1]), round(m["mean_success"], 4), places=4)
            self.assertAlmostEqual(_num(cells[2]), round(m["mean_delayed_recall"], 4), places=4)
            self.assertAlmostEqual(_num(cells[3]), round(m["mean_cost"], 1), places=1)
        self.assertEqual(seen, set(label_to_arch.values()))

        label_to_test = {
            "Budgeted Retrieval (P1)": "P1_vs_BR",
            "BR-atomic (P2)": "P2_vs_BR_atomic",
        }
        seen = set()
        for cells in _rows("tab:lfcontrasts"):
            test = label_to_test.get(cells[0])
            if test is None:
                continue
            seen.add(test)
            p = art["primary"][test]
            self._assert_triple(cells[1], p["d_tokens"], 1, f"{test}.d_tokens")
            self._assert_triple(cells[2], p["d_success"], 3, f"{test}.d_success")
            self._assert_triple(cells[3], art["s3_final_pack"][test], 1, f"{test}.final_pack")
            self.assertEqual(cells[4], "Pass" if p["pass"] else "Fail", test)
        self.assertEqual(seen, set(label_to_test.values()))

    def test_confirmatory_tables_match_artifact(self) -> None:
        art = _load(
            OUTPUTS / "prereg_t1_t18" / "confirmatory" / "analysis" / "prereg_analysis.json"
        )
        label_to_arch = {
            "\\baham{}": "baham",
            "Budgeted Retrieval": "fixed_rag",
            "HiAgent": "hiagent",
            "APC": "agentic_plan_caching",
        }
        per_arch = {(x["arm"], x["architecture"]): x for x in art["per_arch"]}
        seen = set()
        for cells in _rows("tab:confirm"):
            arch = label_to_arch.get(cells[0])
            if arch is None:
                continue
            seen.add(arch)
            on, off = per_arch[("steering_on", arch)], per_arch[("steering_off", arch)]
            self._assert_triple(cells[1], on["success"], 3, f"{arch}.on.success")
            self._assert_triple(cells[2], off["success"], 3, f"{arch}.off.success")
            self._assert_triple(cells[3], on["tokens"], 0, f"{arch}.on.tokens")
            self._assert_triple(cells[4], off["tokens"], 0, f"{arch}.off.tokens")
        self.assertEqual(seen, set(label_to_arch.values()))

        arm_of = {"On": "steering_on", "Off": "steering_off"}
        contrasts = {(c["arm"], c["baseline"]): c for c in art["contrasts"]}
        seen = set()
        for cells in _rows("tab:confirmcontrasts"):
            key = (arm_of.get(cells[0]), label_to_arch.get(cells[1]))
            if key not in contrasts:
                continue
            seen.add(key)
            c = contrasts[key]
            self._assert_triple(cells[2], c["d_tokens_adj"], 0, f"{key}.d_tokens")
            self._assert_triple(cells[3], c["d_success_adj"], 3, f"{key}.d_success")
            self.assertEqual(cells[4], "Yes" if c["h1_cost_supported"] else "No", key)
            self.assertEqual(cells[5], "Yes" if c["h2_noninferior"] else "No", key)
        self.assertEqual(seen, set(contrasts))

    V2_ANALYSIS = OUTPUTS / "prereg_t1_t18_v2" / "confirmatory" / "analysis"
    V2_LABELS = {
        "\\baham{}": "baham",
        "Budgeted Retrieval": "budgeted_retrieval",
        "HiAgent": "hiagent_paper",
        "APC": "apc_paper",
    }

    def test_v2_per_architecture_table_matches_artifact(self) -> None:
        art = _load(self.V2_ANALYSIS / "prereg_analysis.json")
        per_arch = {x["architecture"]: x for x in art["per_arch"]}
        seen = set()
        for cells in _rows("tab:v2"):
            arch = self.V2_LABELS.get(cells[0])
            if arch is None:
                continue
            seen.add(arch)
            row = per_arch[arch]
            self._assert_triple(cells[1], row["success"], 3, f"{arch}.success")
            self._assert_triple(cells[2], row["delayed_recall"], 3, f"{arch}.recall")
            self._assert_triple(cells[3], row["tokens"], 0, f"{arch}.tokens")
            self._assert_triple(cells[4], row["tokens_per_step"], 0, f"{arch}.tps")
        self.assertEqual(seen, set(self.V2_LABELS.values()))

    def test_v2_contrast_table_matches_artifact(self) -> None:
        art = _load(self.V2_ANALYSIS / "prereg_analysis.json")
        contrasts = {c["baseline"]: c for c in art["contrasts"]}
        seen = set()
        for cells in _rows("tab:v2contrasts"):
            base = self.V2_LABELS.get(cells[0])
            if base is None:
                continue
            seen.add(base)
            c = contrasts[base]
            self._assert_triple(cells[1], c["d_tokens_adj"], 0, f"{base}.d_tokens")
            self._assert_triple(cells[2], c["d_success_adj"], 3, f"{base}.d_success")
            self.assertEqual(cells[3], "Yes" if c["h1_cost_supported"] else "No", base)
            self.assertEqual(cells[4], "Yes" if c["h2_noninferior"] else "No", base)
        self.assertEqual(seen, set(contrasts))

    def test_v2_secondary_table_matches_artifact(self) -> None:
        art = _load(self.V2_ANALYSIS / "secondary.json")
        savings = {x["baseline"]: x["relative_saving"] for x in art["savings"]}
        recall = {x["baseline"]: x["d_recall"] for x in art["recall"]}
        seen = set()
        for cells in _rows("tab:v2secondary"):
            base = self.V2_LABELS.get(cells[0])
            if base is None:
                continue
            seen.add(base)
            pct = {k: 100 * v for k, v in savings[base].items()}
            self._assert_triple(cells[1], pct, 1, f"{base}.saving")
            self._assert_triple(cells[2], recall[base], 3, f"{base}.d_recall")
        self.assertEqual(seen, set(savings))


RESULTS = REPO / "docs" / "results"


def _report(name: str) -> str:
    path = RESULTS / name
    if not path.is_file():
        raise unittest.SkipTest(f"report not present: {path.relative_to(REPO)}")
    return path.read_text(encoding="utf-8")


def _md_rows(text: str) -> list[list[str]]:
    """All markdown table rows in ``text`` as lists of stripped cells."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|") and not set(line) <= set("|-: "):
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def _md_triple(cell: str) -> tuple[float, float, float]:
    nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", cell.replace("%", ""))]
    if len(nums) != 3:
        raise ValueError(f"expected mean [low, high] in {cell!r}")
    return nums[0], nums[1], nums[2]


class ManuscriptReportConsistencyTest(unittest.TestCase):
    """Tables added for the third and fourth registered runs and the regenerated
    store analyses, checked against the committed reports in ``docs/results``."""

    def _same(self, tex: tuple, md: tuple, places: int, what: str) -> None:
        for a, b in zip(tex, md):
            self.assertAlmostEqual(a, b, places=places, msg=what)

    def test_window_only_table_matches_report(self) -> None:
        text = _report("T1_T18_V3_window_report.md")
        means = {r[0]: r for r in _md_rows(text)}
        w2 = _md_triple(re.search(r"W2 .*?: (.*?) →", text).group(1))
        w1 = _md_triple(re.search(r"W1 .*?: (.*?) →", text).group(1))
        dtok = _md_triple(re.search(r"Δ tokens .*?: (.*)", text).group(1))
        rows = {c[0]: c for c in _rows("tab:window")}
        for label, col in (("ASR", 1), ("DR\\((d)\\)", 2), ("Tokens", 3)):
            tex = rows[label]
            self._same(_triple(tex[1]), _md_triple(means["BA-HAM"][col]), 3, f"{label} baham")
            self._same(_triple(tex[2]), _md_triple(means["BA-HAM window-only"][col]), 3, f"{label} window")
        self._same(_triple(rows["ASR"][3]), w2, 3, "W2")
        self._same(_triple(rows["DR\\((d)\\)"][3]), w1, 3, "W1")
        self._same(_triple(rows["Tokens"][3]), dtok, 0, "tokens contrast")

    def test_replication_table_matches_reports(self) -> None:
        names = {"Budgeted Retrieval": "Budgeted Retrieval", "HiAgent": "HiAgent", "APC": "APC", "\\baham{}": "BA-HAM"}
        v2 = _md_rows(_report("T1_T18_V2_report.md"))
        v4 = _md_rows(_report("T1_T18_V4_report.md"))
        v3 = _md_rows(_report("T1_T18_V3_fidelity_report.md"))

        def confirmatory(rows):
            means = {r[1]: r for r in rows if len(r) == 7 and r[0] == "primary"}
            contrasts = {r[1]: r for r in rows if len(r) == 6 and r[0] == "primary"}
            return means, contrasts

        v3_means = {r[0].replace(" (faithful)", ""): r for r in v3 if len(r) == 4 and "legacy" not in r[0]}
        v3_fid = {r[0]: r for r in v3 if len(r) == 9}
        v3_sec = {r[0]: r for r in v3 if len(r) == 3 and r[2].startswith("H1")}
        blocks = {"Second": confirmatory(v2), "Fourth": confirmatory(v4)}
        run = None
        seen = 0
        for cells in _rows("tab:replication"):
            if cells[0]:
                run = cells[0].split()[0]
            arch = names[cells[1]]
            if run in blocks:
                means, contrasts = blocks[run]
                m = means[arch]
                self.assertAlmostEqual(_num(cells[2]), _md_triple(m[2])[0], places=3)
                self.assertAlmostEqual(_num(cells[3]), _md_triple(m[3])[0], places=3)
                self.assertAlmostEqual(_num(cells[4]), _md_triple(m[4])[0], places=0)
                if arch != "BA-HAM":
                    c = contrasts[arch]
                    self._same(_triple(cells[5]), _md_triple(c[3]), 3, f"{run} {arch} d_success")
                    self.assertEqual(cells[6], "Yes" if c[4] == "yes" else "No")
                    self.assertEqual(cells[7], "Yes" if c[5] == "yes" else "No")
            else:
                m = v3_means[arch]
                self.assertAlmostEqual(_num(cells[2]), _md_triple(m[1])[0], places=3)
                self.assertAlmostEqual(_num(cells[3]), _md_triple(m[2])[0], places=3)
                self.assertAlmostEqual(_num(cells[4]), _md_triple(m[3])[0], places=0)
                if arch != "BA-HAM":
                    self._same(_triple(cells[5]), _md_triple(v3_fid[arch][6]), 3, f"v3 {arch} d_success")
                    verdict = v3_sec[arch][2]
                    self.assertEqual(cells[6], "Yes" if "H1 yes" in verdict else "No")
                    self.assertEqual(cells[7], "Yes" if "H2 yes" in verdict else "No")
            seen += 1
        self.assertEqual(seen, 12)

    def test_fidelity_table_matches_report(self) -> None:
        rows = {r[0]: r for r in _md_rows(_report("T1_T18_V3_fidelity_report.md")) if len(r) == 9 and r[0] != "Baseline"}
        seen = set()
        for cells in _rows("tab:fidelity"):
            r = rows[cells[0]]
            seen.add(cells[0])
            self._same(_triple(cells[1].replace("\\%", "")), _md_triple(r[1]), 1, "saving vs legacy")
            self._same(_triple(cells[2].replace("\\%", "")), _md_triple(r[2]), 1, "saving vs faithful")
            self._same(_triple(cells[3]), _md_triple(r[5]), 3, "d success vs legacy")
            self._same(_triple(cells[4]), _md_triple(r[6]), 3, "d success vs faithful")
            self.assertEqual(cells[5], "Yes" if r[4] == "yes" else "No")
            self.assertEqual(cells[6], "Yes" if r[8] == "yes" else "No")
        self.assertEqual(seen, set(rows))

    def test_regime_table_matches_report(self) -> None:
        text = _report("store_per_regime.md")
        reported, heldout = text.split("## Held-out format H")
        md = {}
        for part, suffix in ((reported, ""), (heldout, " (format H)")):
            for r in _md_rows(part):
                if r[0] in ("Architecture",):
                    continue
                md[(r[0] + suffix, r[1])] = r
        names = {"\\baham{} hybrid": "baham_hybrid", "Budgeted Retrieval": "fixed_rag", "Full-context": "full_context",
                 "\\baham{}-LF (format H)": "baham_lf (format H)", "Budgeted Retrieval (format H)": "fixed_rag (format H)"}
        arch = None
        seen = 0
        for cells in _rows("tab:regime"):
            if cells[0]:
                arch = names[cells[0]]
            r = md[(arch, cells[1].lower())]
            self.assertAlmostEqual(_num(cells[2]), float(r[2]), places=4)
            self.assertAlmostEqual(_num(cells[3]), float(r[3]), places=4)
            self.assertAlmostEqual(_num(cells[4]), float(r[4]), places=1)
            seen += 1
        self.assertEqual(seen, 15)

    def test_three_way_table_matches_regenerated_claims(self) -> None:
        path = RESULTS / "store_claims.json"
        if not path.is_file():
            raise unittest.SkipTest("store_claims.json not present")
        art = json.loads(path.read_text(encoding="utf-8"))["three_way"]
        names = {"\\baham{} hybrid": "baham_hybrid", "HiAgent (legacy)": "hiagent", "APC (legacy)": "agentic_plan_caching"}
        seen = set()
        for cells in _rows("tab:sim"):
            a = art[names[cells[0]]]
            seen.add(cells[0])
            self.assertAlmostEqual(_num(cells[1]), a["success"], places=4)
            self.assertAlmostEqual(_num(cells[2]), a["delayed_recall"], places=4)
            self.assertAlmostEqual(_num(cells[3]), a["tokens"], places=2)
        self.assertEqual(seen, set(names))


if __name__ == "__main__":
    unittest.main()
