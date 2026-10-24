# Thesis submission checklist (prepared 2026-10-22)

Deliverable: `~/Documents/BA-HAM_Thesis_UG_SUBMISSION_20261022.docx`, built from `thesis/THESIS_UG.md` at the commit that adds this file.

## Must do before submitting

1. **Supervisor approval.** Share the document with Prof. Isaac Wiafe. Point out the three things that changed since earlier drafts:
   - the live results were corrected after an audit (Section 4.4);
   - the headline is now "reliable savings with perfect recall at comparable success" (Sections 4.2.6 and 4.16);
   - a new measurement of baseline fidelity (Section 4.5).
2. **AI-use disclosure.** Check the University of Ghana and School of Graduate Studies policy on generative-AI assistance, then add a statement worded to that policy. A draft is below. The Declaration says the thesis is "my own original research"; make sure that statement and the disclosure are consistent under the policy.
3. **Co-supervisor block** (Declaration). Fill it in, or delete the block if there is no co-supervisor.
4. **Signatures and dates** in the Declaration.
5. **In Word:** select all and press F9, choosing "update entire table", to build the table of contents, list of figures and list of tables. Then check page numbering, margins and fonts against the School of Graduate Studies format.
6. **Similarity check** (Turnitin or the department's equivalent), if your department requires it before submission.

## Decisions for the author before submission (added 2026-10-23)

1. **Literature search description (Section 2.1).** The new paragraph says the literature was found by searching the ACL Anthology, arXiv and the NeurIPS, ICML, ICLR and AAAI proceedings (2017 to 2026), then following citations from the surveys and the baseline papers. Confirm this matches what you did, and correct it if not.
2. **Title.** An examiner suggested that "hierarchical" overstates what the evidence supports. The result rests on a bounded window plus a budgeted fact index and an action ledger. Discuss with your supervisor whether to keep the registered title.
3. **Objectives (done 2026-10-23).** The eight objectives were merged into six. The design and implementation objectives (old 2 and 3) are now one, and so are evaluation and fair comparison (old 4 and 8). Table 1.1 is updated to match, and RQ1 to RQ3 are mapped to the three questions of Section 1.2. Show the revised list (Section 1.4.2) to your supervisor.
4. **Withdrawn prototype numbers.** The thesis no longer mentions the withdrawn figures: the "<3.4%" weight sensitivity and the earlier three-way table. Tell your supervisor about the change in your cover note; the details are below.

## Resolved: claims that had no stored artefact (2026-10-22)

All four were checked against the current code. The results are in `docs/results/store_claims.md` and can be reproduced with `scripts/regenerate_store_claims.py`.

- **Table A.4 (formerly Table 4.21), the three-way store comparison.** The old prototype numbers could not be reproduced and were replaced. The regenerated table shows legacy HiAgent slightly *more* successful than BA-HAM on the store (0.9815 against 0.9630) at about seven times the tokens. The thesis text is updated to match, and states that the old numbers were withdrawn.
- **Section 4.10, weight sensitivity.** The "<3.4%" figure could not be reproduced. A ±20% perturbation of every weight changes nothing (0.00%), because the utility score is never computed on the main path. The thesis now reports this and withdraws the old figure.
- **Section 3.5.2, utility-ranking reach.** A full count over the ten-seed matrix found 0 of 5,790 retrieval calls reach the scoring loop. This replaces the audit's figure of 1,158.
- **Section 4.9, "trained on seeds 0–11".** Confirmed. The 12 training tasks use task seeds 0–11 (`rl/tasks.py`: `seed + i`); the manifest records only the base seed.

The IEEE manuscript (`manuscript/main.tex`) still carries the withdrawn three-way and weight-sensitivity numbers. Correct it before any paper submission.

## Prepared, for reference

- Student ID 22424693 and the date (October 2026) are on the title page.
- Degree wording follows the template: "Master of Science in Computer Science".
- All section and table cross-references resolve (validated by script). Chapter 4 tables 4.1–4.24 are sequential.
- Every in-text citation is in the reference list, and every reference is cited.
- **References follow APA 7th edition** (updated 2026-10-22):
  - All 66 entries were checked against primary records (Crossref, arXiv, ACL Anthology, NeurIPS, PMLR, ICLR and AAAI proceedings). Each has full author lists (up to 20; for 21 or more, the first 19, an ellipsis and the last author), sentence-case titles, and a DOI or official URL.
  - The Word builder sets a 0.5-inch hanging indent.
  - In-text citations follow APA 8.20: initials where first authors share a surname (L. Wang, Z. Z. Wang, G. Wang; A. Yang, J. Yang; Q. Zhang, Z. Zhang), and a second author to separate the two Yao et al. (2023) papers. Multiple citations are alphabetical.
  - Tree of Thoughts (Yao, Yu, et al., 2023) was cited but missing from the list; it is restored.
  - Corrections from the published records: REALM's title has no "REALM:" prefix; HiAgent's title ends "large language model"; FinMem (2024) is the AAAI Symposium Series paper; agentic plan caching appeared at NeurIPS 2025.
  - Preprints kept as consulted, although published versions now exist. Consider switching before submission if your supervisor prefers peer-reviewed versions:
    - Kapoor et al. (TMLR 2025)
    - Mem0 (ECAI 2025)
    - A-MEM (NeurIPS 2025)
    - Agent workflow memory (ICML 2025)
    - Z. Zhang et al.'s memory survey (ACM TOIS 2025)
- Abstract: 300 words, in the template's structured form (Context, Aim, Method, Result, Conclusion).
- Academic register (2026-10-22):
  - The body prose was revised for academic tone: em dashes removed, run-in labels and bold-lead lists turned into connected paragraphs, rhetorical flourishes removed.
  - A script confirmed that every number, citation, cross-reference, table, heading and inline path is unchanged. Two independent reviews checked that no claim became stronger or weaker and that no caveat was lost.
- Test suite: 440 pass. One known failure: a store table's numbers differ on Python 3.12 only (Limitation 14).
- Third round of corrections (2026-10-23):
  - **Moved:** the first registered run to Appendix A.1. Its verdicts are summarised in Section 4.11 and enter the answer to RQ1.
  - **Added:** a per-regime store analysis (Table 4.12; `scripts/store_per_regime.py`), which shows that the budget regime moves BA-HAM's operating point on the store. Regime control was not tested live (Limitation 12).
  - **Aligned:** Section 1.2's questions with RQ1 to RQ3.
  - **Table 4.7:** gained the success intervals for all nine comparisons.
  - **Fixed:** the examiner's eight inconsistencies (held-out instances, Figure 3.2 temperature, knockout seeds, Table 2.1 gates, the τ-bench citation, mock-client wording, and the direction of the fidelity effect).
- Examiner corrections (2026-10-23):
  - **Added:** a formal objective (Section 3.5.1); a design-science framework (Figure 3.1); an architecture figure (Figure 3.2); an objectives-to-research-questions table (Table 1.1); a table of the registered runs (Table 3.3); a forest plot and a cost–success plot (Figures 4.1 and 4.2); a retrospective power analysis; run-to-run variability (`scripts/baham_run_to_run.py`).
  - **Moved:** superseded results to Appendix A, and repository paths to an artefact index (Appendix B).
  - **Condensed:** the body to about 23,000 words.
  - **References:** five verified references added on memory benchmarks, observation masking and non-inferiority, and three preprints updated to their published versions.

## Draft AI-use disclosure (adapt to the university's policy)

> **Use of generative AI.** This research made substantial use of an AI coding and research assistant (Claude, developed by Anthropic). Under the author's direction, the assistant:
> - implemented and tested much of the software, including the paper-faithful baselines and the analysis code;
> - ran and monitored the experiments;
> - carried out automated audits of the baselines and of the thesis;
> - conducted literature searches;
> - drafted and revised text.
>
> The author defined the research questions, made the design and analysis decisions, approved every pre-registration before its run, and reviewed the results and the text. The author takes full responsibility for the content of this thesis. All empirical results come from runs whose code, registrations, logs and outputs are preserved in the project repository.
