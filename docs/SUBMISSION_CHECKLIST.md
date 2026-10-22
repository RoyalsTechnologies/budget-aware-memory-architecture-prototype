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

## Resolved: claims that had no stored artefact (2026-10-22)

All four were checked against the current code. The results are in `docs/results/store_claims.md` and can be reproduced with `scripts/regenerate_store_claims.py`.

- **Table 4.21, the three-way store comparison.** The old prototype numbers could not be reproduced and were replaced. The regenerated table shows legacy HiAgent slightly *more* successful than BA-HAM on the store (0.9815 against 0.9630) at about seven times the tokens. The thesis text is updated to match, and states that the old numbers were withdrawn.
- **Section 4.11, weight sensitivity.** The "<3.4%" figure could not be reproduced. A ±20% perturbation of every weight changes nothing (0.00%), because the utility score is never computed on the main path. The thesis now reports this and withdraws the old figure.
- **Section 3.5.2, utility-ranking reach.** A full count over the ten-seed matrix found 0 of 5,790 retrieval calls reach the scoring loop. This replaces the audit's figure of 1,158.
- **Section 4.10, "trained on seeds 0–11".** Confirmed. The 12 training tasks use task seeds 0–11 (`rl/tasks.py`: `seed + i`); the manifest records only the base seed.

The IEEE manuscript (`manuscript/main.tex`) still carries the withdrawn three-way and weight-sensitivity numbers. Correct it before any paper submission.

## Prepared, for reference

- Student ID 22424693 and the date (October 2026) are on the title page.
- Degree wording follows the template: "Master of Science in Computer Science".
- All section and table cross-references resolve (validated by script). Chapter 4 tables 4.1–4.24 are sequential.
- Every in-text citation is in the reference list, and every reference is cited.
- Abstract: 296 words.
- Test suite: 440 pass. One known failure: a store table's numbers differ on Python 3.12 only (Limitation 12).

## Draft AI-use disclosure (adapt to the university's policy)

> **Use of generative AI.** This research made substantial use of an AI coding and research assistant (Claude, developed by Anthropic). Under the author's direction, the assistant:
> - implemented and tested much of the software, including the paper-faithful baselines and the analysis code;
> - ran and monitored the experiments;
> - carried out automated audits of the baselines and of the thesis;
> - conducted literature searches;
> - drafted and revised text.
>
> The author defined the research questions, made the design and analysis decisions, approved every pre-registration before its run, and reviewed the results and the text. The author takes full responsibility for the content of this thesis. All empirical results come from runs whose code, registrations, logs and outputs are preserved in the project repository.
