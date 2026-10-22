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

## Should check (claims without a stored artefact)

A pre-submission audit verified almost every number in the thesis against its result files. It could not find a stored artefact for the claims below, which predate the recent work. Either regenerate them, or confirm them from your own records.

- Section 4.11, weight sensitivity: "Cost-normalised success varied by less than 3.4 per cent" under ±20% perturbations.
- Table 4.21, three-way store comparison: BA-HAM 473.07 tokens; HiAgent 0.9694 / 1,256.93; APC 0.0370 / 238.15.
- Section 4.10, "trained on seeds 0–11": the stored training manifest records seed 0 with 12 tasks and 80 episodes. Check that "seeds 0–11" describes the task seeds.
- Section 3.5.2, "none of 1,158 retrieval calls": this comes from the fidelity audit's instrumented run, not from a stored artefact.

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
