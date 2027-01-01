# Evidence package: Concept Bridge (AML smear morphology ↔ gene expression)

This folder lets a third party check the numbers in the manuscript (v9) and rerun the original primary endpoint and the BeatAML analyses. It holds code, plans, cohort manifests, per-sample predictions and every audit output. No raw images or expression files are included; all are public (see Data).

## Contents

| Folder | What it holds |
|---|---|
| `plan/` | Dated analysis plan with Amendment 1 (`00_analysis_plan_and_amendment1.md`) and Amendments 2–5. Their commit SHAs and dates are listed under Chronology; full SHAs, signed commit objects and checksums are in `provenance/`. |
| `provenance/` | Full git history with GitHub's commit signatures, first-committed text of every amendment, checksums of the public data files, and (`provenance/provenance_vm/`) the LMU detector fold of every cell, the AML-Hehr cell index, checksums of the prepared expression and feature files, and the software environment of the analysis machine. See `provenance/README.md`. |
| `code/` | All scripts. Feature extraction and preparation: `extract_features.py`, `lmu_prepare.py`, `aml_prepare.py`, `hovon_prepare.py`, `mile_prepare.py`. Main analysis: `concept_bridge_v2.py`, `reverse_img2gene_v2.py`, `reviewer_checks_v2.py`, `beataml_eval.py`. Audits: `audit_common.py`, `tierA_audit.py` (Amendment 4), `tierB_audit.py` (Amendment 5), `beataml_audit.py`, `beataml_audit_b.py` (Amendment 5 BeatAML analyses and Table 11, added in v9). Traces added in v9: `beataml_trace.py` (every BeatAML null and bootstrap vector and the case-level gene→image and textbook predictions), `hovon_textbook_trace.py` (HOVON textbook case-level predictions), `kit_core.py` (the rerun notebook's core), `export_vm_provenance.py`. Figures: `make_figures_v5.py`. Scripts from earlier work on other datasets are in `code/not_used_in_this_paper/`. |
| `manifests/` | Sample and patient lists with class labels for HOVON (230), MILE (179), BeatAML (189) and AML-Hehr (189). |
| `outputs/tierA_hovon_mile/` | Amendment 4 audit for HOVON, MILE and AML-Hehr: per-sample predictions with all class correlations (`case_level_*.csv`), confusion matrices, per-class metrics, summaries, bootstrap and permutation results, leave-out analyses, detector diagnostics, patient compositions. |
| `outputs/tierB_hovon_mile/` | Amendment 5 audit: nested detector CV, similarity rules, few-label logistic regression, cohort flow, covariates. |
| `outputs/beataml_audit/`, `outputs/beataml_audit_b/` | The same for BeatAML, including the manual-count join (`manual_count_join.csv`: sample IDs, manual differential counts and the nine gene concept scores) and Table 11 (`marker_validity_manual_counts_v2.csv`). |
| `outputs/canonical/canonical_metrics.csv` | n, balanced accuracy, raw accuracy, macro-F1 and majority-class accuracy recomputed from each of the 22 confusion matrices of the image-derived analyses. Textbook values are not in this file: the BeatAML and HOVON textbook matrices and case files are in `outputs/beataml_trace/` and `outputs/textbook_trace/`; MILE textbook values come from the audit summaries only. Table 11 comes from `outputs/beataml_audit_b/`. |
| `outputs/beataml_trace/` | From `beataml_trace.py`: case-level gene→image and textbook predictions, the textbook confusion matrix, every null vector (random genes, matched genes, permuted concepts) and bootstrap vector in draw order, and exceedance counts; it reproduces `original_results/beataml_results.csv` exactly. |
| `outputs/textbook_trace/` | From `hovon_textbook_trace.py`: HOVON textbook case-level predictions and confusion matrices (four classes and fusions); they reproduce the stored textbook values exactly. |
| `outputs/reviewer_checks_v3/` | Permuted-concept and matched-gene nulls of Table 8 for HOVON and MILE. |
| `outputs/null_exceedance_counts.csv` | For every null that has a p value in the paper or the audit outputs (Tables 6, 7, 8 and the audits, stratified permutations included): draws N, p, the exceedance count k with p = (1 + k) / (N + 1), and how k was obtained. |
| `outputs/original_results/` | Result tables of the original run (v3). |
| `outputs/reproduction_check/` | BeatAML rerun from a fresh extraction of this package; see `REPRODUCTION.md`. |

## Seeds and resampling

All random steps use NumPy `RandomState` with fixed seeds stated in the code (seed 0 unless noted; `beataml_eval.py` uses seeds 1 and 2 for two of its exploratory nulls): random-gene nulls seed 0 (1,000 sets); label permutations seed 0 (1,000); random-profile null seed 0 (1,000); expression-matched null seed 1 (1,000 sets); permuted-concept null seed 2 (10,000 permutations, so its smallest p is 1/10,001, against 1/1,001 for the 1,000-draw nulls); conditional and full-pipeline bootstraps seed 0 (2,000); few-label draws seed 0 (200); detector CV `StratifiedKFold(5, shuffle=True, random_state=0)`, nested outer folds `random_state=1`. Bootstrap and null draws are regenerated exactly by rerunning the scripts. For BeatAML they are also stored, one value per draw, in `outputs/beataml_trace/`; for HOVON and MILE they are not stored, because regenerating them needs the prepared expression and image-feature files on the analysis machine. Exceedance counts are stored for all. Table 11's bootstrap uses one RandomState(0) shared by its ten comparisons in table order.

## Independent rerun on Kaggle

`concept_bridge_independent_rerun.ipynb` runs without any local file: it downloads HOVON (GEO) and BeatAML (GitHub), runs the original primary endpoint, HOVON image→gene and the BeatAML analyses from the released AML-Hehr compositions, and compares 21 selected values of Tables 6 and 7 with the manuscript. Each unrounded value must round to the printed value (|rerun − paper| ≤ 0.0005); see `REPRODUCTION.md` for why this rule replaced the looser v7 rule. The comparison does not cover raw accuracy, macro-F1, confusion-matrix counts, MILE, Section 4.8 or Table 11. Upload it to Kaggle (File → Import notebook), switch Internet on and choose Run all; it needs no GPU and runs in about 5 to 10 minutes. It starts from the detector's patient compositions, so it does not re-check the detector itself.

## Rerunning the primary endpoints

```
python code/concept_bridge_v2.py           # original primary: gene→image, HOVON profiles, DinoBloom-B
python code/beataml_eval.py <beataml_dir> <image_compositions.csv> <out_dir>
PYTHONPATH=code python code/tierA_audit.py --hovon_dir data/hovon_clean --out runs_v4/audit
PYTHONPATH=code python code/tierB_audit.py
```

Expected: primary balanced accuracy 0.317 (p = 0.213); BeatAML image→gene 0.530 (DinoBloom-B) and 0.531 (DINOv2-B). `tierA_audit.py` prints a warning if a reproduced value differs from the paper by more than 0.0015; this is a coarse sanity warning only, and the strict full-precision comparison is the one in the notebook.

## Known limits of this package

- The AML-Cytomorphology_LMU release has no patient or donor identifiers, so detector cross-validation is cell-random; donor-held-out validation is not possible. The cell-level folds are in `provenance/provenance_vm/`.
- The encoder weight files were not hashed (not in the project folder on the analysis machine); the image-feature files are.
- MIL image-baseline fold predictions (Table 10 context) are not deposited.
- HOVON and MILE null and bootstrap vectors are not stored; they follow from the seeds above. MILE textbook assignments are summaries only.
- Table 11: counts are converted with `pandas.to_numeric(errors="coerce")`; three non-numeric entries (">90", "predominant", "rare") become missing (`outputs/beataml_audit_b/manual_count_coercion.csv`).
- Chronology: the BeatAML audit (Amendment 4) was run once to test the code before that amendment was committed; HOVON and MILE audits were run after their amendments were committed.

## Chronology (from the repository's commit history)

Each plan document was committed to this public repository at the time below; the dates are GitHub's own commit timestamps. The copies in `plan/` were added later for convenience and are identical to the committed originals.

| Document | Written | Commit | Committed (UTC+5) | Where in that commit |
|---|---|---|---|---|
| Analysis plan and Amendment 1 | 3 and 9 Nov 2026 | 676728e | 10 Nov 2026 12:21 | `aml-concept-bridge.zip` → `preregistration/concept_bridge_prereg.md` |
| Amendment 2 (average ranks, GAPDH) | 16 Dec 2026 | cfc1d97 | 16 Dec 2026 19:49 | `github_upload.zip` → `preregistration/amendment2.md` |
| Amendment 3 (BeatAML) | 16 Dec 2026 | 93d37e0 | 16 Dec 2026 14:39 | `amendment3_beataml.md` |
| Amendment 4 (audit) | 21 Dec 2026 | 1c264e9 | 21 Dec 2026 22:04 | `amendment4.md` |
| Amendment 5 (second audit) | 23 Dec 2026 | 87272ef | 23 Dec 2026 15:48 | `amendment5.md` |

Amendment 2 was written after the first results and changes the tie rule and drops one gene; Amendment 3 was committed before image profiles were applied to BeatAML; the HOVON and MILE audits of Amendments 4 and 5 were run after those commits. `git log -p` shows every change; `provenance/` holds the full SHAs and signed commit objects.

## Data

AML-Cytomorphology_MLL_Helmholtz (AML-Hehr) and AML-Cytomorphology_LMU from The Cancer Imaging Archive; GSE14468 (HOVON) and GSE13159 (MILE) from GEO; BeatAML waves 1–4 from https://github.com/biodev/beataml2.0_data.

## Table 8 checks

`outputs/reviewer_checks_v3/` holds the permuted-concept and expression-matched null results for HOVON and MILE (manuscript Table 8), from `code/reviewer_checks_v2.py` run after Amendment 2. Their exceedance counts are in `outputs/null_exceedance_counts.csv`. See `outputs/reviewer_checks_v3/README.txt`.
