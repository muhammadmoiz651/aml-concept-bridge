# Reproduction checks

## Authors' own check (26 December 2026)

The package was extracted into an empty folder and `code/beataml_eval.py` was run on the public BeatAML release and the AML-Hehr compositions, without any other file from the authors' working folders. Output: `outputs/reproduction_check/`.

It reproduced the balanced accuracy, bootstrap interval and p values of Table 7: image→gene 0.530 [0.425, 0.625], p = 0.005 (DinoBloom-B) and 0.531 [0.431, 0.627], Holm p = 0.006 (DINOv2-B); gene→image 0.473 and 0.414, Holm p = 0.028; textbook profiles 0.390 [0.307, 0.484], p = 0.069 (unrounded 0.390451; manuscript v7 printed 0.391 in error, corrected in v8); marrow-only 0.582 and 0.574, blood-only 0.443 and 0.505. Raw accuracy and macro-F1 of Table 7 are computed from the confusion matrices in `outputs/canonical/` and were not part of this check.

This check was run by the authors' own workflow and is not an independent rerun.

## Independent rerun (26 December 2026)

Waqar Ahmad, who took no part in the analysis, ran `concept_bridge_independent_rerun.ipynb` from release `v7-submission` on Kaggle (Python 3.13.18, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.6.1). His files are in the repository under `independent_rerun/`. It covered 21 selected values of Tables 6 and 7 (see the manuscript's Data Availability statement). It did not cover raw accuracy, macro-F1, confusion-matrix counts, MILE, Section 4.8, Table 11 or training of the concept detector.

## Correction to the comparison (29 December 2026)

The v7 notebook rounded each rerun value to 4 decimals and accepted a difference of up to 0.0011 from the printed 3-decimal value, so the textbook balanced accuracy 0.390451 was accepted against the printed 0.391. The v8 notebook compares the unrounded value and accepts it only if it rounds to the printed value (|rerun − paper| ≤ 0.0005); it writes the full-precision value and the absolute difference. Under the new rule the v7 value 0.391 fails and the corrected 0.390 passes. Applying the new rule to the same 21 values (authors' rerun of the v8 notebook, 29 December 2026) gives 21 of 21; output: `outputs/reproduction_check/full_precision_check_v8.csv`. The largest differences are 0.000467 (DINOv2-B null 95th percentile, unrounded 0.377467, printed 0.377) and 0.000451 (textbook, 0.390451, printed 0.390). The analysis code (`code/`) is unchanged between v7-submission and v8-submission.

## Trace runs (1 January 2027, v9)

Three scripts were added so that every number the supervisor's audit could not trace to a case-level file now has one. Each was run on the public files (checksums in `provenance/public_data_checksums.csv`) with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 and scikit-learn 1.9.1:

- `code/beataml_trace.py` repeats `beataml_eval.py` with the same seeds and draw order and stores every null and bootstrap vector. All nine rows of `original_results/beataml_results.csv` are reproduced exactly (no difference above 1e-12). Textbook raw accuracy 0.26455 and macro-F1 0.255084 now come from a stored confusion matrix.
- `code/beataml_audit_b.py` gathers the cloud notebook cells behind Amendment 5's BeatAML outputs. Rerun from the public files, it reproduces `marker_validity_manual_counts_v2.csv` (Table 11, bootstrap intervals included), `manual_count_join.csv`, `covariates_BeatAML.csv`, `stratified_permutation.csv` and `similarity_BeatAML.csv` exactly.
- `code/hovon_textbook_trace.py` rebuilds the HOVON textbook assignments: balanced accuracy 0.459384 (four classes) and 0.578805 (fusions), equal to the stored values.

Tie convention: |rerun − paper| ≤ 0.0005 accepts a value exactly half-way between two printed values against both. None of the 21 values is that close: the largest difference, 0.000467, is 0.000033 short of the limit.
