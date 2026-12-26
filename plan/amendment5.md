# Amendment 5 (23 December 2026): second audit in response to review

Status: **exploratory, written after all main results and the Amendment 4 audit were known.** No planned analysis, label, profile or p value is changed, and nothing here becomes a planned analysis.

## Added (code: `code/tierB_audit.py`)

1. Nested cross-validation of the LMU concept detector: standardisation and the choice of C inside each outer training fold (5 × 5 folds, cells split at random because the release has no patient identifiers), with a pooled confusion matrix and a cell-bootstrap interval.
2. Sensitivity of the assignment to the similarity rule: cosine similarity, negative Euclidean distance and class profiles that are not re-standardised across classes, beside the planned Pearson correlation.
3. Few-label L2 logistic regression on gene expression with 1, 2, 4 and 8 labelled samples per class (200 random draws), beside the nearest-centroid baseline of Amendment 4.
4. Sample flow and available covariates (age, sex, specimen source) by class, from the GEO series matrices and, if supplied, from the AML-Hehr metadata released on TCIA.
5. If the AML-Hehr metadata contain manual blood counts, Spearman correlation and mean absolute difference between detector compositions and those counts per concept.
6. Spread across folds of the earlier image MIL runs, if their per-fold files exist.

Done in the cloud on BeatAML (code `code/beataml_audit_b.py`): covariates by class, specimen flow, label permutation stratified by specimen type, and the same similarity rules.

## Fixed in advance

Every result is reported, whatever its direction. The textbook profiles are not edited. Nothing is used to choose a method for the main analysis.

## Not possible with public data

Patient-grouped detector cross-validation (no LMU patient identifiers), an independent image cohort, and independent blinded expert profiles (a blinded elicitation form is provided for this; results will be reported as a separate, later analysis).
