# Amendment 4 (21 December 2026): audit analyses added in response to review

Status: **exploratory, written after all main results were known.** The pre-specified primary analysis (gene-to-image, four AML entities, HOVON, DinoBloom-B), the original secondary analyses and the BeatAML analyses of Amendment 3 are unchanged, keep their labels and are reported as before. Nothing below turns an exploratory analysis into a planned one.

## What is added (code: `code/audit_common.py`, `code/tierA_audit.py`, `code/beataml_audit.py`)

For HOVON, MILE and BeatAML, both encoders, both directions where applicable:

1. Case-level output: true class, predicted class, all class correlations and top-two margin for every sample or patient.
2. Metrics reported next to balanced accuracy: raw accuracy, macro-F1, per-class precision, recall, F1 and number predicted.
3. Patient-level label-permutation null (frozen predictions, target labels shuffled, 1,000 draws), exact exceedance counts. The random-gene-set null of the plan is kept as the planned null.
4. Enumeration of all K! ways of attaching class profiles to class names (rank of the true mapping), and a null of 1,000 random class profiles.
5. Full-pipeline bootstrap (2,000 draws) that redraws AML-Hehr patients and target samples and recomputes every transform, next to the conditional bootstrap of the paper.
6. Paired bootstrap differences: image-derived minus textbook profiles, and DinoBloom-B minus DINOv2-B, for every cohort.
7. Three-class fusion-only versions of every analysis, so that cohorts can be compared with one class set; gene-to-image with fusion-only source profiles from HOVON, MILE and BeatAML (a platform comparison).
8. Sensitivity of the assignment rule (reported whatever the direction): hard-count instead of posterior-mean composition; standardising the target with the other cohort's marker statistics; assignment with class sizes taken from AML-Hehr or uniform (never from target labels).
9. Leave-one-marker-out (42 markers) and leave-one-concept-out with paired bootstrap intervals; delta = full minus reduced, so a negative value means that removal helps.
10. Detector diagnostics on held-out cells (precision, recall, Brier score per concept; cells are split at random because the LMU release has no patient identifiers) and Spearman concordance of compositions between encoders.
11. Few-label nearest-centroid baselines on HOVON and MILE (200 random label draws; features chosen without labels).

## Fixed in advance

- The textbook profiles are not edited. The profiles of the paper are used.
- Every result of the list above is reported, including those that go against the method.
- No hypothesis is changed. The failed original primary analysis stays in the abstract and the results.

## Not done, and why

- Patient-grouped cross-validation of the concept detector: AML-Cytomorphology_LMU has no patient identifiers.
- Calibration against manual differential counts and an independent image cohort: no such data are available to the authors.

## Chronology

`beataml_audit.py` was run once on 21 December 2026 to test the shared code (it reproduces the BeatAML values of the paper), and its output was inspected before this amendment was committed. `tierA_audit.py` is run on HOVON and MILE after this amendment is committed.
