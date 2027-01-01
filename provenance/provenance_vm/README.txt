Written on 1 January 2027 on the Ubuntu analysis machine by code/export_vm_provenance.py (it only reads files).

lmu_detector_folds_<encoder>.csv  18,350 LMU cells (15 smudge cells excluded), in the order the scripts read them,
                                  with concept label and fold in the reported 5-fold CV (fold_cv_rs0, random_state 0)
                                  and in the nested outer CV (fold_outer_rs1, random_state 1). 3,670 cells per fold.
                                  Cell lists and folds are identical for the two encoders. The folds are cell-level:
                                  the LMU release has no donor identifiers.
amlhehr_cells_<encoder>.csv       81,214 AML-Hehr cells of 189 patients behind the patient compositions.
file_checksums.csv                SHA-256 of the prepared expression files and the image-feature files. The HOVON series
                                  matrix and GPL570 annotation have the same SHA-256 as the copies downloaded for the v9
                                  traces (provenance/public_data_checksums.csv). The project folder on this machine has no
                                  weights/ folder, so the encoder weight files were not hashed; the feature files that
                                  every analysis reads are.
environment.txt                   Python, torch and the full pip freeze of the project environment as it is on 1 January
                                  2027. It may differ in minor versions from the environment of earlier runs.
