Output of code/reviewer_checks_v2.py, run on the Ubuntu VM after Amendment 2 (GAPDH removed, 20,847 shared genes) with
  python code/reviewer_checks_v2.py --backbone <dinobloom_b|dinov2_b> --hovon_dir data/hovon_clean --out runs_v3/reviewer_checks
These are the values of manuscript Table 8 (permuted-concept null: 10,000 permutations, seed 2; expression-matched null: 1,000 draws, seed 1).
All 32 Table 8 values (image profiles, both p values, textbook) were compared at full precision on 29-30 December 2026: 32 of 32 within 0.0005 of the printed value.
An earlier run of the same script, before Amendment 2 (20,848 genes, runs/reviewer_checks_v2 on the VM), is superseded and not used in the manuscript.
