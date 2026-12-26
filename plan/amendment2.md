# Amendment 2 (16 December 2026)

Made after the HOVON and MILE results had been seen. All affected analyses were rerun.

1. Rank normalisation now gives tied values their average rank. The earlier code broke ties by order
   (argsort of argsort), and results differed between machines because many HOVON values are tied.
2. GAPDH was removed from the HOVON expression table because two samples had no value for it
   (script: code/drop_missing_genes.py;
   run the analysis scripts with --hovon_dir data/hovon_clean). The shared gene list changed from 20,848 to 20,847 genes.
   GAPDH is not a marker of any concept.

Concepts, marker genes, primary analysis, metrics and nulls are unchanged.
This file was added to the repository after Amendment 3.
