# Amendment 3: BeatAML as an additional external cohort

Written 16 December 2026, after the HOVON and MILE results were known and BEFORE any concept score,
profile correlation or accuracy was computed on BeatAML. Only column names and label counts had been viewed.

Data: biodev/beataml2.0_data (waves 1 to 4; normalised RNA-seq expression and clinical table).

Cohort: stage "Initial Diagnosis"; diagnosis at specimen acquisition is AML; RNA-seq available;
one sample per patient (bone marrow preferred, then peripheral blood, then leukapheresis; then lowest sample id).
Labels: PML-RARA, RUNX1-RUNX1T1, CBFB-MYH11 from consensusAMLFusions; NPM1 = NPM1 positive without
these three fusions. All other patients are excluded.

Method: unchanged from the main analysis. Same nine concepts and marker genes, same detector and image
profiles, rank normalisation with average ranks over protein-coding genes (duplicate symbols: first kept),
gene z-scores within the selected samples, Pearson assignment, balanced accuracy, bootstrap 2000.

Primary (this amendment): image to gene, 4 classes, DinoBloom-B, against 1,000 random gene sets (seed 0).
Secondary (Holm over the three): image to gene with DINOv2-B; gene to image with DinoBloom-B and DINOv2-B.
Descriptive: permuted-concept and expression-matched nulls; textbook profiles (unchanged); bone marrow
and blood subsets. All results will be reported whatever they show.
