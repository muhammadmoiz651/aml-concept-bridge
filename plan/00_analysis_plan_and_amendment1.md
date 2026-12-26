# Pre-registered analysis plan: gene-defined concept bridge (zero-label transfer)

Date fixed: 2026-11-03 (before any concept-bridge result was computed)

## Rationale
Label-bridged prototype banks cannot add information that the target labels already contain. A bridge can only help when the
source modality supplies information that the target model has not been given. Here the bridge is a set of named, biologically
defined cell-type concepts. The image side measures them with a cell-type classifier trained on a different dataset
(AML-Cytomorphology_LMU, Matek et al. 2019) that never sees genetic subtype labels. The gene side measures the same concepts with
fixed marker-gene signatures. Subtype recognition then needs NO labels of the target modality.

## Concepts and fixed definitions
| Concept | LMU image classes | Marker genes |
|---|---|---|
| blast | MYO, MOB | CD34, PROM1, SPINK2, KIT |
| promyelocyte | PMO, PMB | MPO, ELANE, AZU1, PRTN3, CTSG |
| myelocyte | MYB, MMZ | LTF, CAMP, LCN2, CEACAM8, MMP8 |
| neutrophil | NGS, NGB | FCGR3B, CXCR2, CSF3R, FPR1, MME |
| monocyte | MON | CD14, LYZ, CSF1R, FCN1, VCAN |
| eosinophil | EOS | CLC, PRG2, EPX, IL5RA, CCR3 |
| basophil | BAS | HDC, MS4A2, CPA3, ENPP3 |
| lymphocyte | LYT, LYA | CD3E, CD3D, CD2, MS4A1, CD79A |
| erythroblast | EBO | GYPA, ALAS2, KLF1, EPB42 |
Smudge cells (KSC) are excluded. Subtype-defining genes (fusion partners, HOX/MEIS1) are deliberately not used.

## Procedure (no tuning on target labels)
1. Image concept detector: multinomial logistic regression on frozen features of LMU cells (C chosen by 5-fold CV on LMU only).
2. Image patient profile: share of a patient's cells assigned to each concept (posterior mean), square-root transform,
   z-scored per concept across all AML-Hehr patients (label-free).
3. Gene sample score: mean of the per-gene z-scores (across cohort samples) of rank-normalised expression of the signature genes.
4. Gene -> image (primary): class profile = mean gene concept score of each HOVON subtype, z-scored per concept across the
   classes. Each AML-Hehr patient is assigned to the class whose profile has the highest Pearson correlation with the patient's
   image profile. No image subtype label is used.
5. Image -> gene (secondary): class profile = mean image concept profile of each AML-Hehr subtype; each HOVON sample is
   assigned by correlation of its gene concept scores. No gene subtype label is used.

## Hypotheses and metric
- Primary H1: gene -> image zero-label balanced accuracy over the 4 AML subtypes (NPM1, RUNX1-RUNX1T1, CBFB-MYH11, PML-RARA),
  DinoBloom-B features, exceeds the 95th percentile of the null.
- Secondary: image -> gene on HOVON; external replication on MILE (3 fusion classes); DINOv2-B features (backbone never
  pretrained on AML-Hehr); 5 classes with control <-> MILE Normal BM (cohort-mixing caveat).
- Null: 1000 random gene sets with the same sizes, drawn from all shared genes (seed 0). Empirical p = (1 + #null >= observed)/1001.
- Uncertainty: patient bootstrap 95% CI (2000 resamples). Chance level = 0.25.
- All results are reported, including failures. No other concept definitions, gene sets, transforms or similarity
  measures will be tried for the primary claim; any later variant is labelled exploratory.

## Known caveats
Gene cohorts are bone-marrow/blood mononuclear samples and images are peripheral blood. LMU and AML-Hehr come from the same
laboratory (possible patient overlap), but the LMU detector sees only cell-type labels. DinoBloom was pretrained on AML-Hehr
images without labels, hence the DINOv2-B replication.

## Amendment 1 (2026-11-09, before any concept-bridge result was computed)
Coding correction only: in the LMU release MYO = myeloblast and MYB = myelocyte (TCIA abbreviation list). The blast concept
therefore uses MYO and MOB, and the myelocyte concept uses MYB and MMZ. Concepts, marker genes, metrics and nulls are unchanged.
