# Reproduction check (26 December 2026)

The package was extracted into an empty folder and `code/beataml_eval.py` was run on the public BeatAML release and the AML-Hehr compositions, without any other file from the authors' working folders. Output: `outputs/reproduction_check/`.

It reproduced every value of Table 7: image→gene 0.530 [0.425, 0.625], p = 0.005 (DinoBloom-B) and 0.531 [0.431, 0.627], Holm p = 0.006 (DINOv2-B); gene→image 0.473 and 0.414, Holm p = 0.028; textbook profiles 0.391 [0.307, 0.484], p = 0.069; marrow-only 0.582 and 0.574, blood-only 0.443 and 0.505.

This check was run by the authors' own workflow and is not the independent rerun that the review asks for. An independent rerun of the original primary endpoint (`code/concept_bridge_v2.py`, expected balanced accuracy 0.317, p = 0.213) and of the BeatAML analyses by someone outside the analysis is still required.
