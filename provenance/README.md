# Provenance

Added in v9 (1 January 2027) so that the order in which plans and analyses were written can be checked from the repository itself, not only from the summary in the top-level README.

## Commit history

| File | What it holds |
|---|---|
| `git_log_full.tsv` | Every commit of https://github.com/muhammadmoiz651/aml-concept-bridge: full 40-character SHA, author date, committer date, committer and message. |
| `git_log_with_files.txt` | The same commits with the files each one added or changed. |
| `commit_objects/<sha>.txt` | The raw git object of every commit, as `git cat-file -p` prints it. Every commit was made through GitHub's web upload, so its committer is `GitHub <noreply@github.com>` and it carries GitHub's own PGP signature (the `gpgsig` block); GitHub shows these commits as Verified. The timestamps are therefore set by GitHub's servers, not by the author's computer. |
| `commit_patches/<sha>_amendment_text.patch` | The text of Amendments 3, 4 and 5 exactly as first committed. |
| `plan_files_in_zip_commits.txt` | SHA-256 of the plan files inside the two zip commits (676728e: plan and Amendment 1; cfc1d97: Amendment 2). |

Every file in `plan/` is byte-identical to its first committed version:

| `plan/` file | First commit (full SHA) | Committed (UTC+5) | SHA-256 |
|---|---|---|---|
| `00_analysis_plan_and_amendment1.md` | 676728e3384b573c6ceb5d1a2782e23d564cc2f6 (inside `aml-concept-bridge.zip`) | 10 Nov 2026 12:21 | 2a2551aef4dd9492b39e96830ad8bd53ce210f11a3489c1cd8ed79e7e68ba3ba |
| `amendment2.md` | cfc1d97004b67d7afefc7db445b7edd7c8abd896 (inside `github_upload.zip`) | 16 Dec 2026 19:49 | 559ce283d05035cfc734f6a98c02da5a736a19c52f5ea049e707bb7583e8ef05 |
| `amendment3_beataml.md` | 93d37e02969e5eae7d07417aadfc517c54b8cfc5 | 16 Dec 2026 14:39 | 87a2b8b7c5a76bcd2f479c9b38b924bfc91693be1471da572adda424c0d43c82 |
| `amendment4.md` | 1c264e92d612f3a7c42d44bc0a94acbbec1b0d9a | 21 Dec 2026 22:04 | 266de37106790722bbb08be7d6c95db3fe8af1c8f86f4298d9c32b83b0d5a553 |
| `amendment5.md` | 87272efa81e94582df171d478901a3de8685fc3f | 23 Dec 2026 15:48 | 68de5e226576365ccafa1cd100afa1077f875f728d8b9ec20d181159b3a51784 |

No plan file was changed after its first commit. What the commit history shows, and what it does not:

- It shows when each document was first made public, with a server-set timestamp.
- The plan and Amendment 1 carry the dates 3 and 9 November 2026 in their text; they were first committed on 10 November 2026. Nothing in the repository proves that the text existed on 3 November.
- Amendment 3 (BeatAML) was committed at 14:39 on 16 December, before the Amendment 2 zip at 19:49 the same day; Amendment 2 was written after the first results, as the manuscript says.
- The BeatAML part of the Amendment 4 audit was run once, to test the code, before Amendment 4 was committed (stated in the amendment and the manuscript).
- The plan was not deposited in a public registry; the repository is a dated record, not a preregistration.

## Public data

`public_data_checksums.csv` gives the SHA-256 of the public HOVON and BeatAML files that the v9 trace scripts and the rerun notebook download. MILE (GSE13159), the prepared expression files and the image-feature files are checksummed on the analysis machine in `provenance_vm/file_checksums.csv`; the HOVON and GPL570 files there have the same SHA-256 as the copies above.

## Analysis machine

`code/export_vm_provenance.py` exports, from the analysis machine, the LMU detector fold of every cell, the AML-Hehr cell index, checksums of data, feature and weight files, and the Python environment. Its output is in `provenance_vm/`; see `provenance_vm/README.txt`. 18,350 LMU cells, 3,670 per fold; 81,214 AML-Hehr cells of 189 patients.

## Software for the v9 traces

The v9 trace scripts (`beataml_trace.py`, `beataml_audit_b.py`, `hovon_textbook_trace.py`) were run on 1 January 2027 with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 and scikit-learn 1.9.1. Their outputs equal the stored v8 outputs exactly (no difference above 1e-12).
