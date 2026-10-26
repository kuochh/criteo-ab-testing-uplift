# Diagnosis Report: `kuochh/criteo-ab-testing-uplift`

Checked on 2026-10-26, from `main` at `80bdf2f` and branch `claude/great-ptolemy-20l2c2`.

## Summary

The Streamlit app works: all four pages run without exceptions in a headless test. The main structural problem is reproducibility. The code and raw files that produce the app's data are not in the repo, so the app's numbers cannot be rebuilt from what is committed.

## Already done (on `claude/great-ptolemy-20l2c2`, not merged)

These fixes reach the live app only after the branch is merged into `main`. No PR has been opened yet.

| Commit | Change |
|---|---|
| `067c7d9` | `.devcontainer/devcontainer.json` now installs `streamlit/requirements.txt`. Codespaces was missing `plotly` since the requirements rename. |
| `4a887b1` | `streamlit/downsample_curves.py` no longer drops users with `late_x < 0`. |
| `f12d020` | `downsample_curves.py` skips missing raw files instead of crashing. |
| `5c5afe2` | `pe_late_sample.csv` regenerated with negative LATE included (695 of 10,000 rows). The raw file was recovered from `d1ab568^`. |

Quadrant shares at the default thresholds after `5c5afe2`:

| Quadrant | Before | After |
|---|---|---|
| Ideal | 12.6% | 11.9% |
| Bid High | 21.6% | 20.3% |
| Bid Low | 11.1% | 14.5% |
| Skip | 54.6% | 53.3% |

No page text or README text hardcodes these shares.

## Open items

### Priority 1: Reproducibility

- [ ] **1. The data pipeline is not in the repo.**
  - The notebooks write no CSVs or figures.
  - The code that produced `streamlit/data/processed/*.csv` and `results/*.png` is probably in the gitignored `scripts/` folder on your machine.
  - **Action:** commit that code (un-ignore `scripts/`, or move it to `pipeline/`), or add export cells to the notebooks. Document the order to run things in.
- [ ] **2. Most raw inputs exist nowhere in the repo.**
  - Four raw files can be recovered from history with `git show d1ab568^:streamlit/data/<file>`: `cate_predictions_test.csv`, `cate_vs_pe.csv`, `pe_late_estimates.csv` and `score_distributions.csv`.
  - Two raw inputs of `downsample_curves.py`, `qini_curves.csv` and `uplift_curves_comparison.csv`, were never committed. The precomputed tables (`decomposition_correlations.csv`, `iv_diagnostics.csv`, `qini_scores.csv` and others) also have no generating code in the repo.
  - **Action:** fixing item 1 covers this. Decide whether raw outputs live outside git (regenerated on demand) or in a release asset or Git LFS.

### Priority 2: Analysis

- [ ] **3. The LATE(X) specification is unverified.**
  - `notebooks/03_exposure_late.ipynb` fits `DMLIV` without setting `model_final` or `featurizer`. The default final stage is believed to be linear in X, but this has not been verified against the installed econml version.
  - If it is linear, the reported range of -7pp to 48pp is largely extrapolation. That matters most for the "Bid High" quadrant (low P(E), high LATE), which carries the headline claim.
  - **Action:** check the fitted `model_final`. Consider a nonparametric final stage (for example `NonParamDMLIV` or `ForestDRIV`, after checking which the installed econml version provides), or report `effect_interval` confidence intervals.
- [x] **4. Correlations: no action needed.** `decomposition_correlations.csv` (0.542 / 0.599 / 0.134) matches `iv_diagnostics.csv`. It is consistent with the full test set including negative LATE, since the recovered 100k file gives 0.546 / 0.600 / 0.136.

### Priority 3: Repo hygiene

- [ ] **5. The notebooks are committed with all outputs cleared.** On GitHub they show code only.
  - **Action:** re-run them and commit with outputs, or link to rendered versions.
- [ ] **6. The notebooks' data path depends on the working directory.** They read `data/criteo-uplift-v2.1.csv`, which fails when run from `notebooks/`.
  - **Action:** resolve the path from the repo root, or document where to run them from.
- [ ] **7. `kuochh/criteo_ab_testing_uplift_app` is a stale duplicate.** It has a single commit (2026-03) and is otherwise identical to the old `streamlit/` folder.
  - **Action:** archive it on GitHub.
- [ ] **8. `.gitignore` problems.**
  - It ignores itself (`.gitignore` is listed).
  - It ignores `*.csv` globally, so every processed file needs `git add -f`.
  - It ignores `scripts/` and `environment.yml`.
  - **Action:** ignore `data/raw/` and `streamlit/data/raw/` instead of `*.csv`, remove the self-reference, and un-ignore `scripts/` once item 1 is decided.
- [ ] **9. The README is incomplete.**
  - It has no instructions for running the app locally or regenerating the data.
  - The structure table is missing `streamlit/downsample_curves.py` and `requirements-analysis.txt`.
  - **Action:** add a Setup / Run / Data pipeline section.

### Priority 4: Small code fixes

- [ ] **10.** The Prologue caption (`streamlit/pages/prologue.py:61`) says 5,000 points. The actual samples are 10,000 rows, and 2,000 for the Act 3 correlation plots.
- [ ] **11.** `streamlit/pages/act3.py:410` contains `"\$"` in a normal string, which raises a SyntaxWarning. Use a raw string or drop the backslash.
- [ ] **12.** `streamlit/pages/act2.py:4` has an unused `plotly.graph_objects` import.
- [ ] **13.** In `streamlit/downsample_curves.py`:
  - Two sections are both numbered `# 4.`.
  - The script always rewrites `strategy_decile_uplift_sample.csv`, which only adds float noise of about 1e-13 but shows up in `git status`.

## Git history

**Recommendation: do not rewrite it.**

1. **What it looks like:** 16 commits, an 11 MB pack, with raw CSVs of 4 to 12 MB that were committed and later deleted. Messages like "streamlit fix" are cosmetic.
2. **Why rewriting is not worth it:** it requires a force-push to `main`, which Streamlit Cloud deploys from, on a public repo. The benefit is small, and the history is what made the raw LATE file recoverable.
3. **The exception:** rewriting would be justified if secrets or personal data were ever committed. No secret scan has been run. The deleted files seen are model outputs.
4. **Going forward:** use one branch and one PR per change, squash-merge them, and write descriptive commit messages.

## Suggested order

1. Merge `claude/great-ptolemy-20l2c2` into `main`.
2. Item 1, then items 2, 8 and 9 together, since they all touch the pipeline layout.
3. Item 3 (analysis check).
4. Items 5, 6, 7 and 10 to 13 (quick cleanup).
