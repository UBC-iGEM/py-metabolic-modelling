# Overhaul plan: py-metabolic-modelling

Status: proposal, 2026-12-20, decisions settled. Nothing in this plan has been executed yet.

## Decisions

- Licence: MIT (UBC iGEM standing choice).
- Drop the _Caulobacter vibrioides_ CB2A claim from the README; no CB2A work exists in the tree.
- Commit the processed CSVs, so the Phase 2 reproduction check becomes a diff.
- The notebook's line-53 comment is correct as written: supplementary file 3 is the UTEX 2973 model. The README should name the supplementary file by number and say which organism it is, so the next reader does not have to re-derive it.
- Only the UTEX 2973 model is actually read by the notebook. The README's instruction to download and place `SBMLmodel_PCC7942.xml` should go; it is an input nothing consumes.
- Phase 1 lands as a cleanup commit on `main`. Phase 2 onward lands on a branch (`refactor/extract-package`), so the hygiene work is safe on `main` regardless of how the extraction goes.

## Current state (verified)

- One git branch (`main`, in sync with `origin/main`), 11 commits, conventional-commit style already in use.
- Three source files: `notebooks/cyano_growth_media.py` (2178 lines, marimo, 29 markdown cells, ~95 cells total), `main.py` (6-line uv placeholder), `pyproject.toml`.
- `README.md` is still largely the unfilled Daniel E. Cook template ("Give an example", "Say what the step will be"). A rewritten README has been drafted separately and is ready to drop in.
- No `src/`, no `tests/`, no CI, no linter config, no `LICENSE`, no `data/` directory in the tree (gitignored and absent; the notebook expects `data/raw/SBMLmodel_UTEX2973.xml`).
- `.gitignore` is the uv stub concatenated with the full GitHub Python template; `__pycache__/`, `build/`, `dist/`, `*.egg-info` and `.venv` appear twice. `data/` and `results/` are **not** ignored.
- Dependencies declared but never imported anywhere in the repo: `anthropic`, `openai`, `streamlit`, `escher`, `pyarrow`, `scipy`.
- Dead code in the notebook (defined once, never called): `uptake_flux_to_total_mmol_needed`, `calculate_flux_from_mmol_supplied_dataframe`, `calculate_flux_from_mmol_supplied_arrays`, `calculate_media_requirements_from_dataframe`, `hierarchical_phase_plane_search`, `analyze_phase_plane_statistics`, `plot_search_hierarchy`. Unused imports: `save_json_model`, `Axes3D`, `Metabolite`.
- Two generations of the same unit-conversion logic coexist (`*_to_total_mmol_needed*` / `calculate_flux_from_mmol_supplied_*` versus `uptake_flux_to_total_mmol_needed*` / `calculate_media_requirements_from_*`). The last commit, "fix: correct conversion functions to reflect flux sign convention", touched this area; only the newer pair is wired into the pipeline.
- Output paths are inconsistent: FVA bounds go to `PROCD_DATA_DIR` (absolute, derived from `Path(__file__)`), but `optimal_stock_requirements.csv` and `ccd_design.csv` are written to the process working directory.

## Goals

1. A reader arriving from the iGEM wiki can understand what was done and rerun it.
2. The reusable logic (search, unit conversion, stock/CCD design) lives in an importable, tested module; the notebook becomes the narrative that calls it.
3. One correctness question gets settled with evidence: whether the flux → mmol → stock-volume conversion is right, since the wet-lab recipe depends on it.
4. The repo states its licence and its provenance.

Explicit non-goal: no new science, no re-running the Bayesian optimisation, no packaging to PyPI.

## Phase 1 — Hygiene (low risk, no behaviour change)

All of Phase 1 is one commit on `main`.

1. Add `LICENSE`: MIT, copyright UBC iGEM 2025.
2. Replace `README.md` with the rewritten draft, minus the CB2A sentence, and with the data section cut to the one model the notebook reads: supplementary file 3 of Mueller et al. 2017, placed at `data/raw/SBMLmodel_UTEX2973.xml`.
3. Rewrite `.gitignore`: remove the duplicated blocks, keep one Python template, add `results/` and `.marimo/`. Ignore `data/raw/` (large SBML downloads) but **not** `data/processed/`, which is now committed.
4. Delete `main.py` (dead uv placeholder; the README's claim that it "does nothing" is better solved by removing it).
5. Prune `pyproject.toml` dependencies to what is imported: `cobra`, `marimo`, `matplotlib`, `numpy`, `pandas`, `ax-platform`, `torch` (gpu extra). Re-run `uv sync` and commit the regenerated `uv.lock`.
6. Add `ruff` configuration, excluding `notebooks/*.py` (see Remaining unknowns, item 2). No reformatting of the notebook in this phase.
7. Add `data/raw/.gitkeep` so the notebook's expected input directory exists on clone, removing the `mkdir -p` step from the README.
8. Move the downloaded model files from `data/` into `data/raw/`, where the notebook expects them: `SBMLmodel_UTEX2973.xml` and `SBMLmodel_UTEX2973.xls`. Both are gitignored, so this is a working-tree move only.
9. Run the notebook once to generate the processed CSVs, then commit them (`BG11_PhPP_lower_bounds0.csv`, `BG11_exchange_lower_bounds1.csv`, and the stock-requirement and CCD exports). They do not exist yet; this run is what creates the Phase 2 baseline. It is the slow step — SBML load, phase planes, then 40 rounds of Bayesian optimisation.

Proof: `uv sync` succeeds; `uv run marimo edit` opens the notebook; `ruff check` clean.

## Phase 2 — Extract a package (the substantive change)

Branch `refactor/extract-package` off `main` after the Phase 1 commit. Everything from here on stays on that branch until the notebook has been run end to end against the real model.

Create `src/metabolic_modelling/` with four modules, moving code out of the notebook substantially unchanged:

| Module | Contents |
|:--|:--|
| `media.py` | `BG_11_MEDIA_EXRXNS_IDS`, `BG11_MEDIA_COMPONENTS_MOLECULAR_WEIGHTS`, `STOCK_BUNDLES` |
| `phase_planes.py` | `PhasePlaneResult`, `compute_phase_plane_grid`, `adaptive_phase_plane_search`, `analyze_optimal_points`, `plot_phase_plane_result`, `_calculate_cost_metric` |
| `conversions.py` | `uptake_flux_to_total_mmol_needed_vectorized`, `calculate_media_requirements_from_arrays`, `bundle_exchange_fluxes_to_stock_requirements`, `generate_ccd_around_optimal` |
| `fba.py` | `fba_solve`, `BG11_uptakes_objective`, `run_fva_with_lbs`, `plot_fva_ranges` |

Rules for this phase:

- Delete the dead and superseded functions listed above rather than moving them. They are recoverable from git history; keeping both conversion generations in a module invites calling the wrong one.
- Keep plotting separate from computation inside each module, so the compute functions are testable without a display.
- The notebook keeps its markdown narrative and its cell structure, and imports from the package. Expect the notebook to shrink from ~2200 lines to roughly 600–800.
- Move the two stray `to_csv` calls onto `PROCD_DATA_DIR` so every output lands in one place regardless of launch directory.
- One ownership boundary per commit: `media.py`, then `conversions.py`, then `phase_planes.py`, then `fba.py`. The notebook must run after each.

Proof: the notebook runs top to bottom and its outputs diff clean against the committed `data/processed/` CSVs. This requires the SBML model locally, so it is a manual check, not CI.

Caveat on that proof: the Bayesian optimisation is stochastic, so the stock-requirement and CCD exports will not diff clean unless the Ax client is seeded. The deterministic FVA bounds files will. Either seed Ax as part of this phase, or restrict the diff check to the bounds files and compare the recipe outputs by eye.

## Phase 3 — Tests

`tests/` with pytest, targeting the parts where an error would silently change the wet-lab recipe:

1. **Unit conversions, round-trip.** `uptake_flux_to_total_mmol_needed_vectorized` followed by `calculate_media_requirements_from_arrays` should return the input flux, to floating-point tolerance, including the sign convention that the last commit fixed. This is the test the repo most needs.
2. **Stock bundling.** A hand-computed single component (a known flux, molecular weight and stock concentration → a known volume in millilitres) checked against `bundle_exchange_fluxes_to_stock_requirements`. Compute the expected value by hand, not by calling the function.
3. **CCD design shape.** `generate_ccd_around_optimal` returns the expected number of rows for a given factor count, centre points stay at the optimum, and no level goes negative.
4. **Phase-plane search on a toy model.** Build a three-reaction `cobra.Model` in a fixture and assert `compute_phase_plane_grid` returns the right grid shape and that `adaptive_phase_plane_search` finds the same optimum as the exhaustive grid on that model. Toy model keeps this fast enough for CI; the real SBML model is too slow and is not in the repo.

Proof: `uv run pytest` green, and it runs without `data/raw/`.

## Phase 4 — CI and contribution docs

1. GitHub Actions: `uv sync`, `ruff check`, `ruff format --check`, `pytest` on push and PR. No SBML model, so no notebook execution in CI.
2. Fill the README's "Contributing" section: conventional commits (already the practice), ruff, pytest, where new analyses go.
3. Optional, decide later: `prek` hooks mirroring the CI checks.

## Remaining unknowns

1. **Is the Ax run seeded?** Determines whether the Phase 2 diff check covers the recipe outputs or only the FVA bounds.
2. ~~**Does `ruff format` damage marimo cell boundaries?**~~ Answered in Phase 1. `ruff format --diff` on the notebook is cosmetic only (trailing commas, quote style, line wrapping) and leaves cell boundaries intact, but it is a 1795-line diff. More seriously, `ruff check` reports 54 `PLR1711 useless-return`, which are marimo's per-cell `return` statements: an autofix would break the notebook. `notebooks/*.py` is therefore excluded in `[tool.ruff]`, and the config exists for the `src/` package that Phase 2 adds.

## Commit sequence

On `main` — one cleanup commit:

```
chore: clean up repo scaffolding

- add MIT licence
- rewrite README with analysis walkthrough and setup
- prune six unused dependencies, regenerate uv.lock
- deduplicate .gitignore, ignore data/raw and results
- remove main.py placeholder
- add ruff configuration
```

On `refactor/extract-package`:

```
refactor: move BG-11 media constants into src/metabolic_modelling/media
refactor: move flux and stock conversions into src/metabolic_modelling/conversions
refactor: move phase-plane search into src/metabolic_modelling/phase_planes
refactor: move FBA and FVA helpers into src/metabolic_modelling/fba
refactor!: drop superseded conversion and unused search functions
test: cover flux-to-stock conversions, CCD design and phase-plane search
ci: run ruff and pytest on push
```

The dead-code removal comes after the moves, not during them, so each move is a pure relocation and the deletions are one reviewable commit.
