# UBC iGEM 2025 Metabolic Modelling (Python)

[![Open in molab](https://molab.marimo.io/molab-shield.svg)](https://molab.marimo.io/github/UBC-iGEM/py-metabolic-modelling/blob/main/notebooks/cyano_growth_media.py)

Metabolic modelling of the cyanobacterium _Synechococcus elongatus_ UTEX 2973, to inform engineering of that microbe for the UBC iGEM 2025 project.

The main work is flux balance analysis (FBA) with [COBRApy](https://cobrapy.readthedocs.io), plus Bayesian optimisation over growth-medium composition.

## What is here

| Path | What it does |
|:-----|:-------------|
| `notebooks/cyano_growth_media.py` | The analysis. A [marimo](https://marimo.io) notebook that searches BG-11 medium compositions for maximum predicted growth of UTEX 2973. |
| `docs/overhaul-plan.md` | Planned clean-up and refactor of this repository. |
| `pyproject.toml`, `uv.lock` | Environment, managed with [uv](https://docs.astral.sh/uv/). |

## The analysis, in order

`notebooks/cyano_growth_media.py` runs as one pass, in these stages.

1. **Load the model.** Reads the UTEX 2973 genome-scale model from SBML. The FBA objective is the biomass-accumulation reaction, used as a proxy for growth rate.
2. **Map medium to the model.** Identifies the 16 exchange reactions that correspond to BG-11 components (CO2, light as `EX_PHO1` and `EX_PHO2`, nitrate, phosphate, sulfate, citrate, ammonia, carbonate, calcium, iron, and trace metals). The search varies the maximum uptake rate allowed for each.
3. **Phenotypic phase planes.** Varies pairs of components together to see which matter. A full grid is slow, so there are two search functions: `compute_phase_plane_grid` (exhaustive) and `adaptive_phase_plane_search` (refines only promising regions).
4. **Flux variability analysis.** `run_fva_with_lbs` and `plot_fva_ranges` check how tightly the predicted fluxes are determined at a given set of bounds.
5. **Bayesian optimisation over all 16 components.** A grid search over 16 dimensions is infeasible, so `BG11_uptakes_objective` solves an FBA for a candidate medium and returns the predicted growth rate, and [Ax](https://ax.dev) chooses the next candidates. The loop runs 40 rounds of up to 4 trials each.
6. **Back to a recipe.** Converts predicted uptake fluxes into millimoles, then into stock-solution volumes (`bundle_exchange_fluxes_to_stock_requirements`), for a given starting biomass and culture duration. `generate_ccd_around_optimal` then lays out a central composite design around that optimum, so the wet lab can test it.

### Results

The components the search ranked most important were phosphate, nitrate, and sulfate, and also citrate. Citrate appearing prominently was unexpected for a photosynthetic organism. A published high-throughput study of BG-11 in microplates (Noonan et al. 2025, _Communications Biology_) likewise found citrate, K2HPO4, MgSO4, and CaCl2 among the components affecting growth, with nitrate most significant. The agreement is on which components matter, not on the mechanism: the BG-11 citrate stock supplies iron as well as citrate, whereas the model treats citrate as a carbon source.

The predicted optimum was never tested in culture. The wet lab explored media independently, so treat it as a hypothesis.

See the project wiki page for the write-up: https://2025.igem.wiki/ubc-vancouver/bioreactors/utex-2973-bioreactor-media-optimization/

## Getting started

### Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- An LP solver. COBRApy ships with GLPK, which is enough; the notebook has a commented line for Gurobi if you have a licence.

### Set up

```sh
git clone https://github.com/UBC-iGEM/py-metabolic-modelling.git
cd py-metabolic-modelling
uv sync
```

Bayesian optimisation runs on CPU by default. For a CUDA build of PyTorch:

```sh
uv sync --extra gpu
```

### Data

The SBML model is not in this repository. The notebook downloads it on first run (and checks its SHA-256) to:

```
data/raw/SBMLmodel_UTEX2973.xml
```

This is the UTEX 2973 model, supplementary file 3 of Mueller et al. 2017. To fetch it by hand instead, download it from the paper and place it at that path. Supplementary file 2 is the _S. elongatus_ PCC 7942 model. The notebook does not read it, so it is not needed.

> Mueller, T., Ungerer, J., Pakrasi, H. et al. Identifying the Metabolic Differences of a Fast-Growth Phenotype in Synechococcus UTEX 2973. _Sci Rep_ **7**, 41569 (2017). https://doi.org/10.1038/srep41569

### Run

```sh
uv run marimo edit notebooks/cyano_growth_media.py
```

Run cells from the top. Loading the SBML model takes a while, and the phase-plane and optimisation cells are the slow ones. Intermediate CSVs are written to `data/processed/`.

## Contributing

- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org).
- Lint and format with [ruff](https://docs.astral.sh/ruff/): `uvx ruff check` and `uvx ruff format`.
- New analyses go in `notebooks/` as marimo notebooks.

## Notes

- This is research code: one exploratory notebook, with no tests and no packaged API. The search and unit-conversion functions are the parts worth extracting into a module. See `docs/overhaul-plan.md`.
- Oxygen exchange is constrained to be non-negative in places, for a no-oxygen (Mars) scenario in the wider project.
- The stock-requirement and CCD exports are written relative to the notebook's working directory, so their location depends on where you launch marimo.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

- Genome-scale model from Mueller et al. 2017, cited above.
- UBC iGEM 2025 wet lab, for the bioreactor work this fed into.
