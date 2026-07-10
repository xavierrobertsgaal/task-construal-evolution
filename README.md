# Task construal evolution

Evolutionary simulations of task construals: which simplified representations of an environment (e.g., a map with or without a shortcut, or a backup route) spread through a population when agents learn socially from the best of `k` observed others, and representations carry a cognitive cost (λ).

## Layout

- `model/` — Julia simulation code (see below)
- `cases.xlsx` — worked example cases

## Model code (`model/`)

Core files:

- `simulation_2tasks.jl` — main 2-construal / 2-task model. Set `RUN_ID` to `"advantage"` (shortcut) or `"disadvantage"` (backup route) to select the scenario; writes plots to `model/plots/` and caches results in `df_full_2tasks_<RUN_ID>.jld2`.
- `simulation_3tasks.jl` — 3-task extension (shortcut + insurance construals).
- `evolution.jl`, `utils.jl`, `max_k.jl`, `max_poisson.jl` — shared model components (best-of-k selection, fixation utilities) included by the simulation scripts.
- `test_max_k.jl` — sanity checks for `max_k.jl`.
- `export_poster_plots.jl` — re-exports selected figures as PDF/SVG from the cached `.jld2` results.

Superseded code and figures live in `model/old/` (earlier edge-evolution and graph-simulation models, plus old plots). It is kept for reference and is not used by the current model.

## Running

Julia (with the project environment in `model/`) plus R with `ggplot2`, `tidyr`, and `viridis` (called via RCall):

```sh
cd model
julia --project=. simulation_2tasks.jl
```

Simulation results are cached as `*.jld2` files (gitignored); delete the cache to force a re-run.
