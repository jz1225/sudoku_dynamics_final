# Sudoku dynamics

We study how a pretrained Sudoku solver's hidden states evolve, and whether five-update sensitivity helps predict an upcoming solution beyond trajectory and output diagnostics. The main experiment uses one FPRM checkpoint, 200 puzzles, and 100 updates per puzzle, with no retraining.

The repository includes the analysis code, notebooks, saved measurements, and plotting scripts. Earlier exploratory work is in `first_experiment/`. Per-puzzle diagnostic images can be rebuilt from the saved metrics with `plot_trajectory` in `sudoku_main_200/sudoku_trajectory.py`.

## Getting started

Use Python 3.13 on Linux or Windows, with Git available for installing the pinned [Loopscape](https://github.com/GilpinLab/loopscape) dependency. From the repository root, install the dependencies in the active Python environment:

```sh
python -m pip install -r environment.txt
```

Analysis and plotting run on a CPU. Collecting trajectories and running the direction-seed check require an NVIDIA GPU with a driver compatible with CUDA 12.8. The scripts download the public checkpoint through Loopscape when needed; allow about 55 MB for the checkpoint and additional disk space for saved trajectories.

## Make the plots

The saved results are included, so the plots can be generated directly:

```sh
python final_report/plot_figures.py
```

This writes seven figures as PDF and PNG files in `final_report/figures/`. It reads the committed measurements, tables in `final_report/tables/`, and saved output in `sudoku_pilot/Sensitivity_pilot.ipynb`; it does not run the analysis or a GPU experiment. Keep that notebook's saved output, which supplies the pilot sensitivity values. The seventh figure uses the included `direction_seed_check.csv` table and is skipped if that table is absent.

To recompute the statistical tables before plotting:

```sh
python final_report/check_analysis.py
python final_report/analyze.py
python final_report/plot_figures.py
```

`analyze.py` reads the saved prediction and sensitivity CSVs under `sudoku_main_200/sudoku_200/results/`. It checks the original scores and puzzle-group separation, then writes bootstrap intervals, six feature comparisons, and robustness checks to `final_report/tables/`. Rerunning it replaces those tables. The primary comparison keeps the original held-out probabilities; refitted models can vary with library versions, and `refit_diagnostics.csv` records their differences.

## Run the direction-seed check

To repeat the GPU experiment, generate the eight selected trajectories and compare five directions from each of seeds 123 and 456:

```sh
python final_report/check_tangents.py
python regenerate.py
python compare_trajectories.py
python final_report/check_directions.py --state-root regenerated/main
python final_report/plot_figures.py
```

The checkpoint is cached in `checkpoints/`, and trajectories are saved in `regenerated/main/`. Checkpoint and state tensors are not included in Git. The comparison script writes `trajectory_comparison.csv`. The direction check verifies the model weights, puzzle identity, and local replay agreement for all 24 selected windows before replacing the direction-check table.

The original population experiment and the later eight-puzzle regeneration are separate runs. The included direction-check results come from the regenerated run, whose trajectories differ from the original run. All 24 local replays passed, but this does not establish exact reproduction of the original states. Software and hardware details are recorded alongside the results.

## Explore the code

| Path | What it contains |
|---|---|
| `final_report/` | Statistical analysis, plotting, and independent checks |
| `sudoku_main_200/sudoku_pilot.ipynb` | Population trajectory collection and summaries |
| `sudoku_main_200/sensitivity_200.ipynb` | Population sensitivity and prediction calculations |
| `sudoku_main_200/sudoku_trajectory.py` | Recorder used for population collection and regeneration |
| `sudoku_pilot/` | Single-puzzle sensitivity notebook and saved measurements |
| `solver_inspection/` | Solver and derivative validation notebooks |
| `first_experiment/` | Early exploratory notebooks, including historical setup notes |

Start Jupyter from the repository root with `python -m jupyterlab`. Run notebook cells in order. The population notebook reuses completed cohorts; collecting a new cohort requires a new `OUT` directory. Fresh sensitivity calculations require the corresponding saved states. The root `sudoku_trajectory.py` supports the early experiments; the population notebook uses its sibling recorder.

Bootstrap intervals use whole puzzles and condition on fitted predictions. Sampled directional maxima are not operator norms, and the eight-puzzle check measures local probe variability rather than population-wide robustness.
