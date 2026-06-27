# Complementarity Metrics for Optimising Energy System Models under Temporal and Spatial Coupling — Master's Thesis by Luca Bast

Please see thesis for detailed explanations and references.

Thesis code for temporal aggregation, GRASP VRES preselection, Gurobi models, MGA, and plotting.

## Layout

```
_14_GIT/
├── main.py              # entry point
├── gurobi.lic           # your license 
├── configs/             # csv files to run (batches of) aggregations or VRES pre-selection instances
├── _01InputData/        # input data csvs
├── Results/             # output of instances run in configs 
└── source_code/
    ├── paths.py         
    ├── aggregation/     # TSA pipelines 
    ├── solver/          # model builder for full model, aggregation, replays, MGA
    ├── grasp/           # VRES pre-selection algorithms
    ├── mga/             # MGA helpers
    └── analysis/        # output analysis
```

Put your `gurobi.lic` next to `main.py`.

Dependencies: numpy, pandas, scipy, scikit-learn, matplotlib, gurobipy. K-medoids is vendored in `source_code/aggregation/helpers/_tsam_aggregation_core.py` (following code by FINE and TSAM, although not directly imported for hpc compatibility)

## Commands

Run from `_14_GIT/`. List all subcommands:

```bash
python main.py --help
```

Each subcommand has its own flags:

```bash
python main.py aggregation --help
```

(replace `aggregation` with any command name below)

### aggregation — temporal aggregation (+ optional Gurobi solve)

One row from `configs/run_configs.csv` (`--task-id` is 0-based). Output under `Results/` (`run_record.json`, `dashboard.png` if `visualize=True`). This runs TSA and immediately solves the resulting ESOM (unless deactivated).

```bash
python main.py aggregation --help
python main.py aggregation --config-csv configs/run_configs.csv --task-id 0
```

### plot-tac — TAC comparison boards

Scans a results tree for `run_record.json`. Needs a K365 or `full_horizon` reference under that tree, or pass `--optimal_TAC`.

```bash
python main.py plot-tac --help
python main.py plot-tac Results
```

### grasp — VRES preselection (GRASP)

```bash
python main.py grasp --help
python main.py grasp --algorithm reverse --metric darklull --target-size 64
```

Batch over metrics and portfolio sizes (from `run_configs.csv`):

```bash
python main.py grasp --batch --stopping-sizes 64,76
```

List metrics defined in the config CSV:

```bash
python main.py grasp --list-metrics
```

### full-model — full hourly model (8760 h, no aggregation)

Standalone reference solve; prints status and TAC. Requires `gurobi.lic`.

```bash
python main.py full-model --help
python main.py full-model --year 2018
```

### mga — modelling-to-generate-alternatives (full model)

Requires optimal TAC. Objectives: `total_vres_capacity_installed`, `total_pv_installed`, `total_onshore_wind_installed`, `total_offshore_wind_installed`, `total_liion_capacity_installed`, `total_salt_cavern_storage_installed`, `total_link_capacity_installed`.

```bash
python main.py mga --help
python main.py mga --optimal-tac 100000 --objective total_vres_capacity_installed
```

Replace `100000` with the TAC from your full-model run.

### visualize — batch plots from finished runs

Re-generates representation (and typical-days) figures under a results folder.

```bash
python main.py visualize --help
python main.py visualize --results-root Results
```

### mga-plots — figures from MGA summary CSV

```bash
python main.py mga-plots --help
python main.py mga-plots --csv Results/mga/mga_runtime_summary.csv
```

## `run_configs.csv`

Batch runs: `--config-csv` + `--task-id` (0-based row index).

Required columns must have values — empty cells error out; they are not filled from dev defaults in code. A few optional columns (`visualize`, `solve_38regions`, Gurobi params) can be left blank and get sensible defaults.


| Column                                       | Meaning                                                                                  |
| -------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `which_original_periods.mode`                | `regular`, `irregular`, `regular_with_fixed_neighbours`, `full_horizon (no aggregation)` |
| `year`                                       | weather year                                                                             |
| `typical_periods`                            | #K typical periods                                                                       |
| `segment_clusters`                           | irregular / fixed-neighbour: segment count; empty for regular                            |
| `use_all_regions`                            | `True` = 38 NUTS2 regions; `False` = 7-region test subset                                |
| `use_full_neighbours`                        | transmission graph: eligibility vs complete                                              |
| `results_dashboards_only`                    | `True` → dashboard in main dir, rest in `aux/`                                           |
| `gurobi_method` / `gurobi_crossover`         | Gurobi params (empty = default)                                                          |
| `which_typical_periods.algorithm`            | `k_means`, `k_medoids`, `metric_score_based`, `hierarchical`, `none_partition_mean`      |
| `which_representation.algorithm`             | `greedy` or `local_search`                                                               |
| `metric_name`                                | required for metric_score_based / local_search                                           |
| `metric_param`                               | e.g. p=1 for lp_error                                                                    |
| `assignment_n_*`                             | local-search restart counts (0 when greedy)                                              |
| `estimation_deviation_perc`                  | optional deviation band for local search (%)                                             |
| `metric_series_extension`                    | `global_sum` or `regional_sum`                                                           |
| `scaling_method`                             | `full_capacity`, `horizon_demand_balance`                                                |
| `local_alpha` / `local_beta` / `local_gamma` | local-search weights beta                                                                |
| `use_worst_local_superlocal_scores`          | empty = mean over all days; integer K = mean of K worst days                             |
| `solve_38regions`                            | run 38-region Gurobi after TSA (blank → `True`)                                          |
| `visualize`                                  | write dashboard PNG (blank → `True`)                                                     |


## Package versions used

numpy>=1.22

pandas>=1.4

scipy>=1.7

scikit-learn>=1.2

matplotlib>=3.0

gurobipy>=10.0