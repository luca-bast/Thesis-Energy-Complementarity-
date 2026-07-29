# Complementarity Metrics forOptimising Renewable Energy System Models under Spatial and Temporal Coupling

Master Thesis repository by Luca Bast

This repository contains code that was used for the computational study of the thesis. The main goal is to solve an energy system optimization model, either directly or indirectly by using some heuristc.  
The main heuristic is temporal aggregation, with a variety of possible configurations supported by the implementation. The other main branch is a pre-selection framework that removes a number of VRES time series before solving the full model. 

There are also several analytics tools to analyse and compare soltutions. 

Code is mostly run from [main.py](http://main.py). Underneith is explained how each branch is ran. ESOM and pre-selection codes are run from configs csv files tsa_config.csv and grasp_tasks.csv, where one row encodes parameters for one instance. The heuristic is ran according to the configurations and the model is optionally solved immetiately afterwards. Key features of the result is saved in Results folder, where each instance gets an own subfolder.

Pipeline branches are ran as follows:

### 1. Full ESOM (no aggregation)

Solves the full hourly model for one year (all hourly timesteps)

- **Config:** `configs/tsa_config.csv` with `tsa=False`, `solve_gurobi=True`
- **Call: Task N corresponds to (0-based) line N of tsa_configs.csv. I.e., for full ESOM runs write a row with tsa=False.**
  ```bash
  python main.py --task-id N
  ```
- **Output:** `Results/<prefix>/run_record.json`

### 2. Temporal aggregation

Shares the same tsa_config.csv with full ESOM. Reads one config row, selects / represents typical days, optionally builds and solves the aggregated LP. The sub-branch depends on `typical_method` and `representation_method`:


| Sub-branch                  | Config                                                                      | Behaviour                                                                                                             |
| --------------------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Greedy + greedy             | `typical_method=greedy`, `representation_method=greedy`                     | Metric-greedy typical selection, then greedy day→typical mapping                                                      |
| k-medoids + greedy          | `k_medoids` + `greedy`                                                      | Selects typical days from k-medoids algo, then uses greedy representation mapping                                     |
| k-medoids                   | `representation_method=k_medoids`                                           | k-medoids does selection together (paritions original days, all days in a cluster are repreented by cluster medoid)   |
| k-means                     | `representation_method=k_means`                                             | k-means does selection together (partitions original days, all days in a cluster are represented by clsuter centroid) |
| Medoid local search         | `representation_method=local_search` with typicals from greedy or k-medoids | Local search to find mapping f:O -> K, using typical days found in advance by typical_method                          |
| Partition-mean local search | `typical_method=none`, `representation_method=local_search`                 | Local search to find partition mapping, representing all days in a cluster by its centroid                            |


Metric name/param and `scaling_method` (`horizon_balance` or `full_capacity`) apply wherever the metric is used. Set `solve_gurobi=True` to solve after aggregation.

- **Config:** `configs/tsa_config.csv` with `tsa=True`
- **Call:**
  ```bash
  python main.py --task-id N
  ```
- **Output:** `Results/<prefix>/run_record.json` (mapping, timings, optional Gurobi / LP decisions)

Further parameters are scaling method of metrics, local search weights beta, number of restarts, using test sets (subset of regions, all neighbors, or subset of complete graph) etc.

### 3. VRES pre-selection

Forward or backward GRASP grows or shrinks a set of VRES series to a target size, scoring selections with the same metric/scaling stack. Optional solve of a model restricted to the selected VRES.

- **Config:** `configs/grasp_tasks.csv`
- **Call:**
  ```bash
  python grasp_main.py --task-id N
  ```
- **Output:** `Results/<prefix>/grasp_result.json`

### 4. Modelling to generate alternatives (MGA)

Re-solves the full hourly model constrained to the near optimal space of the model, i.e., TAC within range optimal-tac * (1+ epsilon)

- **Call:**
  ```bash
  python main.py mga --optimal-tac 100000 --objective total_pv_installed --direction min --epsilon 0.05 --year 2018
  ```
  Objectives: `total_vres_capacity_installed`, `total_pv_installed`, `total_onshore_wind_installed`, `total_offshore_wind_installed`, `total_liion_capacity_installed`, `total_salt_cavern_storage_installed`, `total_link_capacity_installed`.

### 5. Replay

Takes a prior `run_record.json` with `lp_key_decisions`, fixes (or restricts to) those investments, and re-solves the full hourly model — used to check aggregated solutions on the original time horizon.

- **Call:**
  ```bash
  python main.py replay --run-record Results/<prefix>/run_record.json
  ```
  Optional: `--band-epsilon EPS`, `--feasibility-only`.

---

## Folder layout


| Path                  | Role                                                                    |
| --------------------- | ----------------------------------------------------------------------- |
| `main.py`             | CLI for aggregation / full ESOM, MGA, replay                            |
| `grasp_main.py`       | CLI for GRASP tasks                                                     |
| `aggregation_main.py` | TSA / full-ESOM pipeline dispatch                                       |
| `read_in.py`          | Read `_01InputData`                                                     |
| `metrics/`            | Metric formulas and helpers for application                             |
| `algorithms/`         | Greedy, local search, GRASP algorithms                                  |
| `clustering/`         | TSAM k-medoids / k-means (reference see Thesis), aggregation machinery  |
| `solver/`             | Full and aggregated Gurobi model and dispatcher                         |
| `config/`             | Configs dispatcher                                                      |
| `configs/`            | Config CSVs                                                             |
| `outputs/`            | IO                                                                      |
| `unit_tests/`         | Some unit tests to validate and test fast vs slow paths for correctness |
| `_01InputData/`       | Input data, from GIT of Kebrich et. al 2025                             |
| `Results/`            | Output files                                                            |


---

## Unit checks

From this directory, run individual scripts, e.g.:

```bash
python unit_tests/metric_score_hand.py
python unit_tests/ls_one_swap_objective_hand.py
python unit_tests/partition_means_hand.py
python unit_tests/partition_one_move_objective_hand.py
```

These compare functions used in algorithms against slower but more direct functions.
