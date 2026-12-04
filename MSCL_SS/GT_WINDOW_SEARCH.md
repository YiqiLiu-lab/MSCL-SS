# GT2011 window-length experiment

Run `gt_window_search.py` with the project's Python environment. Runs are serial and resumable; existing completed checkpoint hashes are verified.

- Candidates: [12,24,48], [4,8,16], [8,16,32], [16,24,48], [24,48,96].
- Selection: seed 42, 20 historical epochs per candidate, earliest eligible full-stage checkpoint determined by the existing trainer; choose minimum internal temporal-validation RMSE.
- Fixed settings: learning rate 0.0001, contribution bound 0.05, contribution penalty 0.1, original hidden dimension/segmentation/auxiliary weights. All contrastive and auxiliary objectives remain active.
- Current-state branch: reuse previously selected frozen weights. Its earlier training endpoint set is identical across candidates; historical branches all use the common endpoints below.
- Common horizon for endpoint eligibility: 96 observations. Actual input length equals the candidate maximum. All windows remain inside their chronological partition.
- Inner training: 4054 endpoints; validation: 943. Outer training: 5092; test: 2129. Normalization uses the appropriate training partition only.
- Pair overlap exclusion follows the actual maximum window length. Changing history length therefore also changes eligible temporal relationships, as required to prevent overlapping-window comparisons.
- Refit both the original and validation-selected windows using their selected epoch counts with seeds 42–46. If the original wins, refit it once. Test metrics are calculated only after all these checkpoints are fixed.
- Report RMSE, MAE and R² in original NOX units, including per-seed results and sample standard deviations.

The test endpoints differ from earlier 2177-endpoint reports. Do not interpret their numerical difference as improvement. This test period has already been used in exploratory work, so it is not a newly held-out independent benchmark. This experiment isolates historical-window settings conditional on an already selected current-state model, not the entire hyperparameter-selection process.

Outputs: `results/gt_window_search_20261014/report.html`, `window_search.csv`, `metrics.csv`, `summary.csv`, checkpoint manifests and verification records.
