# GT2011 strong-baseline comparison

Run `run_gt_strong_comparison.py` with the workspace's `work/venv` Python interpreter. It runs or resumes the benchmark and generates `results/gt_strong_baselines_20261012/report.html`. Existing PTA, GT, and water presets are not modified.

## Protocol

- GT2011: nine process inputs, NOX target; CO and target history are excluded.
- Outer chronological split: 5,187 training rows and 2,224 test rows. Windows stay inside each partition.
- All methods share the same 5,140 training endpoints and 2,177 test endpoints. Sequence models use 48 observations; MLP, SVR, and ExtraTrees use the current nine measurements.
- Inner selection: first 4,149 rows for training, remaining 1,038 outer-training rows for validation. This gives 4,102 fitting windows and 991 validation windows. Inner scalers use only the inner training rows.
- Four predefined candidates per method. Every neural candidate trains 80 epochs on all eligible inner-training windows. The candidate and epoch with the lowest inner validation RMSE are selected, using seed 42.
- Refit the chosen configuration on the entire outer-training partition for the selected number of epochs, separately for seeds 42–46. Refit scalers use only outer-training rows. This is not a final model selected on test error.
- Test metrics are computed after all 35 final baseline models are frozen. Report original target units and sample standard deviations over seeds.
- MSCL-SS and its current-state branch are imported as fixed references from `outputs/segment_contrast/runs/gt_five_seed_ablation_v1`; their rows and labels are checked against the new tests. They were not retuned using the new inner selection. The outer test data has prior exploratory use, so this benchmark is not a new blind test.

## Models and training

- MLP: two hidden ReLU layers, width 32 or 64, dropout 0.1, learning rate 0.0003 or 0.001.
- GRU: one recurrent layer, last-state MLP readout, width 32 or 64, dropout 0.1, learning rate 0.0003 or 0.001.
- Transformer: original InduTS-SS architecture, width 32 or 64, two encoder layers, four heads, FFN width twice hidden width, dropout 0.1, learning rate 0.0003 or 0.001.
- PatchTST: original InduTS-SS soft-sensor architecture, the same hidden dimensions, encoder depths and learning rates as Transformer; patch length 8, stride 4, dropout 0.1.
- TCN: original InduTS-SS architecture, channels 16/32/64, kernel 4; learning rate 0.0003 or 0.001, dropout 0 or 0.1.
- SVR: RBF kernel, C=10 or 100, gamma=0.03 or 0.1, epsilon=0.05 in standardized output units.
- ExtraTrees: 400 trees, minimum leaf size 1 or 3, feature fraction 0.7 or 1.0.
- Neural optimization: AdamW, weight decay 0.0005, batch size 128, gradient clipping 1.0, CPU, one Torch thread per fit. Independent fits may run concurrently. Wall-clock durations are not a controlled speed comparison.

The original library checkout is `Industrial-Time-Series-Soft-Sensor`, commit `5d1887f2e192093bbd5534a3618d5a66196e7472`. Architecture and script hashes are recorded in `protocol.json`. The library architectures are used with this benchmark's data protocol; this does not reproduce the original repository's default experiment settings.

## Outputs

`report.html` includes mean ± SD scores, selected parameters, paired comparisons, validation/training curves, and whole-test prediction curves. `metrics.csv` records every seed and final training RMSE. `validation_search.csv` records all candidate results; `selected_parameters.csv` records selection choices; `table.tex` is an editable single-column paper table. Each seed has a checkpoint and prediction CSV, with hashes checked by `report_gt_strong_baselines.py`.

Optimization training curves contain accumulated minibatch RMSE during parameter updates, rather than a full-training-set score from one frozen checkpoint. The final frozen-model training RMSE is reported separately. Zero SD for deterministic SVR does not imply zero uncertainty on future data.
