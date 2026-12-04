# MSCL-SS Algorithm Code Package (Code Only, Datasets Removed)

This archive contains the complete algorithm implementation of **MSCL-SS** (Multiscale Contrastive Learning for Soft Sensing) and its baseline comparison / ablation / visualization scripts. All raw datasets, intermediate checkpoints, logs, and result artifacts have been excluded.

## Directory Structure

- MSCL_SS/core/: Core MSCL-SS algorithm modules:
  - multiscale_model.py, unified_model.py, model.py: Multi-scale architecture, learnable segmentation, hierarchical Transformer encoder, adaptive scale fusion, and residual correction head.
  - losses.py, 
elations.py, quality_learning.py, stage_contrast.py: Task-relevant contrastive learning (dynamic_soft), dynamic compatibility, and auxiliary objectives.
  - 	rainer.py: Three-stage training pipeline (Stage 1 current-state pretraining, Stage 2 frozen-baseline historical representation learning, Stage 3 optional clean joint fine-tuning with deterministic CosineAnnealingLR).
  - daptive_window.py, data_io.py, lag_features.py, local_dynamics.py, etc.: Window construction and preprocessing utilities.
- MSCL_SS/presets/: Preset JSON configurations for PTA, GT2011, and Wastewater cases.
- MSCL_SS/: Experiment runners (
un.py, experiment.py, 
un_model.py, gt_final_suite.py, 
un_water_final_suite_gpu.py, water_matched_baselines.py, etc.) and paper figure plotting scripts (plot_gt_fig5_upgraded.py, plot_fig8_updated.py, plot_fig8_2col.py, etc.).
- Industrial-Time-Series-Soft-Sensor/: Baseline time-series soft-sensor model library (code only, datasets removed), referenced by MSCL_SS/library_models.py.
- 
equirements.txt: Python dependencies.
