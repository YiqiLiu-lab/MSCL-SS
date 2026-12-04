# MSCL-SS

Multiscale Contrastive Learning for Industrial Soft Sensing.

This repository contains the source code supplied in `MSCL_SS_code_only.zip`, including model implementations, dataset-specific configuration presets, comparison and ablation runners, and visualization scripts.

## Contents

- `MSCL_SS/core/`: model components, training code and learning objectives.
- `MSCL_SS/presets/`: configurations for PTA, GT2011 and wastewater experiments.
- `MSCL_SS/`: experiment runners, evaluation and plotting utilities.
- `Industrial-Time-Series-Soft-Sensor/`: included baseline model library.
- `run.py`: general execution entry point.
- `requirements.txt`: Python dependencies.

## Running

Install the dependencies in a Python environment:

```bash
python -m pip install -r requirements.txt
```

Review `run.py`, `MSCL_SS/run.py` and the selected experiment's configuration before running. Supply the appropriate dataset and update local paths for your computer. Some historical experiment runners also require previous checkpoints or result directories.

```bash
python run.py
```

**Datasets, trained checkpoints, logs and result artifacts are not included.** This repository is a source-code archive; it does not by itself reproduce archived experiment results without the corresponding inputs and configurations.

See `MSCL_SS/README.md` and the experiment-specific documentation for further details. The original package description is retained as `README_CODE.md`.

## Third-party code

The included baseline library comes from [Industrial-Time-Series-Soft-Sensor](https://github.com/YuAn-06/Industrial-Time-Series-Soft-Sensor). Its license is retained in `Industrial-Time-Series-Soft-Sensor/LICENSE.txt`. No additional license for the original MSCL-SS code is assigned by this upload.
