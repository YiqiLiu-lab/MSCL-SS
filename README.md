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

The included baseline library comes from [Industrial-Time-Series-Soft-Sensor](https://github.com/YuAn-06/Industrial-Time-Series-Soft-Sensor). Its license is retained in `Industrial-Time-Series-Soft-Sensor/LICENSE.txt`.

## Publication and Citation

The manuscript associated with MSCL-SS has not yet been published. The publication details, DOI, and recommended citation will be added here after publication. No final bibliographic citation is currently available.

## Copyright Notice

Copyright © 2026 Yiqi Liu. All rights reserved.

Unless otherwise stated, the original MSCL-SS source code and accompanying documentation in this repository are copyrighted by Yiqi Liu. Public availability of this repository does not grant permission to reproduce, modify, redistribute, or commercially use these materials beyond rights provided by applicable law. For permission requests, please contact the repository owner.

Third-party code remains the property of its respective copyright holders and is governed by its accompanying licenses. In particular, the included Industrial-Time-Series-Soft-Sensor library is subject to the license provided in its directory. This notice does not alter or restrict rights granted under those third-party licenses.
