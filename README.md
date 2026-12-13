# Perception-Coupled Hierarchical Predictive Control for Underactuated ASVs & 357-Day Controlled-Tank CTD Dataset

Reproducible numerical simulation benchmarks and controlled-tank CTD monitoring data accompanying the study:

> **Toward Intelligent Ocean Surveying: A Perception-Coupled Hierarchical Predictive Control Framework for Underactuated Autonomous Surface Vehicles**
> Lihui Deng, Shimin Wang, Xusheng Shang, and Haibo Luo
> *Manuscript submitted to Control Engineering Practice (under review).*

## Repository Structure

```text
.
├── assets/
│   ├── fig_architecture.png          # Perception-coupled HI-MPC + SK-NDO architecture diagram
│   ├── fig_sim_survey.png            # Experiment 4: reef bathymetry survey & IMSE trade-off
│   ├── fig_ctd_calibration.png       # 357-day controlled-tank CTD time series & sound speed
│   └── fig_sim_path.png              # Experiment 1: curved-path tracking benchmark
├── data/
│   ├── ctd_tank_stability_357d.csv   # 8,575 hourly controlled-tank CTD records (2025-03-26 to 2026-03-18)
│   └── DATA_DICTIONARY.md            # Data dictionary, provenance notes, and sensitivity options
├── simulation/
│   ├── run_cep_simulations.py        # Four ASV benchmarks (tracking, adaptive horizon, SK-NDO, reef survey)
│   ├── generate_ctd_figure.py        # PSS-78 consistency check, Mackenzie sound speed, and summary figure
│   ├── requirements.txt              # Pinned Python dependencies
│   └── sim_results.json              # Reference benchmark metrics and diagnostics
├── LICENSE                           # MIT (code) and CC BY 4.0 (dataset)
└── README.md
```

## Overview

### 1. Numerical Benchmark Suite (`simulation/run_cep_simulations.py`)

All benchmarks run on a unified 5.20 m underactuated autonomous surface vehicle (ASV) model featuring 3-DOF Fossen nonlinear dynamics, unmodeled quadratic hydrodynamic drag, JONSWAP-derived wave/load forcing, and hard actuator magnitude and slew-rate bounds:

- **Experiment 1 — Curved-Path Tracking & Disturbance Rejection**: Compares the proposed perception-coupled hierarchical incremental MPC (`HI-MPC`) + event-triggered sparse-kernel nonlinear disturbance observer (`SK-NDO`) against fixed-MPC + linear NDO, nominal fixed MPC, and ILOS-PID baselines.
- **Experiment 2 — Adaptive Horizon Under Sea State 4**: Evaluates wave-intensity-adapted prediction horizons against fixed horizons across three paired wave/IMU noise seeds.
- **Experiment 3 — Event-Triggered Observer Ablation**: Compares event-triggered, periodic online, offline, and linear observers under regime switching (Sea State 2 → 4 → 2) with five paired seeds.
- **Experiment 4 — Perception-Coupled Reef Bathymetry Survey**: Evaluates online sparse Gaussian-process bathymetric mapping with motion- and obliquity-dependent multibeam sonar noise across perception weights and guidance/QP layer ablations at matched ping budgets.

### 2. Controlled-Tank CTD Dataset (`data/ctd_tank_stability_357d.csv`)

A 357-day processed controlled-tank conductivity–temperature–depth (CTD) record containing 8,575 nominally hourly observations from `2025-03-26` through `2026-03-18`, including temperature (`°C`), pressure (`dbar`), conductivity (`mS/cm`), practical salinity (`PSS-78`), PSS-78 recomputation check, and Mackenzie-derived local sound speed (`m/s`). See [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) for full column definitions and calibration notes.

## Visual Previews

<details>
<summary>Click to preview architecture, benchmark, and CTD figures (4)</summary>

#### Perception-Coupled Hierarchical Predictive Control Architecture
![Perception-coupled HI-MPC and SK-NDO closed-loop architecture](assets/fig_architecture.png)
*Closed-loop coupling of wave-adaptive ARLOS guidance, 4-state incremental HI-MPC, event-triggered SK-NDO, and online sparse-GP bathymetric perception.*

#### Experiment 4 — Perception-Coupled Reef Bathymetry Survey
![Reef bathymetry trajectories, uncertainty maps at 512 pings, and IMSE trade-off](assets/fig_sim_survey.png)
*Comparison of tracking-only (ρ = 0) and perception-coupled (ρ = 220) trajectories, GP posterior standard deviation at 512 pings, and matched-budget IMSE convergence.*

#### 357-Day Controlled-Tank CTD Record (`ctd_tank_stability_357d.csv`)
![357-day controlled-tank CTD temperature, pressure, salinity consistency, and Mackenzie sound speed](assets/fig_ctd_calibration.png)
*Hourly controlled-tank CTD time series (n = 8,575), PSS-78 practical salinity recomputation check, and Mackenzie-derived local sound speed.*

#### Experiment 1 — Curved-Path Tracking & Disturbance Rejection
![Curved-path tracking comparison under synthetic wave and load disturbances](assets/fig_sim_path.png)
*Curved-path tracking benchmark comparing HI-MPC + SK-NDO against fixed-MPC + linear NDO, nominal fixed MPC, and ILOS-PI/PID baselines, with capture-phase and high-curvature insets.*

</details>

## Quick Start

Use Python 3.11+ in an isolated virtual environment and run from the repository root:

```bash
python -m pip install -r simulation/requirements.txt

# Reproduce all four ASV control & bathymetric survey benchmarks (outputs to figures/ and simulation/sim_results.json)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python simulation/run_cep_simulations.py

# Reproduce CTD statistics and summary figure (outputs to figures/fig_ctd_calibration.pdf)
python simulation/generate_ctd_figure.py
```

To evaluate ITS-90 to IPTS-68 temperature-scale sensitivity in the PSS-78 consistency check:

```bash
python simulation/generate_ctd_figure.py --temperature-scale its90 --figure figures/fig_ctd_its90.pdf
```

## Notes on Scope & Provenance

- This repository releases the standalone numerical simulation benchmarks, reference JSON diagnostics, and the processed controlled-tank CTD time series.
- Raw offshore field logs and institutional hardware files are not included due to institutional and operational restrictions.

## Licensing

- **Code** (`simulation/`): released under the **MIT License**.
- **Dataset** (`data/ctd_tank_stability_357d.csv` and `data/DATA_DICTIONARY.md`): released under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.

See [`LICENSE`](LICENSE) for full terms.

## Citation

If you use this benchmark code or the controlled-tank CTD dataset, please cite:

```bibtex
@misc{deng2026asv_perception_mpc_ctd,
  author       = {Deng, Lihui and Wang, Shimin and Shang, Xusheng and Luo, Haibo},
  title        = {Perception-Coupled Hierarchical Predictive Control for Underactuated ASVs: Simulation Benchmarks and 357-Day Controlled-Tank CTD Dataset},
  year         = {2026},
  note         = {Submitted to Control Engineering Practice},
  howpublished = {\url{https://github.com/sm-ln/asv-perception-mpc-ctd}}
}
```
