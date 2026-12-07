# Reconstruction models for firm-level supply chain networks
This repository contains implementations of several firm-level supply chain network reconstruction models. The models were developed and used in the research paper:

**Inferring firm-level supply chain networks with realistic systemic risk from industry sector-level data** - *Fessina, Massimiliano and Cimini, Giulio and Squartini, Tiziano and Astudillo-Estévez, Pablo and Thurner, Stefan and Garlaschelli, Diego* - *Scientific Reports 16* - *2026*


## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{fessina2026inferring,
  title   = {Inferring firm-level supply chain networks with realistic systemic risk from industry sector-level data},
  author  = {Fessina, Massimiliano and Cimini, Giulio and Squartini, Tiziano and
             Astudillo-Est{\'e}vez, Pablo and Thurner, Stefan and Garlaschelli, Diego},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-47883-y}
}
```

## Overview

This repository provides implementations of the following network models:

- **SCGM (Stripe-Corrected Gravity Model)**: reconstruction model for firm-level supply chain network, introduced in [Ialongo, L. N., de Valk, C., Marchese, E., Jansen, F., Zmarrou, H., Squartini, T., & Garlaschelli, D. (2022). Reconstructing firm-level interactions in the Dutch input–output network from production constraints. Scientific reports, 12(1), 11847].
  
- **IOGM (Input-Output Gravity Model)**: an extension of SCGM that makes use of sector-level aggregated information to reconstruct the network.

- **DCGM (Density-Corrected Gravity Model)**: reconstruction model for interbank networks, introduced in [Cimini, G., Squartini, T., Garlaschelli, D., & Gabrielli, A. (2015). Systemic risk analysis on reconstructed economic and financial networks. Scientific reports, 5(1), 15758]

- **SCMM (Stripe-Corrected Maxent Model)**: SCGM-based variation of the standard MaxEnt reconstruction model for networks.

## Repository Structure

All code implementations are stored in the `scripts/` folder:

- `SCGM.py` - SCGM implementation
- `IOGM.py` - IOGM implementation
- `DCGM.py` - DCGM implementation
- `SCMM.py` - SCMM implementation
- `_common.py` - Shared utilities: data loading and validation, z solver, Parquet I/O, parallel execution and sampling
- `SCGM_usage_example.py` - Example usage script demonstrating how to use the SCGM module

## Requirements

The code requires the following Python packages:
- `polars`
- `numpy`
- `scipy`
- `joblib`

## Input Data
The models take a firm-level edgelist (`.csv` or `.parquet`) with one row per supplier-customer link. Column names are free: a `COLUMNS` mapping tells the code which column plays each role.

| Role | Meaning |
|---|---|
| `supplier` | ID of the selling firm (source of the link) |
| `customer` | ID of the buying firm (target of the link) |
| `supplier_sector` | Sector code of the supplier |
| `customer_sector` | Sector code of the customer (IOGM only) |
| `weight` | Value of the link, e.g. the transaction amount (must be > 0) |

Any sector classification (ISIC, NACE, ATECO, ...) can be used, at any level of detail. Sector codes and firm IDs are read as text, so codes such as `01.11` and IDs with leading zeros are preserved. The edgelist must not contain missing values, duplicated supplier-customer pairs or self-loops; this is checked when the model runs.

## Quick Start
To get started with the models, see `scripts/SCGM_usage_example.py` which demonstrates a complete workflow for the SCGM model (same for the other models). All parameters are set in the `CONFIG` block at the top of the script; run it from the `scripts/` folder with `python SCGM_usage_example.py`. The pipeline:

1. Loads the edgelist and validates it against the `COLUMNS` mapping
2. Fits the model and writes, for every supplier sector `p`, the probability edgelist `SCGM_prob_edgelist_{p}.parquet` with the supplier and customer ID columns (under their names in the input file), `p_ij` (connection probability) and `w_ij` (ensemble weight)
3. Writes a fit report `SCGM_fit_report.csv` with the fitted `z` and convergence diagnostics for every sector
4. Samples synthetic networks from the ensemble (number of samples and seed are configurable)

Output folders are created automatically.

### Fitting z
The parameter `z` is found by bracketed root finding (`scipy.optimize.brentq`) on `log(z)`, which stops at a tolerance instead of running a fixed number of iterations. For `0 < L < n_pairs` the solution exists and is unique, because the expected number of links increases strictly with `z`. If a sector is fully connected (`L = n_pairs`), no finite `z` exists, so all its pairs get `p_ij = 1` and the fit report marks the sector as `complete`.

### Samples
Samples of sector `p` are stored in `SCGM_prob_edgelist_{p}_samples/SCGM_prob_edgelist_{p}_sample_{i}.npz`. Each is a sparse boolean `(1 x n_pairs)` matrix: entry `k` is `True` if the pair in row `k` of `SCGM_prob_edgelist_{p}.parquet` is realised.

