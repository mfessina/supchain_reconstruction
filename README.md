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

All models start from the same information: the strengths of the firms (total value sold, `s_out`, and bought, `s_in`) and the number of links `L`. From these they build an ensemble of networks in which every supplier-customer pair `(i, j)` has a connection probability `p_ij` and, if connected, a weight `w_ij`. The gravity models share the functional form

```
p_ij = z * x_out_i * x_in_j / (1 + z * x_out_i * x_in_j)
```

and differ in which fitnesses `x` are used and in how the parameter `z` is fixed. Where present, ensemble weights are `w_ij = x_out_i * x_in_j / (w_tot * p_ij)`, so that the expected weight `p_ij * w_ij` reproduces the gravity (MaxEnt) value `x_out_i * x_in_j / w_tot`.

Every supplier sector `p` defines a layer, i.e. the bipartite network between the firms of sector `p` and their (candidate) customers. Results are written per layer.

- **SCGM (Stripe-Corrected Gravity Model)**, introduced in [Ialongo, L. N., de Valk, C., Marchese, E., Jansen, F., Zmarrou, H., Squartini, T., & Garlaschelli, D. (2022). Reconstructing firm-level interactions in the Dutch input–output network from production constraints. Scientific reports, 12(1), 11847]. Fitnesses are the strengths computed on the links of the layer: `x_out_i` is what firm `i` sells, `x_in_j` is what firm `j` buys from sector `p`. Two modes are available:
  - `mode="sector"`: one `z` per sector, fixing the number of links of every sector;
  - `mode="full"`: one single `z` for all sectors, fixing only the total number of links.

- **IOGM (Input-Output Gravity Model)**: an extension of SCGM that replaces the customer's purchases from sector `p` (often unknown in practice) with sector-level input-output information. The in-fitness is `x_in_j = s_in_j * s_{p,g_j} / s_{g_j}^in`: the total purchases of `j`, times the share of the inflow of its sector `g_j` coming from sector `p`. Candidate customers of sector `p` are the firms of all sectors `g` with `s_{p,g} > 0`. One `z` per sector. Requires the customer sector.

- **DCGM (Density-Corrected Gravity Model)**, introduced in [Cimini, G., Squartini, T., Garlaschelli, D., & Gabrielli, A. (2015). Systemic risk analysis on reconstructed economic and financial networks. Scientific reports, 5(1), 15758] for interbank networks. Fitnesses are the total strengths of the firms on the whole network, with one single `z` fixing the total number of links; sectors are ignored by the model and only used to split the output into one file per supplier sector (suppliers of the sector x all customers).

- **SCMM (Stripe-Corrected MaxEnt Model)**: the sector-level (stripe-corrected) version of the standard MaxEnt reconstruction. For every sector, `w_ij = s_out_i * s_in_j / w_tot` with strengths and `w_tot` computed on the links of the sector. There is no parameter to fit and no binary ensemble: every pair gets a deterministic positive weight, so the reconstructed network is dense and is not sampled.

In all models self-loops are excluded: a firm that is both a supplier and a customer of a layer gets `p_ii = 0` and the pair `(i, i)` is not written to the output.

## Repository Structure

All code is stored in the `scripts/` folder:

- `SCGM.py`, `IOGM.py`, `DCGM.py`, `SCMM.py` - model implementations
- `SCGM_orchestrator.py`, `IOGM_orchestrator.py`, `DCGM_orchestrator.py`, `SCMM_orchestrator.py` - one ready-to-run pipeline per model
- `_common.py` - shared utilities: data loading and validation, z solver, Parquet I/O, parallel execution and sampling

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

Any sector classification (ISIC, NACE, ATECO, ...) can be used, at any level of detail. Sector codes and firm IDs are read as text, so codes such as `01.11` and IDs with leading zeros are preserved.

When a model runs, it checks that the edgelist has no missing values, no duplicated supplier-customer pairs, no self-loops, and that every firm belongs to a single sector (every supplier to one supplier sector and, for IOGM, every customer to one customer sector). Other consistency issues, such as a firm having different codes as supplier and as customer, are not checked: the input data is expected to be clean.

## Quick Start
Each model has its own orchestrator script in `scripts/`. All parameters are set in the `CONFIG` block at the top of the script (input path, `COLUMNS` mapping, output folder, sampling settings, parallel jobs); run it from the `scripts/` folder, e.g. `python SCGM_orchestrator.py`. Relative paths such as the default `INPUT_PATH = "data/edgelist.csv"` are resolved from there. Output folders are created automatically.

| Model | Fit function | Sampling function | Fit options | Output files (per sector `p`) | Report |
|---|---|---|---|---|---|
| SCGM | `SCGM.scGM` | `SCGM.network_sampling` | `mode="sector"` or `"full"` | `SCGM_prob_edgelist_{p}.parquet` | `SCGM_fit_report.csv` |
| IOGM | `IOGM.IO_scGM` | `IOGM.IO_network_sampling` | - | `IOGM_prob_edgelist_{p}.parquet` | `IOGM_fit_report.csv` |
| DCGM | `DCGM.dcGM` | `DCGM.network_sampling` | - | `DCGM_prob_edgelist_{p}.parquet` | `DCGM_fit_report.csv` |
| SCMM | `SCMM.SCMaxEnt` | - | - | `SCMM_edgelist_{p}.parquet` | `SCMM_report.csv` |

The SCGM, IOGM and DCGM pipelines:

1. Load the edgelist and validate it against the `COLUMNS` mapping
2. Fit `z` and write, for every supplier sector `p`, the probability edgelist with the supplier and customer ID columns (under their names in the input file), `p_ij` (connection probability) and `w_ij` (ensemble weight)
3. Write the fit report with the fitted `z` and convergence diagnostics: per sector for sector-level fits (`rel_err_L`), or for the single global `z` (`rel_err_L_total`) in SCGM `mode="full"` and DCGM
4. Sample synthetic networks from the ensemble (number of samples and seed are configurable); set `STEPS = ("sample",)` to re-sample an already fitted ensemble

The SCMM pipeline only loads the edgelist and writes the expected weights `w_ij`.

### Fitting z
`z` is found by bracketed root finding (`scipy.optimize.brentq`) on `log(z)`, solving `sum_{i != j} p_ij = L`. The solution exists and is unique for `0 < L < n_pairs`. If a sector is fully connected (`L = n_pairs`), no finite `z` exists: all its pairs get `p_ij = 1` and the report marks the sector as `complete`.

### Samples
Samples of sector `p` are stored in `{prefix}_{p}_samples/{prefix}_{p}_sample_{i}.npz`, with `prefix` e.g. `SCGM_prob_edgelist`. Each is a sparse boolean `(1 x n_pairs)` matrix: entry `k` is `True` if the pair in row `k` of `{prefix}_{p}.parquet` is realised, so the firm IDs and the weight `w_ij` of a realised link are read from that row.

Sampling uses every `{prefix}_*.parquet` found in the output folder, so use a fresh folder when re-fitting on different data.

### Memory
For every sector the full matrix of pairs (suppliers of the sector x candidate customers) is built in memory and written to disk. This is the main constraint on large networks, especially for DCGM, where the candidate customers of every sector are all customers in the network.
