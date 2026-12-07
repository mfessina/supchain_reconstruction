# -*- coding: utf-8 -*-
"""
Orchestrator for the Input-Output Gravity Model (IOGM).

Functions used: IOGM.IO_scGM (fit) and IOGM.IO_network_sampling (sampling).

Pipeline:
1. Load and validate a firm-level edgelist (one row per supplier-customer link)
2. Fit the model (one z per supplier sector) and write, for every supplier sector p, the
   probability edgelist '{OUT_DIR}/IOGM_prob_edgelist_{p}.parquet' (supplier ID, customer ID,
   'p_ij', 'w_ij') plus a fit report '{OUT_DIR}/IOGM_fit_report.csv' (z and convergence
   diagnostics per sector)
3. Sample synthetic networks from the ensemble

Usage:
    - Edit the CONFIG block below (all parameters live there), then run
      `python IOGM_orchestrator.py` from the scripts/ folder.
    - Output folders are created automatically.
    - Set STEPS to run only part of the pipeline (e.g. ("sample",) to re-sample an
      already fitted ensemble).

Created on Mon Dec  7 2026

@author: massi
"""

from pathlib import Path

from _common import load_edgelist
from IOGM import IO_scGM, IO_network_sampling

# ============================================================================
# CONFIG
# ============================================================================

# Input edgelist (.csv or .parquet), one row per supplier-customer link
INPUT_PATH = Path("data/edgelist.csv")

# Which column of the input file plays each role in the model.
# Replace the values on the right with the column names of your file.
COLUMNS = {
    # ID of the selling firm (source of the link)
    "supplier": "supplier_id",
    # ID of the buying firm (target of the link)
    "customer": "customer_id",
    # Sector code of the supplier. Any classification (ISIC, NACE, ATECO, ...) at any level
    # of detail; codes are read as text, so '01.11' and leading zeros are preserved.
    # Every supplier must belong to a single sector.
    "supplier_sector": "supplier_sector",
    # Sector code of the customer, same classification as the supplier sector.
    # Every customer must belong to a single sector.
    "customer_sector": "customer_sector",
    # Value of the link (e.g. transaction amount); must be strictly positive
    "weight": "weight",
}

# Output folder (probability edgelists, fit report and samples)
OUT_DIR = Path("IOGM_output")

# Sampling: number of samples per sector and seed (None = not reproducible)
N_SAMPLES = 1000
SEED = 12345

# Parallel jobs (-1 = all cores)
N_JOBS = -1

# Pipeline steps to run: "fit" and/or "sample"
STEPS = ("fit", "sample")


# ============================================================================
# PIPELINE
# ============================================================================

def main():
    if "fit" in STEPS:
        edgelist = load_edgelist(INPUT_PATH, COLUMNS)
        print(f"Loaded {edgelist.height} links from {INPUT_PATH}")
        report = IO_scGM(edgelist, COLUMNS, out_dir=OUT_DIR, n_jobs=N_JOBS)
        print(f"Fit done for {report.height} sectors: max relative error on L = "
              f"{report['rel_err_L'].max():.2e}, {(report['status'] == 'complete').sum()} fully connected sectors")

    if "sample" in STEPS:
        IO_network_sampling(out_dir=OUT_DIR, n_samples=N_SAMPLES, seed=SEED, n_jobs=N_JOBS)
        print(f"Sampling done: {N_SAMPLES} samples per sector in {OUT_DIR}")


if __name__ == "__main__":
    main()
