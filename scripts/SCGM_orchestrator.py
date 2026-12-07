# -*- coding: utf-8 -*-
"""
Orchestrator for the Stripe-Corrected Gravity Model (SCGM).

Functions used: SCGM.scGM (fit) and SCGM.network_sampling (sampling).

Pipeline:
1. Load and validate a firm-level edgelist (one row per supplier-customer link)
2. Fit the model and write, for every supplier sector p, the probability edgelist
   '{OUT_DIR}/SCGM_prob_edgelist_{p}.parquet' (supplier ID, customer ID, 'p_ij', 'w_ij')
   plus a fit report '{OUT_DIR}/SCGM_fit_report.csv' (z and convergence diagnostics)
3. Sample synthetic networks from the ensemble

Usage:
    - Edit the CONFIG block below (all parameters live there), then run
      `python SCGM_orchestrator.py` from the scripts/ folder.
    - Output folders are created automatically.
    - Set STEPS to run only part of the pipeline (e.g. ("sample",) to re-sample an
      already fitted ensemble).

Created on Tue Apr 18 15:45:20 2023

@author: massi
"""

from pathlib import Path

from _common import load_edgelist
from SCGM import scGM, network_sampling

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
    # Value of the link (e.g. transaction amount); must be strictly positive
    "weight": "weight",
}

# "sector": one z per supplier sector (fixes the number of links of every sector)
# "full":   one single z for the whole network (fixes the total number of links)
MODE = "sector"

# Output folder (probability edgelists, fit report and samples)
OUT_DIR = Path(f"SCGM_output_{MODE}")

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
        report = scGM(edgelist, COLUMNS, mode=MODE, out_dir=OUT_DIR, n_jobs=N_JOBS)
        if MODE == "sector":
            print(f"Fit done for {report.height} sectors: max relative error on L = "
                  f"{report['rel_err_L'].max():.2e}, {(report['status'] == 'complete').sum()} fully connected sectors")
        else:
            print(f"Fit done for {report.height} sectors: global z = {report['z'][0]:.6e}, "
                  f"relative error on the total L = {report['rel_err_L_total'][0]:.2e}")

    if "sample" in STEPS:
        network_sampling(out_dir=OUT_DIR, n_samples=N_SAMPLES, seed=SEED, n_jobs=N_JOBS)
        print(f"Sampling done: {N_SAMPLES} samples per sector in {OUT_DIR}")


if __name__ == "__main__":
    main()
