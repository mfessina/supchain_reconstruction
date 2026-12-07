# -*- coding: utf-8 -*-
"""
Orchestrator for the Stripe-Corrected Maximum Entropy Model (SCMM).

Function used: SCMM.SCMaxEnt.

Pipeline:
1. Load and validate a firm-level edgelist (one row per supplier-customer link)
2. Compute, for every supplier sector p, the expected weights of all firm pairs and write
   them to '{OUT_DIR}/SCMM_edgelist_{p}.parquet' (supplier ID, customer ID, 'w_ij'), plus a
   summary '{OUT_DIR}/SCMM_report.csv'

SCMM has no free parameter (nothing to fit) and no binary ensemble: every pair gets a
deterministic positive weight, so there is no sampling step.

Usage:
    - Edit the CONFIG block below (all parameters live there), then run
      `python SCMM_orchestrator.py` from the scripts/ folder.
    - Output folders are created automatically.

Created on Mon Dec  7 2026

@author: massi
"""

from pathlib import Path

from _common import load_edgelist
from SCMM import SCMaxEnt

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

# Output folder (expected weight edgelists and report)
OUT_DIR = Path("SCMM_output")

# Parallel jobs (-1 = all cores)
N_JOBS = -1


# ============================================================================
# PIPELINE
# ============================================================================

def main():
    edgelist = load_edgelist(INPUT_PATH, COLUMNS)
    print(f"Loaded {edgelist.height} links from {INPUT_PATH}")
    report = SCMaxEnt(edgelist, COLUMNS, out_dir=OUT_DIR, n_jobs=N_JOBS)
    print(f"Done for {report.height} sectors: {report['n_pairs'].sum()} pairs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
